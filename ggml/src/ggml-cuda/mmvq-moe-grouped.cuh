#include "common-math.cuh"
#pragma once

// Unique-expert grouped MoE MMVQ for NVIDIA Volta (sm_70..72).
// Groups (token, expert_slot) pairs sharing the same expert id so each unique
// expert weight matrix is streamed from LPDDR4x once across M verify tokens.
// Q4_K/Q5_K use VDR=8 (4 thr/blk), uint4 coalesced weight loads, and q8_1
// ds.y sums (eliminating 0x01010101 dp4a instructions).
// Included at the end of mmid.cu so mmvq.cu stays untouched.

#include "common.cuh"
#include "fusion.cuh"
#include "mmid-volta.cuh"
#include "quantize.cuh"
#include "unary.cuh"

#include <cstdlib>
#include <cstring>
#include <mutex>

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

static __device__ __constant__ int8_t moe_grp_kvalues_iq4nl[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

static __device__ __forceinline__ int moe_grp_get_int_b2_ldg(const void * x, int i32) {
    const uint16_t * x16 = (const uint16_t *) x;
    return (int) __ldg(&x16[2 * i32]) | ((int) __ldg(&x16[2 * i32 + 1]) << 16);
}

static __device__ __forceinline__ int2 moe_grp_table16(int q4, const int8_t * table) {
    const uint32_t * t32 = (const uint32_t *) table;
    uint32_t tmp[2];
    const uint32_t sel = 0x32103210u | ((uint32_t) (q4 & 0x88888888u) >> 1);
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const uint32_t sh = 16 * i;
        const uint32_t lo = __byte_perm(t32[0], t32[1], (uint32_t) q4 >> sh);
        const uint32_t hi = __byte_perm(t32[2], t32[3], (uint32_t) q4 >> sh);
        tmp[i] = __byte_perm(lo, hi, sel >> sh);
    }
    return make_int2(__byte_perm(tmp[0], tmp[1], 0x6420), __byte_perm(tmp[0], tmp[1], 0x7531));
}

static constexpr int MOE_GRP_MAX_SLOTS = 96;
static constexpr int MOE_GRP_MAX_BATCH = 6;

// Compact plan shared across gate, up, and down for the same ids tensor.
// tc packs (tok << 4) | ch (valid for n_tok <= 6, n_used <= 16).
struct moe_grp_plan {
    int32_t n_unique;
    int32_t expert[MOE_GRP_MAX_SLOTS];
    uint8_t count[MOE_GRP_MAX_SLOTS];
    uint8_t tc[MOE_GRP_MAX_SLOTS][MOE_GRP_MAX_BATCH];
};

// One-warp ballot deduplication; handles duplicate expert ids within a token by
// splitting occurrences beyond MAX_C into an extra group (never drops a slot).
template <int MAX_C>
static __global__ void moe_grp_build_plan(
        const int32_t * __restrict__ ids,
        moe_grp_plan * __restrict__ plan,
        int n_used, int n_tok, int ids_stride) {
    const int lane = (int) threadIdx.x;
    const int tot  = n_used * n_tok;

    __shared__ int32_t s_e[MOE_GRP_MAX_SLOTS];
    __shared__ uint8_t s_tc[MOE_GRP_MAX_SLOTS];
    __shared__ int     s_n;

    if (lane == 0) {
        s_n = 0;
    }
    for (int i = lane; i < tot; i += 32) {
        const int t = i / n_used;
        const int c = i % n_used;
        s_e[i]  = ids[c + t * ids_stride];
        s_tc[i] = (uint8_t) ((t << 4) | c);
    }
    __syncwarp();

    for (int base = 0; base < tot; base += 32) {
        const int i    = base + lane;
        const int my_e = (i < tot) ? s_e[i] : -2;
        bool is_first  = (my_e >= 0);
        if (is_first) {
            int occ = 0;
            for (int p = 0; p < i; ++p) {
                if (s_e[p] == my_e) {
                    ++occ;
                }
            }
            is_first = (occ % MAX_C == 0);
        }
        const unsigned mask   = __ballot_sync(0xffffffffu, is_first);
        const int      g_base = s_n;
        const int      g_off  = __popc(mask & ((1u << lane) - 1u));
        if (is_first) {
            const int g = g_base + g_off;
            int cnt = 0;
            for (int q = i; q < tot && cnt < MAX_C; ++q) {
                if (s_e[q] == my_e) {
                    plan->tc[g][cnt++] = s_tc[q];
                }
            }
            plan->expert[g] = my_e;
            plan->count[g]  = (uint8_t) cnt;
        }
        if (lane == 0) {
            s_n = g_base + __popc(mask);
        }
        __syncwarp();
    }

    if (lane == 0) {
        plan->n_unique = s_n;
    }
}

// Evaluate one output row across up to MAX_C grouped (tok, ch) slots.
template <int QTYPE, int MAX_C>
static __device__ __forceinline__ void moe_grp_eval_row(
        const void * __restrict__ vx, int64_t kbx_off, int n_blk_x,
        int kbx_start, int bpi, int sub, int cnt,
        const block_q8_1 * const * yp, float * acc) {
#pragma unroll
    for (int m = 0; m < MAX_C; ++m) {
        acc[m] = 0.0f;
    }
    for (int kbx = kbx_start; kbx < n_blk_x; kbx += bpi) {
        if constexpr (QTYPE == 0) {
            const block_q4_K * bx = (const block_q4_K *) vx + kbx_off + kbx;
            const uint4 * qp = (const uint4 *) (bx->qs + 32 * sub);
            const uint4 q0 = __ldg(&qp[0]);
            const uint4 q1 = __ldg(&qp[1]);
            const uint16_t * scales = (const uint16_t *) bx->scales;
            const int jm = sub & 1;
            const uint32_t s0 = __ldg(&scales[jm]);
            const uint32_t s2 = __ldg(&scales[jm + 2]);
            const uint32_t s4 = __ldg(&scales[jm + 4]);
            const uint32_t hi = (uint32_t) -(int32_t) (sub >= 2);
            const uint16_t a0 = (uint16_t) (((s0 & 0x3f3f) & ~hi) | ((((s4 >> 0) & 0x0f0f) | ((s0 & 0xc0c0) >> 2)) & hi));
            const uint16_t a1 = (uint16_t) (((s2 & 0x3f3f) & ~hi) | ((((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)) & hi));
            const float2 dm = __half22float2(__ldg(&bx->dm));
            const float k_d0 = dm.x * (float) (a0 & 0xFF);
            const float k_d1 = dm.x * (float) (a0 >> 8);
            const float k_m0 = dm.y * (float) (a1 & 0xFF);
            const float k_m1 = dm.y * (float) (a1 >> 8);
            const int ykb = kbx * 8 + 2 * sub;
#pragma unroll
            for (int m = 0; m < MAX_C; ++m) {
                if (m < cnt) {
                    const block_q8_1 * b0 = yp[m] + ykb;
                    const block_q8_1 * b1 = b0 + 1;
                    const int * u0 = (const int *) b0->qs;
                    const int * u1 = (const int *) b1->qs;
                    const float2 ds0 = __half22float2(__ldg(&b0->ds));
                    const float2 ds1 = __half22float2(__ldg(&b1->ds));
                    int sl = ggml_cuda_dp4a((int) (q0.x & 0x0F0F0F0Fu), __ldg(&u0[0]), 0);
                    sl = ggml_cuda_dp4a((int) (q0.y & 0x0F0F0F0Fu), __ldg(&u0[1]), sl);
                    sl = ggml_cuda_dp4a((int) (q0.z & 0x0F0F0F0Fu), __ldg(&u0[2]), sl);
                    sl = ggml_cuda_dp4a((int) (q0.w & 0x0F0F0F0Fu), __ldg(&u0[3]), sl);
                    sl = ggml_cuda_dp4a((int) (q1.x & 0x0F0F0F0Fu), __ldg(&u0[4]), sl);
                    sl = ggml_cuda_dp4a((int) (q1.y & 0x0F0F0F0Fu), __ldg(&u0[5]), sl);
                    sl = ggml_cuda_dp4a((int) (q1.z & 0x0F0F0F0Fu), __ldg(&u0[6]), sl);
                    sl = ggml_cuda_dp4a((int) (q1.w & 0x0F0F0F0Fu), __ldg(&u0[7]), sl);
                    int sh = ggml_cuda_dp4a((int) ((q0.x >> 4) & 0x0F0F0F0Fu), __ldg(&u1[0]), 0);
                    sh = ggml_cuda_dp4a((int) ((q0.y >> 4) & 0x0F0F0F0Fu), __ldg(&u1[1]), sh);
                    sh = ggml_cuda_dp4a((int) ((q0.z >> 4) & 0x0F0F0F0Fu), __ldg(&u1[2]), sh);
                    sh = ggml_cuda_dp4a((int) ((q0.w >> 4) & 0x0F0F0F0Fu), __ldg(&u1[3]), sh);
                    sh = ggml_cuda_dp4a((int) ((q1.x >> 4) & 0x0F0F0F0Fu), __ldg(&u1[4]), sh);
                    sh = ggml_cuda_dp4a((int) ((q1.y >> 4) & 0x0F0F0F0Fu), __ldg(&u1[5]), sh);
                    sh = ggml_cuda_dp4a((int) ((q1.z >> 4) & 0x0F0F0F0Fu), __ldg(&u1[6]), sh);
                    sh = ggml_cuda_dp4a((int) ((q1.w >> 4) & 0x0F0F0F0Fu), __ldg(&u1[7]), sh);
                    acc[m] += (k_d0 * ds0.x * (float) sl + k_d1 * ds1.x * (float) sh)
                            - (k_m0 * ds0.y + k_m1 * ds1.y);
                }
            }
        } else if constexpr (QTYPE == 1) {
            const block_q5_K * bx = (const block_q5_K *) vx + kbx_off + kbx;
            const uint4 * qlp = (const uint4 *) (bx->qs + 32 * sub);
            const uint4 * qhp = (const uint4 *) (bx->qh);
            const uint4 q0 = __ldg(&qlp[0]);
            const uint4 q1 = __ldg(&qlp[1]);
            const uint4 h0 = __ldg(&qhp[0]);
            const uint4 h1 = __ldg(&qhp[1]);
            const uint16_t * scales = (const uint16_t *) bx->scales;
            const int jm = sub & 1;
            const uint32_t s0 = __ldg(&scales[jm]);
            const uint32_t s2 = __ldg(&scales[jm + 2]);
            const uint32_t s4 = __ldg(&scales[jm + 4]);
            const uint32_t hi = (uint32_t) -(int32_t) (sub >= 2);
            const uint16_t a0 = (uint16_t) (((s0 & 0x3f3f) & ~hi) | ((((s4 >> 0) & 0x0f0f) | ((s0 & 0xc0c0) >> 2)) & hi));
            const uint16_t a1 = (uint16_t) (((s2 & 0x3f3f) & ~hi) | ((((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)) & hi));
            const float2 dm = __half22float2(__ldg(&bx->dm));
            const float k_d0 = dm.x * (float) (a0 & 0xFF);
            const float k_d1 = dm.x * (float) (a0 >> 8);
            const float k_m0 = dm.y * (float) (a1 & 0xFF);
            const float k_m1 = dm.y * (float) (a1 >> 8);
            const int bq8 = 2 * sub;
            const int ykb = kbx * 8 + bq8;
            const uint32_t sh_lo = bq8;
            const uint32_t sh_hi = bq8 + 1;
#pragma unroll
            for (int m = 0; m < MAX_C; ++m) {
                if (m < cnt) {
                    const block_q8_1 * b0 = yp[m] + ykb;
                    const block_q8_1 * b1 = b0 + 1;
                    const int * u0 = (const int *) b0->qs;
                    const int * u1 = (const int *) b1->qs;
                    const float2 ds0 = __half22float2(__ldg(&b0->ds));
                    const float2 ds1 = __half22float2(__ldg(&b1->ds));
                    int sl = ggml_cuda_dp4a((int) ((q0.x & 0x0F0F0F0Fu) | (((h0.x >> sh_lo) << 4) & 0x10101010u)), __ldg(&u0[0]), 0);
                    sl = ggml_cuda_dp4a((int) ((q0.y & 0x0F0F0F0Fu) | (((h0.y >> sh_lo) << 4) & 0x10101010u)), __ldg(&u0[1]), sl);
                    sl = ggml_cuda_dp4a((int) ((q0.z & 0x0F0F0F0Fu) | (((h0.z >> sh_lo) << 4) & 0x10101010u)), __ldg(&u0[2]), sl);
                    sl = ggml_cuda_dp4a((int) ((q0.w & 0x0F0F0F0Fu) | (((h0.w >> sh_lo) << 4) & 0x10101010u)), __ldg(&u0[3]), sl);
                    sl = ggml_cuda_dp4a((int) ((q1.x & 0x0F0F0F0Fu) | (((h1.x >> sh_lo) << 4) & 0x10101010u)), __ldg(&u0[4]), sl);
                    sl = ggml_cuda_dp4a((int) ((q1.y & 0x0F0F0F0Fu) | (((h1.y >> sh_lo) << 4) & 0x10101010u)), __ldg(&u0[5]), sl);
                    sl = ggml_cuda_dp4a((int) ((q1.z & 0x0F0F0F0Fu) | (((h1.z >> sh_lo) << 4) & 0x10101010u)), __ldg(&u0[6]), sl);
                    sl = ggml_cuda_dp4a((int) ((q1.w & 0x0F0F0F0Fu) | (((h1.w >> sh_lo) << 4) & 0x10101010u)), __ldg(&u0[7]), sl);
                    int sh = ggml_cuda_dp4a((int) (((q0.x >> 4) & 0x0F0F0F0Fu) | (((h0.x >> sh_hi) << 4) & 0x10101010u)), __ldg(&u1[0]), 0);
                    sh = ggml_cuda_dp4a((int) (((q0.y >> 4) & 0x0F0F0F0Fu) | (((h0.y >> sh_hi) << 4) & 0x10101010u)), __ldg(&u1[1]), sh);
                    sh = ggml_cuda_dp4a((int) (((q0.z >> 4) & 0x0F0F0F0Fu) | (((h0.z >> sh_hi) << 4) & 0x10101010u)), __ldg(&u1[2]), sh);
                    sh = ggml_cuda_dp4a((int) (((q0.w >> 4) & 0x0F0F0F0Fu) | (((h0.w >> sh_hi) << 4) & 0x10101010u)), __ldg(&u1[3]), sh);
                    sh = ggml_cuda_dp4a((int) (((q1.x >> 4) & 0x0F0F0F0Fu) | (((h1.x >> sh_hi) << 4) & 0x10101010u)), __ldg(&u1[4]), sh);
                    sh = ggml_cuda_dp4a((int) (((q1.y >> 4) & 0x0F0F0F0Fu) | (((h1.y >> sh_hi) << 4) & 0x10101010u)), __ldg(&u1[5]), sh);
                    sh = ggml_cuda_dp4a((int) (((q1.z >> 4) & 0x0F0F0F0Fu) | (((h1.z >> sh_hi) << 4) & 0x10101010u)), __ldg(&u1[6]), sh);
                    sh = ggml_cuda_dp4a((int) (((q1.w >> 4) & 0x0F0F0F0Fu) | (((h1.w >> sh_hi) << 4) & 0x10101010u)), __ldg(&u1[7]), sh);
                    acc[m] += (k_d0 * ds0.x * (float) sl + k_d1 * ds1.x * (float) sh)
                            - (k_m0 * ds0.y + k_m1 * ds1.y);
                }
            }
        } else if constexpr (QTYPE == 2) {
            const block_q6_K * bx = (const block_q6_K *) vx + kbx_off + kbx;
            const int bq8     = 4 * (sub >> 1) + (sub & 1);
            const int sc_off  = 8 * (sub >> 1) + 2 * (sub & 1);
            const int vh_sh   = 2 * (sub & 1);
            const int qh_base = 8 * (sub >> 1);
            const int ql_base = 8 * sub;
            const float d     = __half2float(__ldg(&bx->d));
            const int ykb     = kbx * 8 + bq8;
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int j0  = h * 4;
                const int vl0 = moe_grp_get_int_b2_ldg(bx->ql, ql_base + j0 + 0);
                const int vl1 = moe_grp_get_int_b2_ldg(bx->ql, ql_base + j0 + 1);
                const int vl2 = moe_grp_get_int_b2_ldg(bx->ql, ql_base + j0 + 2);
                const int vl3 = moe_grp_get_int_b2_ldg(bx->ql, ql_base + j0 + 3);
                const int vh0 = moe_grp_get_int_b2_ldg(bx->qh, qh_base + j0 + 0) >> vh_sh;
                const int vh1 = moe_grp_get_int_b2_ldg(bx->qh, qh_base + j0 + 1) >> vh_sh;
                const int vh2 = moe_grp_get_int_b2_ldg(bx->qh, qh_base + j0 + 2) >> vh_sh;
                const int vh3 = moe_grp_get_int_b2_ldg(bx->qh, qh_base + j0 + 3) >> vh_sh;
                const float kd0 = d * (float) __ldg(&bx->scales[sc_off + h]);
                const float kd1 = d * (float) __ldg(&bx->scales[sc_off + h + 4]);
#pragma unroll
                for (int m = 0; m < MAX_C; ++m) {
                    if (m < cnt) {
                        const block_q8_1 * b0 = yp[m] + ykb;
                        const block_q8_1 * b1 = b0 + 2;
                        const int * q0 = (const int *) b0->qs + j0;
                        const int * q1 = (const int *) b1->qs + j0;
                        const int u0 = __ldg(&q0[0]), u1 = __ldg(&q0[1]), u2 = __ldg(&q0[2]), u3 = __ldg(&q0[3]);
                        const int v0 = __ldg(&q1[0]), v1 = __ldg(&q1[1]), v2 = __ldg(&q1[2]), v3 = __ldg(&q1[3]);
                        const float d80 = __low2float(__ldg(&b0->ds));
                        const float d81 = __low2float(__ldg(&b1->ds));
                        int s0 = ggml_cuda_dp4a((vl0 & 0x0F0F0F0F) | ((vh0 << 4) & 0x30303030), u0, ggml_cuda_dp4a(0xE0E0E0E0, u0, 0));
                        s0 = ggml_cuda_dp4a((vl1 & 0x0F0F0F0F) | ((vh1 << 4) & 0x30303030), u1, ggml_cuda_dp4a(0xE0E0E0E0, u1, s0));
                        s0 = ggml_cuda_dp4a((vl2 & 0x0F0F0F0F) | ((vh2 << 4) & 0x30303030), u2, ggml_cuda_dp4a(0xE0E0E0E0, u2, s0));
                        s0 = ggml_cuda_dp4a((vl3 & 0x0F0F0F0F) | ((vh3 << 4) & 0x30303030), u3, ggml_cuda_dp4a(0xE0E0E0E0, u3, s0));
                        int s1 = ggml_cuda_dp4a(((vl0 >> 4) & 0x0F0F0F0F) | (vh0 & 0x30303030), v0, ggml_cuda_dp4a(0xE0E0E0E0, v0, 0));
                        s1 = ggml_cuda_dp4a(((vl1 >> 4) & 0x0F0F0F0F) | (vh1 & 0x30303030), v1, ggml_cuda_dp4a(0xE0E0E0E0, v1, s1));
                        s1 = ggml_cuda_dp4a(((vl2 >> 4) & 0x0F0F0F0F) | (vh2 & 0x30303030), v2, ggml_cuda_dp4a(0xE0E0E0E0, v2, s1));
                        s1 = ggml_cuda_dp4a(((vl3 >> 4) & 0x0F0F0F0F) | (vh3 & 0x30303030), v3, ggml_cuda_dp4a(0xE0E0E0E0, v3, s1));
                        acc[m] += kd0 * d80 * (float) s0 + kd1 * d81 * (float) s1;
                    }
                }
            }
        } else {
            const block_iq4_xs * bx = (const block_iq4_xs *) vx + kbx_off + kbx;
            const int iqs = 4 * sub;
            const uint2 * qp = (const uint2 *) bx->qs;
            const uint2 qv0  = __ldg(&qp[iqs >> 1]);
            const uint2 qv1  = __ldg(&qp[(iqs >> 1) + 1]);
            const int2 v0 = moe_grp_table16((int) qv0.x, moe_grp_kvalues_iq4nl);
            const int2 v1 = moe_grp_table16((int) qv0.y, moe_grp_kvalues_iq4nl);
            const int2 v2 = moe_grp_table16((int) qv1.x, moe_grp_kvalues_iq4nl);
            const int2 v3 = moe_grp_table16((int) qv1.y, moe_grp_kvalues_iq4nl);
            const int ls = (((__ldg(&bx->scales_l[iqs / 8]) >> (iqs & 4)) & 0xF) |
                            (((__ldg(&bx->scales_h) >> (iqs / 2)) & 3) << 4)) - 32;
            const float dx = __half2float(__ldg(&bx->d)) * (float) ls;
            const int ykb  = kbx * 8 + sub;
#pragma unroll
            for (int m = 0; m < MAX_C; ++m) {
                if (m < cnt) {
                    const block_q8_1 * by = yp[m] + ykb;
                    const int * u = (const int *) by->qs;
                    int s = ggml_cuda_dp4a(v0.x, __ldg(&u[0]), ggml_cuda_dp4a(v0.y, __ldg(&u[4]), 0));
                    s = ggml_cuda_dp4a(v1.x, __ldg(&u[1]), ggml_cuda_dp4a(v1.y, __ldg(&u[5]), s));
                    s = ggml_cuda_dp4a(v2.x, __ldg(&u[2]), ggml_cuda_dp4a(v2.y, __ldg(&u[6]), s));
                    s = ggml_cuda_dp4a(v3.x, __ldg(&u[3]), ggml_cuda_dp4a(v3.y, __ldg(&u[7]), s));
                    acc[m] += dx * __low2float(__ldg(&by->ds)) * (float) s;
                }
            }
        }
    }
}

// QTYPE: 0 = Q4_K (VDR=8, uint4, ds.y), 1 = Q5_K (VDR=8, uint4, ds.y),
//        2 = Q6_K (QI6_K=32, 4 thr/blk, 2x VDR=4), 3 = IQ4_XS (8 thr/blk, VDR=4).
template <int QTYPE, int NW, int RPW, int MAX_C, int RPL, typename dst_t>
__launch_bounds__(NW * 32, (NW == 4) ? 8 : (32 / NW))
static __global__ void moe_grp_mmvq_kernel(
        const void * __restrict__ vx,
        const block_q8_1 * __restrict__ vy,
        const moe_grp_plan * __restrict__ plan,
        dst_t * __restrict__ dst,
        int n_blk_x, int nrows_x, int stride_row_x, int stride_ch_x,
        int y_row_stride, int n_used, int n_ch_y,
        int64_t stride_ch_dst, int64_t stride_col_dst) {
    const int g = (int) blockIdx.y;
    if (g >= __ldg(&plan->n_unique)) {
        return;
    }

    const int exp_id = __ldg(&plan->expert[g]);
    const int cnt    = (int) __ldg(&plan->count[g]);

    const block_q8_1 * yp[MAX_C];
#pragma unroll
    for (int m = 0; m < MAX_C; ++m) {
        if (m < cnt) {
            const uint8_t tc = __ldg(&plan->tc[g][m]);
            const int t = tc >> 4;
            const int c = tc & 15;
            yp[m] = vy + ((int64_t) (n_ch_y == 1 ? 0 : c) + (int64_t) t * n_ch_y) * y_row_stride;
        } else {
            yp[m] = vy;
        }
    }

    constexpr int tpb   = (QTYPE == 3) ? 8 : 4; // threads per super-block
    constexpr int c_tpr = 32 / RPW;             // threads per row (32, 16, or 8)
    constexpr int bpi   = c_tpr / tpb;          // super-blocks per iteration per row

    const int sub_row   = (RPW > 1) ? ((int) threadIdx.x / c_tpr) : 0;
    const int lane      = (RPW > 1) ? ((int) threadIdx.x % c_tpr) : (int) threadIdx.x;
    const int sub       = lane % tpb;
    const int kbx_start = lane / tpb;
    const int base_row  = (NW * RPW * RPL) * (int) blockIdx.x + (int) threadIdx.y * RPW + sub_row;

#pragma unroll
    for (int rl = 0; rl < RPL; ++rl) {
        const int row0 = base_row + rl * (NW * RPW);
        // When RPW > 1 the caller guarantees nrows_x % RPW == 0, so this break is warp-uniform.
        if (row0 >= nrows_x) {
            break;
        }
        const int64_t kbx_off = (int64_t) exp_id * stride_ch_x + (int64_t) row0 * stride_row_x;

        float acc[MAX_C];
        moe_grp_eval_row<QTYPE, MAX_C>(vx, kbx_off, n_blk_x, kbx_start, bpi, sub, cnt, yp, acc);

#pragma unroll
        for (int m = 0; m < MAX_C; ++m) {
            if (m < cnt) {
#pragma unroll
                for (int off = c_tpr / 2; off > 0; off >>= 1) {
                    acc[m] += (RPW == 1)
                        ? __shfl_xor_sync(0xffffffffu, acc[m], off, 32)
                        : __shfl_xor_sync(__activemask(), acc[m], off, 32);
                }
            }
        }

        if (lane == 0) {
#pragma unroll
            for (int m = 0; m < MAX_C; ++m) {
                if (m < cnt) {
                    const uint8_t tc = __ldg(&plan->tc[g][m]);
                    const int t = tc >> 4;
                    const int c = tc & 15;
                    dst[(int64_t) t * stride_col_dst + (int64_t) c * stride_ch_dst + row0] = ggml_cuda_cast<dst_t>(acc[m]);
                }
            }
        }
    }
    GGML_UNUSED(n_used);
}

// Fused gate + up + SwiGLU unique-expert grouped MoE MMVQ (smem_r1: RPL=1, s_gate in smem).
// Keeps 0 bytes stack frame / 0 spills and <= 64 regs across Q4_K, Q5_K, IQ4_XS (M=2..6, F32 dst).
template <int QTYPE, int NW, int RPW, int MAX_C>
__launch_bounds__(NW * 32, (NW == 4) ? 8 : (32 / NW))
static __global__ void moe_grp_mmvq_glu_kernel(
        const void * __restrict__ vg,
        const void * __restrict__ vu,
        const block_q8_1 * __restrict__ vy,
        const moe_grp_plan * __restrict__ plan,
        float * __restrict__ dst,
        int n_blk_x, int nrows_x, int stride_row_x, int stride_ch_x,
        int y_row_stride, int n_used, int n_ch_y,
        int64_t stride_ch_dst, int64_t stride_col_dst) {
    const int g = (int) blockIdx.y;
    if (g >= __ldg(&plan->n_unique)) {
        return;
    }

    const int exp_id = __ldg(&plan->expert[g]);
    const int cnt    = (int) __ldg(&plan->count[g]);

    const block_q8_1 * yp[MAX_C];
#pragma unroll
    for (int m = 0; m < MAX_C; ++m) {
        if (m < cnt) {
            const uint8_t tc = __ldg(&plan->tc[g][m]);
            const int t = tc >> 4;
            const int c = tc & 15;
            yp[m] = vy + ((int64_t) (n_ch_y == 1 ? 0 : c) + (int64_t) t * n_ch_y) * y_row_stride;
        } else {
            yp[m] = vy;
        }
    }

    constexpr int tpb   = (QTYPE == 3) ? 8 : 4;
    constexpr int c_tpr = 32 / RPW;
    constexpr int bpi   = c_tpr / tpb;

    const int sub_row = (RPW > 1) ? ((int) threadIdx.x / c_tpr) : 0;
    const int lane    = (RPW > 1) ? ((int) threadIdx.x % c_tpr) : (int) threadIdx.x;
    const int sub     = lane % tpb;
    const int kbx_start = lane / tpb;
    const int row0    = (NW * RPW) * (int) blockIdx.x + (int) threadIdx.y * RPW + sub_row;
    if (row0 >= nrows_x) {
        return;
    }
    const int64_t kbx_off = (int64_t) exp_id * stride_ch_x + (int64_t) row0 * stride_row_x;
    const int local_r = (int) threadIdx.y * RPW + sub_row;
    __shared__ float s_gate[NW * RPW][MAX_C];

    {
        float acc[MAX_C];
        moe_grp_eval_row<QTYPE, MAX_C>(vg, kbx_off, n_blk_x, kbx_start, bpi, sub, cnt, yp, acc);
#pragma unroll
        for (int m = 0; m < MAX_C; ++m) {
            if (m < cnt) {
#pragma unroll
                for (int off = c_tpr / 2; off > 0; off >>= 1) {
                    acc[m] += (RPW == 1)
                        ? __shfl_xor_sync(0xffffffffu, acc[m], off, 32)
                        : __shfl_xor_sync(__activemask(), acc[m], off, 32);
                }
            }
        }
        if (lane == 0) {
#pragma unroll
            for (int m = 0; m < MAX_C; ++m) {
                s_gate[local_r][m] = acc[m];
            }
        }
    }

    {
        float acc[MAX_C];
        moe_grp_eval_row<QTYPE, MAX_C>(vu, kbx_off, n_blk_x, kbx_start, bpi, sub, cnt, yp, acc);
#pragma unroll
        for (int m = 0; m < MAX_C; ++m) {
            if (m < cnt) {
#pragma unroll
                for (int off = c_tpr / 2; off > 0; off >>= 1) {
                    acc[m] += (RPW == 1)
                        ? __shfl_xor_sync(0xffffffffu, acc[m], off, 32)
                        : __shfl_xor_sync(__activemask(), acc[m], off, 32);
                }
            }
        }
        if (lane == 0) {
#pragma unroll
            for (int m = 0; m < MAX_C; ++m) {
                if (m < cnt) {
                    const uint8_t tc = __ldg(&plan->tc[g][m]);
                    const int t = tc >> 4;
                    const int c = tc & 15;
                    dst[(int64_t) t * stride_col_dst + (int64_t) c * stride_ch_dst + row0] =
                        ggml_cuda_op_silu_single(s_gate[local_r][m]) * acc[m];
                }
            }
        }
    }
    GGML_UNUSED(n_used);
}

static bool moe_grp_enabled() {
    static const bool enabled = [] {
        const char * env = getenv("GGML_CUDA_MOE_GROUPED");
        return env == nullptr || atoi(env) != 0;
    }();
    return enabled;
}

struct moe_grp_cache_entry {
    const ggml_tensor * ids       = nullptr;
    const void *        ids_data  = nullptr;
    int                 n_used    = 0;
    int                 n_tok     = 0;
    int                 ids_str   = 0;
    cudaStream_t        stream    = nullptr;
};

static thread_local moe_grp_cache_entry moe_grp_last[GGML_CUDA_MAX_DEVICES];
static moe_grp_plan * moe_grp_plans[GGML_CUDA_MAX_DEVICES] = {};
static std::mutex moe_grp_plan_mutex;

static moe_grp_plan * moe_grp_get_plan_buf(int device) {
    if (moe_grp_plans[device] == nullptr) {
        std::lock_guard<std::mutex> lock(moe_grp_plan_mutex);
        if (moe_grp_plans[device] == nullptr) {
            CUDA_CHECK(cudaMalloc(&moe_grp_plans[device], sizeof(moe_grp_plan)));
        }
    }
    return moe_grp_plans[device];
}

void ggml_cuda_moe_grouped_reset_cache(int device) {
    if (device >= 0 && device < GGML_CUDA_MAX_DEVICES) {
        moe_grp_last[device] = {};
    }
}

bool ggml_cuda_should_use_moe_grouped(
        const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, const ggml_tensor * dst, int cc) {
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || cc < GGML_CUDA_CC_VOLTA || cc >= GGML_CUDA_CC_TURING) {
        return false;
    }
    if (!moe_grp_enabled() || ids == nullptr) {
        return false;
    }
    if (ggml_get_src_scale(dst, 0) != nullptr) {
        return false;
    }
    if (src1->type != GGML_TYPE_F32 || src1->nb[0] != sizeof(float)) {
        return false;
    }
    if (dst->type != GGML_TYPE_F32 && dst->type != GGML_TYPE_BF16) {
        return false;
    }
    if (ids->type != GGML_TYPE_I32 || ids->nb[0] != sizeof(int32_t)) {
        return false;
    }
    switch (src0->type) {
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
            // uint4 loads on block_q4_K (144B) / block_q5_K (176B) require 16-byte alignment.
            if (((uintptr_t) src0->data & 15) != 0) {
                return false;
            }
            break;
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_IQ4_XS:
            break;
        default:
            return false;
    }
    const int64_t n_tok  = dst->ne[2];
    const int64_t n_used = ids->ne[0];
    if (n_tok < 2 || n_tok > MOE_GRP_MAX_BATCH || n_used < 1 || n_used > 16 || n_tok * n_used > MOE_GRP_MAX_SLOTS) {
        return false;
    }
    if (src0->ne[0] % QK_K != 0 || src0->ne[3] != 1 || src1->ne[3] != 1 || dst->ne[3] != 1) {
        return false;
    }
    if (src1->ne[1] != 1 && src1->ne[1] != n_used) {
        return false;
    }
    if (src1->ne[2] != n_tok || ids->ne[1] != n_tok || dst->ne[1] != n_used) {
        return false;
    }
    const size_t ts_src0 = ggml_type_size(src0->type);
    const size_t ts_dst  = ggml_type_size(dst->type);
    if (src0->nb[0] != ts_src0 || dst->nb[0] != ts_dst) {
        return false;
    }
    if ((src0->nb[1] % ts_src0) != 0 || (src0->nb[2] % ts_src0) != 0) {
        return false;
    }
    if (ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
        return false;
    }
    return true;
}

template <int QTYPE, int MAX_C, typename dst_t>
static void moe_grp_dispatch_cfg(
        const void * vx, const block_q8_1 * vy, const moe_grp_plan * plan, dst_t * dst,
        int n_blk_x, int nrows_x, int stride_row_x, int stride_ch_x,
        int y_row_stride, int n_used, int n_ch_y, int tot,
        int64_t stride_ch_dst, int64_t stride_col_dst, cudaStream_t stream) {
    constexpr int NW  = 4;
    constexpr int RPL = 2;

    auto launch = [&](auto rpw_tag) {
        constexpr int RPW = decltype(rpw_tag)::value;
        const dim3 grid((nrows_x + NW * RPW * RPL - 1) / (NW * RPW * RPL), tot, 1);
        const dim3 block(32, NW, 1);
        moe_grp_mmvq_kernel<QTYPE, NW, RPW, MAX_C, RPL, dst_t><<<grid, block, 0, stream>>>(
            vx, vy, plan, dst,
            n_blk_x, nrows_x, stride_row_x, stride_ch_x,
            y_row_stride, n_used, n_ch_y, stride_ch_dst, stride_col_dst);
    };

    // Winning (NW=4, RPW, RPL=2) configs from sm_72 probe_moe_vdr8.
    int want_rpw = 2;
    if constexpr (QTYPE == 0) { // Q4_K
        want_rpw = (n_blk_x <= 2) ? 4 : 2;
    } else if constexpr (QTYPE == 1) { // Q5_K
        want_rpw = (n_blk_x <= 2) ? 4 : 2; // down (K<=512): rpw=4; gate/up: rpw=2
    } else if constexpr (QTYPE == 2) { // Q6_K down
        want_rpw = 4;
    } else { // IQ4_XS gate/up
        want_rpw = (MAX_C >= 3) ? 4 : 1;
    }

    if (want_rpw == 4 && (nrows_x % 4) == 0) {
        launch(std::integral_constant<int, 4>{});
    } else if (want_rpw >= 2 && (nrows_x % 2) == 0) {
        launch(std::integral_constant<int, 2>{});
    } else {
        launch(std::integral_constant<int, 1>{});
    }
}

void ggml_cuda_mul_mat_vec_q_moe_grouped(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst,
        const char * prequantized_y) {
    GGML_ASSERT(prequantized_y != nullptr);

    const int dev = ctx.device;
    cudaStream_t stream = ctx.stream();

    const int n_used     = (int) ids->ne[0];
    const int n_tok      = (int) dst->ne[2];
    const int ids_stride = (int) (ids->nb[1] / sizeof(int32_t));
    const int tot        = n_used * n_tok;

    const int n_blk_x      = (int) (src0->ne[0] / QK_K);
    const int nrows_x      = (int) src0->ne[1];
    const size_t ts_src0   = ggml_type_size(src0->type);
    const size_t ts_dst    = ggml_type_size(dst->type);
    const int stride_row_x = (int) (src0->nb[1] / ts_src0);
    const int stride_ch_x  = (int) (src0->nb[2] / ts_src0);

    const int64_t ne10_padded = GGML_PAD(src1->ne[0], MATRIX_ROW_PADDING);
    const int y_row_stride    = (int) (ne10_padded / QK8_1);
    const int n_ch_y          = (int) src1->ne[1];

    const int64_t stride_ch_dst  = dst->nb[1] / ts_dst;
    const int64_t stride_col_dst = dst->nb[2] / ts_dst;

    moe_grp_plan * plan = moe_grp_get_plan_buf(dev);
    auto & cache = moe_grp_last[dev];
    const bool hit = (cache.ids == ids && cache.ids_data == ids->data &&
                      cache.n_used == n_used && cache.n_tok == n_tok &&
                      cache.ids_str == ids_stride && cache.stream == stream);
    if (!hit) {
        auto build = [&](auto maxc_t) {
            constexpr int MAX_C = decltype(maxc_t)::value;
            moe_grp_build_plan<MAX_C><<<1, 32, 0, stream>>>(
                (const int32_t *) ids->data, plan, n_used, n_tok, ids_stride);
        };
        switch (n_tok) {
            case 2: build(std::integral_constant<int, 2>{}); break;
            case 3: build(std::integral_constant<int, 3>{}); break;
            case 4: build(std::integral_constant<int, 4>{}); break;
            case 5: build(std::integral_constant<int, 5>{}); break;
            default: build(std::integral_constant<int, 6>{}); break;
        }
        cache.ids      = ids;
        cache.ids_data = ids->data;
        cache.n_used   = n_used;
        cache.n_tok    = n_tok;
        cache.ids_str  = ids_stride;
        cache.stream   = stream;
    }

    auto dispatch_type = [&](auto qtype_t, auto maxc_t) {
        constexpr int QTYPE = decltype(qtype_t)::value;
        constexpr int MAX_C = decltype(maxc_t)::value;
        if (dst->type == GGML_TYPE_BF16) {
            moe_grp_dispatch_cfg<QTYPE, MAX_C, nv_bfloat16>(
                src0->data, (const block_q8_1 *) prequantized_y, plan, (nv_bfloat16 *) dst->data,
                n_blk_x, nrows_x, stride_row_x, stride_ch_x,
                y_row_stride, n_used, n_ch_y, tot, stride_ch_dst, stride_col_dst, stream);
        } else {
            moe_grp_dispatch_cfg<QTYPE, MAX_C, float>(
                src0->data, (const block_q8_1 *) prequantized_y, plan, (float *) dst->data,
                n_blk_x, nrows_x, stride_row_x, stride_ch_x,
                y_row_stride, n_used, n_ch_y, tot, stride_ch_dst, stride_col_dst, stream);
        }
    };

    auto dispatch_maxc = [&](auto maxc_t) {
        switch (src0->type) {
            case GGML_TYPE_Q4_K:   dispatch_type(std::integral_constant<int, 0>{}, maxc_t); break;
            case GGML_TYPE_Q5_K:   dispatch_type(std::integral_constant<int, 1>{}, maxc_t); break;
            case GGML_TYPE_Q6_K:   dispatch_type(std::integral_constant<int, 2>{}, maxc_t); break;
            case GGML_TYPE_IQ4_XS: dispatch_type(std::integral_constant<int, 3>{}, maxc_t); break;
            default: GGML_ABORT("unsupported type in ggml_cuda_mul_mat_vec_q_moe_grouped");
        }
    };

    switch (n_tok) {
        case 2: dispatch_maxc(std::integral_constant<int, 2>{}); break;
        case 3: dispatch_maxc(std::integral_constant<int, 3>{}); break;
        case 4: dispatch_maxc(std::integral_constant<int, 4>{}); break;
        case 5: dispatch_maxc(std::integral_constant<int, 5>{}); break;
        default: dispatch_maxc(std::integral_constant<int, 6>{}); break;
    }
}

static bool moe_grp_glu_enabled() {
    static const bool enabled = [] {
        const char * env = getenv("GGML_CUDA_MOE_GROUPED_GLU");
        return env == nullptr || atoi(env) != 0;
    }();
    return enabled;
}

bool ggml_cuda_should_use_moe_grouped_glu(
        const ggml_tensor * up, const ggml_tensor * gate, const ggml_tensor * glu) {
    if (!moe_grp_enabled() || !moe_grp_glu_enabled() || !up || !gate || !glu) {
        return false;
    }
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || cc < GGML_CUDA_CC_VOLTA || cc >= GGML_CUDA_CC_TURING) {
        return false;
    }
    if (glu->op != GGML_OP_GLU || ggml_get_glu_op(glu) != GGML_GLU_OP_SWIGLU || glu->type != GGML_TYPE_F32) {
        return false;
    }
    if (ggml_get_op_params_i32(glu, 1) != 0) {
        return false;
    }
    const ggml_tensor * w_up   = up->src[0];
    const ggml_tensor * w_gate = gate->src[0];
    const ggml_tensor * src1   = up->src[1];
    const ggml_tensor * ids    = up->src[2];
    if (!w_up || !w_gate || !src1 || !ids) {
        return false;
    }
    if (w_up->type != GGML_TYPE_Q4_K && w_up->type != GGML_TYPE_Q5_K && w_up->type != GGML_TYPE_IQ4_XS) {
        return false;
    }
    if (w_gate->type != w_up->type || !ggml_are_same_shape(w_up, w_gate) || !ggml_are_same_stride(w_up, w_gate)) {
        return false;
    }
    if ((w_up->type == GGML_TYPE_Q4_K || w_up->type == GGML_TYPE_Q5_K) &&
            (((uintptr_t) w_up->data & 15) != 0 || ((uintptr_t) w_gate->data & 15) != 0)) {
        return false;
    }
    if (ggml_get_src_scale(up, 0) != nullptr || ggml_get_src_scale(gate, 0) != nullptr) {
        return false;
    }
    if (!ggml_are_same_shape(glu, up) || !ggml_is_contiguous(glu)) {
        return false;
    }
    return ggml_cuda_should_use_moe_grouped(w_up, src1, ids, glu, cc);
}

template <int QTYPE, int MAX_C>
static void moe_grp_glu_dispatch_cfg(
        const void * vg, const void * vu, const block_q8_1 * vy, const moe_grp_plan * plan, float * dst,
        int n_blk_x, int nrows_x, int stride_row_x, int stride_ch_x,
        int y_row_stride, int n_used, int n_ch_y, int tot,
        int64_t stride_ch_dst, int64_t stride_col_dst, cudaStream_t stream) {
    constexpr int NW = 4;
    auto launch = [&](auto rpw_tag) {
        constexpr int RPW = decltype(rpw_tag)::value;
        const dim3 grid((nrows_x + NW * RPW - 1) / (NW * RPW), tot, 1);
        const dim3 block(32, NW, 1);
        moe_grp_mmvq_glu_kernel<QTYPE, NW, RPW, MAX_C><<<grid, block, 0, stream>>>(
            vg, vu, vy, plan, dst,
            n_blk_x, nrows_x, stride_row_x, stride_ch_x,
            y_row_stride, n_used, n_ch_y, stride_ch_dst, stride_col_dst);
    };
    int want_rpw = (QTYPE == 3) ? ((MAX_C >= 3) ? 4 : 1) : 2;
    if (want_rpw == 4 && (nrows_x % 4) == 0) {
        launch(std::integral_constant<int, 4>{});
    } else if (want_rpw >= 2 && (nrows_x % 2) == 0) {
        launch(std::integral_constant<int, 2>{});
    } else {
        launch(std::integral_constant<int, 1>{});
    }
}

void ggml_cuda_mul_mat_vec_q_moe_grouped_glu(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * w_gate, const ggml_tensor * w_up,
        const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * glu) {
    const int dev = ctx.device;
    cudaStream_t stream = ctx.stream();

    const int64_t ne10_padded = GGML_PAD(src1->ne[0], MATRIX_ROW_PADDING);
    ggml_cuda_pool_alloc<char> q8_tmp;
    const char * preq_y = (const char *) ggml_cuda_convert_lookup(ctx, src1, GGML_TYPE_Q8_1);
    if (preq_y == nullptr) {
        const size_t q8_bytes = (size_t) (src1->ne[3] * src1->ne[2] * src1->ne[1] * ne10_padded) * sizeof(block_q8_1) / QK8_1;
        q8_tmp.alloc(ctx.pool(), q8_bytes);
        const int64_t s11 = src1->nb[1] / sizeof(float);
        const int64_t s12 = src1->nb[2] / sizeof(float);
        const int64_t s13 = src1->nb[3] / sizeof(float);
        quantize_row_q8_1_cuda(
            src1->data, src1->type, q8_tmp.get(),
            src1->ne[0], s11, s12, s13, ne10_padded,
            src1->ne[1], src1->ne[2], src1->ne[3], stream);
        preq_y = q8_tmp.get();
    }

    const int n_used     = (int) ids->ne[0];
    const int n_tok      = (int) glu->ne[2];
    const int ids_stride = (int) (ids->nb[1] / sizeof(int32_t));
    const int tot        = n_used * n_tok;

    const int n_blk_x      = (int) (w_up->ne[0] / QK_K);
    const int nrows_x      = (int) w_up->ne[1];
    const size_t ts_src0   = ggml_type_size(w_up->type);
    const int stride_row_x = (int) (w_up->nb[1] / ts_src0);
    const int stride_ch_x  = (int) (w_up->nb[2] / ts_src0);

    const int y_row_stride = (int) (ne10_padded / QK8_1);
    const int n_ch_y       = (int) src1->ne[1];

    const int64_t stride_ch_dst  = glu->nb[1] / sizeof(float);
    const int64_t stride_col_dst = glu->nb[2] / sizeof(float);

    moe_grp_plan * plan = moe_grp_get_plan_buf(dev);
    auto & cache = moe_grp_last[dev];
    const bool hit = (cache.ids == ids && cache.ids_data == ids->data &&
                      cache.n_used == n_used && cache.n_tok == n_tok &&
                      cache.ids_str == ids_stride && cache.stream == stream);
    if (!hit) {
        auto build = [&](auto maxc_t) {
            constexpr int MAX_C = decltype(maxc_t)::value;
            moe_grp_build_plan<MAX_C><<<1, 32, 0, stream>>>(
                (const int32_t *) ids->data, plan, n_used, n_tok, ids_stride);
        };
        switch (n_tok) {
            case 2: build(std::integral_constant<int, 2>{}); break;
            case 3: build(std::integral_constant<int, 3>{}); break;
            case 4: build(std::integral_constant<int, 4>{}); break;
            case 5: build(std::integral_constant<int, 5>{}); break;
            default: build(std::integral_constant<int, 6>{}); break;
        }
        cache.ids      = ids;
        cache.ids_data = ids->data;
        cache.n_used   = n_used;
        cache.n_tok    = n_tok;
        cache.ids_str  = ids_stride;
        cache.stream   = stream;
    }

    auto dispatch_maxc = [&](auto maxc_t) {
        constexpr int MAX_C = decltype(maxc_t)::value;
        switch (w_up->type) {
            case GGML_TYPE_Q4_K:
                moe_grp_glu_dispatch_cfg<0, MAX_C>(w_gate->data, w_up->data, (const block_q8_1 *) preq_y, plan, (float *) glu->data,
                    n_blk_x, nrows_x, stride_row_x, stride_ch_x, y_row_stride, n_used, n_ch_y, tot, stride_ch_dst, stride_col_dst, stream);
                break;
            case GGML_TYPE_Q5_K:
                moe_grp_glu_dispatch_cfg<1, MAX_C>(w_gate->data, w_up->data, (const block_q8_1 *) preq_y, plan, (float *) glu->data,
                    n_blk_x, nrows_x, stride_row_x, stride_ch_x, y_row_stride, n_used, n_ch_y, tot, stride_ch_dst, stride_col_dst, stream);
                break;
            case GGML_TYPE_IQ4_XS:
                moe_grp_glu_dispatch_cfg<3, MAX_C>(w_gate->data, w_up->data, (const block_q8_1 *) preq_y, plan, (float *) glu->data,
                    n_blk_x, nrows_x, stride_row_x, stride_ch_x, y_row_stride, n_used, n_ch_y, tot, stride_ch_dst, stride_col_dst, stream);
                break;
            default:
                GGML_ABORT("unsupported type in ggml_cuda_mul_mat_vec_q_moe_grouped_glu");
        }
    };

    switch (n_tok) {
        case 2: dispatch_maxc(std::integral_constant<int, 2>{}); break;
        case 3: dispatch_maxc(std::integral_constant<int, 3>{}); break;
        case 4: dispatch_maxc(std::integral_constant<int, 4>{}); break;
        case 5: dispatch_maxc(std::integral_constant<int, 5>{}); break;
        default: dispatch_maxc(std::integral_constant<int, 6>{}); break;
    }
}

#else

void ggml_cuda_moe_grouped_reset_cache(int) {}

bool ggml_cuda_should_use_moe_grouped(
        const ggml_tensor *, const ggml_tensor *, const ggml_tensor *, const ggml_tensor *, int) {
    return false;
}

void ggml_cuda_mul_mat_vec_q_moe_grouped(
        ggml_backend_cuda_context &,
        const ggml_tensor *, const ggml_tensor *, const ggml_tensor *, ggml_tensor *,
        const char *) {
    GGML_ABORT("not supported");
}

bool ggml_cuda_should_use_moe_grouped_glu(const ggml_tensor *, const ggml_tensor *, const ggml_tensor *) {
    return false;
}

void ggml_cuda_mul_mat_vec_q_moe_grouped_glu(
        ggml_backend_cuda_context &,
        const ggml_tensor *, const ggml_tensor *, const ggml_tensor *, const ggml_tensor *, ggml_tensor *) {
    GGML_ABORT("not supported");
}

#endif
