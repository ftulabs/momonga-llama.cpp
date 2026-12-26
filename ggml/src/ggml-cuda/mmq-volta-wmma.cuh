#include "common-arch.cuh"
#pragma once

#include "common.cuh"
#include "mmid.cuh"
#include "mmid-volta.cuh"

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA && __CUDA_ARCH__ < GGML_CUDA_CC_TURING
#include <mma.h>
#endif

static __global__ void wmma_f32_to_f16_rows(
        const float * __restrict__ src,
        __half      * __restrict__ dst,
        int64_t K, int64_t s11, int64_t n_rows) {
    const int64_t k4 = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t row = blockIdx.y;
    if (row >= n_rows || k4 * 4 >= K) {
        return;
    }
    const float4 v = *((const float4 *) (src + row * s11 + k4 * 4));
    __half2 h0 = __floats2half2_rn(v.x, v.y);
    __half2 h1 = __floats2half2_rn(v.z, v.w);
    uint2 u;
    u.x = *reinterpret_cast<const uint32_t *>(&h0);
    u.y = *reinterpret_cast<const uint32_t *>(&h1);
    ((uint2 *) (dst + row * K))[k4] = u;
}

// Fast expert-aligned MoE routing kernels (zero seam-splitting across J_TOK boundaries).
// Reduces tile count from ~511 -> ~374 at T=2048, E=256, k=8 and cuts routing latency ~7x.
static __global__ void wmma_ids_count_kernel(
        const int32_t * __restrict__ ids,
        int32_t * __restrict__ counts,
        int n_tokens, int n_expert_used, int si1, int n_experts) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = n_tokens * n_expert_used;
    if (idx >= total) {
        return;
    }
    const int it  = idx / n_expert_used;
    const int iex = idx - it * n_expert_used;
    const int e   = ids[it * si1 + iex];
    if (e >= 0 && e < n_experts) {
        atomicAdd(&counts[e], 1);
    }
}

static __global__ void wmma_ids_scan_tiles_kernel(
        const int32_t * __restrict__ counts,
        int32_t * __restrict__ write_pos,
        ggml_cuda_mm_id_tile_spec * __restrict__ tile_spec,
        int n_experts, int J_tok, int ntj) {
    constexpr int BLOCK = 256;
    __shared__ int32_t s_col[BLOCK];
    __shared__ int32_t s_tile[BLOCK];
    const int tid = threadIdx.x;

    int32_t carry_col  = 0;
    int32_t carry_tile = 0;

    for (int base = 0; base < n_experts; base += BLOCK) {
        const int e = base + tid;
        const int32_t cnt = (e < n_experts) ? counts[e] : 0;
        const int32_t nte = (cnt > 0) ? ((cnt + J_tok - 1) / J_tok) : 0;
        s_col[tid]  = cnt;
        s_tile[tid] = nte;
        __syncthreads();

        // Inclusive scan across 256 entries
        for (int off = 1; off < BLOCK; off <<= 1) {
            const int32_t vc = (tid >= off) ? s_col[tid - off] : 0;
            const int32_t vt = (tid >= off) ? s_tile[tid - off] : 0;
            __syncthreads();
            s_col[tid]  += vc;
            s_tile[tid] += vt;
            __syncthreads();
        }

        const int32_t col_start  = carry_col  + s_col[tid]  - cnt;
        const int32_t tile_start = carry_tile + s_tile[tid] - nte;
        if (e < n_experts) {
            write_pos[e] = col_start;
            for (int t = 0; t < nte; ++t) {
                const int ti = tile_start + t;
                if (ti < ntj) {
                    const int cl = col_start + t * J_tok;
                    const int ch = min(cl + J_tok, col_start + cnt);
                    tile_spec[ti] = { e, cl, ch, 0 };
                }
            }
        }
        carry_col  += s_col[BLOCK - 1];
        carry_tile += s_tile[BLOCK - 1];
        __syncthreads();
    }

    for (int ti = carry_tile + tid; ti < ntj; ti += BLOCK) {
        tile_spec[ti] = { -1, 0, 0, 0 };
    }
}

template <typename dst_t>
static __global__ void wmma_ids_scatter_kernel(
        const int32_t * __restrict__ ids,
        int32_t * __restrict__ write_pos,
        int32_t * __restrict__ ids_src1,
        int32_t * __restrict__ ids_dst,
        dst_t * __restrict__ dst,
        int n_tokens, int n_expert_used, int nchannels_y,
        int si1, int sis1, int n_experts, int nrows,
        int64_t stride_channel_dst, int64_t stride_col_dst) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = n_tokens * n_expert_used;
    if (idx >= total) {
        return;
    }
    const int it  = idx / n_expert_used;
    const int iex = idx - it * n_expert_used;
    const int e   = ids[it * si1 + iex];
    if (e >= 0 && e < n_experts) {
        const int pos = atomicAdd(&write_pos[e], 1);
        ids_src1[pos] = it * sis1 + (iex % nchannels_y);
        ids_dst[pos]  = it * n_expert_used + iex;
    } else if (e < 0 && dst != nullptr) {
        dst_t * dst_row = dst + (int64_t) it * stride_col_dst + (int64_t) iex * stride_channel_dst;
        for (int i = 0; i < nrows; ++i) {
            dst_row[i] = ggml_cuda_cast<dst_t>(0.0f);
        }
    }
}

static __device__ __forceinline__ void wmma_get_sc_min_k4(
        int j, uint32_t y, uint32_t z, uint32_t w, uint32_t & d, uint32_t & m) {
    if (j < 4) {
        d = (y >> (8 * j)) & 63u;
        m = (z >> (8 * j)) & 63u;
    } else {
        const int s = 8 * (j - 4);
        d = ((w >> s) & 0xFu) | (((y >> (s + 6)) & 3u) << 4);
        m = ((w >> (s + 4)) & 0xFu) | (((z >> (s + 6)) & 3u) << 4);
    }
}

static __device__ __forceinline__ __half2 wmma_u16x2_bias_to_h2(uint32_t packed, __half2 bias) {
    return __hsub2(*reinterpret_cast<const __half2 *>(&packed), bias);
}

static __device__ __forceinline__ void wmma_unpack_q4k_half(
        int il, uint4 hdr, uint4 q16, __half * dst_lo, __half * dst_hi) {
    const __half2 dm = *reinterpret_cast<const __half2 *>(&hdr.x);
    const float dall = __half2float(__low2half(dm));
    const float dmin = __half2float(__high2half(dm));
    uint32_t sc1, m1, sc2, m2;
    wmma_get_sc_min_k4(2 * il + 0, hdr.y, hdr.z, hdr.w, sc1, m1);
    wmma_get_sc_min_k4(2 * il + 1, hdr.y, hdr.z, hdr.w, sc2, m2);
    const __half2 d1   = __float2half2_rn(dall * (float) sc1);
    const __half2 mn1  = __float2half2_rn(-dmin * (float) m1);
    const __half2 d2   = __float2half2_rn(dall * (float) sc2);
    const __half2 mn2  = __float2half2_rn(-dmin * (float) m2);
    const __half2 bias = __float2half2_rn(1024.0f);

    __half2 lo_r[8], hi_r[8];
    const uint32_t words[4] = { q16.x, q16.y, q16.z, q16.w };
    #pragma unroll
    for (int w = 0; w < 4; ++w) {
        const uint32_t qw = words[w];
        const uint32_t plo0 = ((qw & 0x000Fu) | ((qw & 0x0F00u) << 8)) | 0x64006400u;
        const uint32_t plo1 = (((qw >> 16) & 0x000Fu) | ((qw >> 8) & 0x0F0000u)) | 0x64006400u;
        const uint32_t phi0 = (((qw >> 4) & 0x000Fu) | ((qw & 0xF000u) << 4)) | 0x64006400u;
        const uint32_t phi1 = (((qw >> 20) & 0x000Fu) | ((qw >> 12) & 0x0F0000u)) | 0x64006400u;
        lo_r[w * 2 + 0] = __hfma2(d1, wmma_u16x2_bias_to_h2(plo0, bias), mn1);
        lo_r[w * 2 + 1] = __hfma2(d1, wmma_u16x2_bias_to_h2(plo1, bias), mn1);
        hi_r[w * 2 + 0] = __hfma2(d2, wmma_u16x2_bias_to_h2(phi0, bias), mn2);
        hi_r[w * 2 + 1] = __hfma2(d2, wmma_u16x2_bias_to_h2(phi1, bias), mn2);
    }
    *(uint4 *) (dst_lo + 0) = *(uint4 *) (&lo_r[0]);
    *(uint4 *) (dst_lo + 8) = *(uint4 *) (&lo_r[4]);
    *(uint4 *) (dst_hi + 0) = *(uint4 *) (&hi_r[0]);
    *(uint4 *) (dst_hi + 8) = *(uint4 *) (&hi_r[4]);
}

static __device__ __forceinline__ void wmma_unpack_q5k_half(
        int il, uint4 hdr, uint4 q16, uint4 qh16, __half * dst_lo, __half * dst_hi) {
    const __half2 dm = *reinterpret_cast<const __half2 *>(&hdr.x);
    const float dall = __half2float(__low2half(dm));
    const float dmin = __half2float(__high2half(dm));
    uint32_t sc1, m1, sc2, m2;
    wmma_get_sc_min_k4(2 * il + 0, hdr.y, hdr.z, hdr.w, sc1, m1);
    wmma_get_sc_min_k4(2 * il + 1, hdr.y, hdr.z, hdr.w, sc2, m2);
    const __half2 d1   = __float2half2_rn(dall * (float) sc1);
    const __half2 mn1  = __float2half2_rn(-dmin * (float) m1);
    const __half2 d2   = __float2half2_rn(dall * (float) sc2);
    const __half2 mn2  = __float2half2_rn(-dmin * (float) m2);
    const __half2 bias = __float2half2_rn(1024.0f);

    const int sh_lo = 2 * il;
    const int sh_hi = 2 * il + 1;
    __half2 lo_r[8], hi_r[8];
    const uint32_t words[4]  = { q16.x, q16.y, q16.z, q16.w };
    const uint32_t hwords[4] = { qh16.x, qh16.y, qh16.z, qh16.w };
    #pragma unroll
    for (int w = 0; w < 4; ++w) {
        const uint32_t qlo = (words[w] & 0x0F0F0F0Fu) | (((hwords[w] >> sh_lo) & 0x01010101u) << 4);
        const uint32_t qhi = ((words[w] >> 4) & 0x0F0F0F0Fu) | (((hwords[w] >> sh_hi) & 0x01010101u) << 4);
        const uint32_t plo0 = ((qlo & 0x00FFu) | ((qlo & 0xFF00u) << 8)) | 0x64006400u;
        const uint32_t plo1 = (((qlo >> 16) & 0x00FFu) | ((qlo >> 8) & 0xFF0000u)) | 0x64006400u;
        const uint32_t phi0 = ((qhi & 0x00FFu) | ((qhi & 0xFF00u) << 8)) | 0x64006400u;
        const uint32_t phi1 = (((qhi >> 16) & 0x00FFu) | ((qhi >> 8) & 0xFF0000u)) | 0x64006400u;
        lo_r[w * 2 + 0] = __hfma2(d1, wmma_u16x2_bias_to_h2(plo0, bias), mn1);
        lo_r[w * 2 + 1] = __hfma2(d1, wmma_u16x2_bias_to_h2(plo1, bias), mn1);
        hi_r[w * 2 + 0] = __hfma2(d2, wmma_u16x2_bias_to_h2(phi0, bias), mn2);
        hi_r[w * 2 + 1] = __hfma2(d2, wmma_u16x2_bias_to_h2(phi1, bias), mn2);
    }
    *(uint4 *) (dst_lo + 0) = *(uint4 *) (&lo_r[0]);
    *(uint4 *) (dst_lo + 8) = *(uint4 *) (&lo_r[4]);
    *(uint4 *) (dst_hi + 0) = *(uint4 *) (&hi_r[0]);
    *(uint4 *) (dst_hi + 8) = *(uint4 *) (&hi_r[4]);
}

// Loads 16 bytes from a 2-byte-aligned address using aligned uint32_t loads + funnelshift.
// Safe when src0->data is >= 4-byte aligned (if addr % 4 == 2, addr - 2 is strictly >= src0->data).
static __device__ __forceinline__ uint4 wmma_load_u16b_align2(const void * ptr) {
    const uintptr_t addr = (uintptr_t) ptr;
    if ((addr & 3u) == 0u) {
        if ((addr & 15u) == 0u) {
            return *(const uint4 *) ptr;
        }
        const uint32_t * p = (const uint32_t *) ptr;
        return make_uint4(p[0], p[1], p[2], p[3]);
    }
    const uint32_t * p = (const uint32_t *) (addr - 2u);
    const uint32_t w0 = p[0], w1 = p[1], w2 = p[2], w3 = p[3], w4 = p[4];
    return make_uint4(
        __funnelshift_r(w0, w1, 16),
        __funnelshift_r(w1, w2, 16),
        __funnelshift_r(w2, w3, 16),
        __funnelshift_r(w3, w4, 16));
}

static __device__ __forceinline__ void wmma_unpack_q6k_half(
        int il, float dall, uint16_t sc_pair_raw, uint4 ql0, uint4 ql1, uint4 qh,
        __half * dst_lo, __half * dst_hi) {
    const __half2 d1 = __float2half2_rn(dall * (float) (int8_t) (sc_pair_raw & 0xFF));
    const __half2 d2 = __float2half2_rn(dall * (float) (int8_t) (sc_pair_raw >> 8));
    const int is_hi = il & 1;
    const int ql_sh = is_hi * 4;
    const int qh_sh0 = is_hi * 4;
    const int qh_sh1 = is_hi * 4 + 2;
    const __half2 bias = __float2half2_rn(1056.0f);

    __half2 lo_r[8], hi_r[8];
    const uint32_t aw[4] = { ql0.x, ql0.y, ql0.z, ql0.w };
    const uint32_t bw[4] = { ql1.x, ql1.y, ql1.z, ql1.w };
    const uint32_t hw[4] = { qh.x,  qh.y,  qh.z,  qh.w  };
    #pragma unroll
    for (int w = 0; w < 4; ++w) {
        const uint32_t va = ((aw[w] >> ql_sh) & 0x0F0F0F0Fu) | (((hw[w] >> qh_sh0) & 0x03030303u) << 4);
        const uint32_t vb = ((bw[w] >> ql_sh) & 0x0F0F0F0Fu) | (((hw[w] >> qh_sh1) & 0x03030303u) << 4);
        const uint32_t pa0 = ((va & 0x00FFu) | ((va & 0xFF00u) << 8)) | 0x64006400u;
        const uint32_t pa1 = (((va >> 16) & 0x00FFu) | ((va >> 8) & 0xFF0000u)) | 0x64006400u;
        const uint32_t pb0 = ((vb & 0x00FFu) | ((vb & 0xFF00u) << 8)) | 0x64006400u;
        const uint32_t pb1 = (((vb >> 16) & 0x00FFu) | ((vb >> 8) & 0xFF0000u)) | 0x64006400u;
        lo_r[w * 2 + 0] = __hmul2(d1, wmma_u16x2_bias_to_h2(pa0, bias));
        lo_r[w * 2 + 1] = __hmul2(d1, wmma_u16x2_bias_to_h2(pa1, bias));
        hi_r[w * 2 + 0] = __hmul2(d2, wmma_u16x2_bias_to_h2(pb0, bias));
        hi_r[w * 2 + 1] = __hmul2(d2, wmma_u16x2_bias_to_h2(pb1, bias));
    }
    *(uint4 *) (dst_lo + 0) = *(uint4 *) (&lo_r[0]);
    *(uint4 *) (dst_lo + 8) = *(uint4 *) (&lo_r[4]);
    *(uint4 *) (dst_hi + 0) = *(uint4 *) (&hi_r[0]);
    *(uint4 *) (dst_hi + 8) = *(uint4 *) (&hi_r[4]);
}

// Warp-register IQ4_NL LUT initialization (avoids global __constant__ cache serialization).
static __device__ __forceinline__ __half wmma_init_iq4nl_reg(int lane) {
    static constexpr int8_t lut[16] = {
        -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
    };
    return __float2half((float) lut[lane & 15]);
}

// Must be called unconditionally across all 32 lanes of a warp so __shfl_sync never diverges.
static __device__ __forceinline__ void wmma_unpack_iq4xs_half(
        __half reg_lut, int ib, uint2 hdr, uint2 q0, uint2 q1, __half * dst32, bool write_smem) {
    const uint16_t d_bits   = (uint16_t) (hdr.x & 0xFFFFu);
    const uint16_t scales_h = (uint16_t) (hdr.x >> 16);
    const __half d_h = *reinterpret_cast<const __half *>(&d_bits);
    const int scl = (int) ((hdr.y >> (8 * (ib >> 1))) >> (4 * (ib & 1))) & 0xF;
    const int ls  = scl | (((scales_h >> (2 * ib)) & 3) << 4);
    const __half2 dl = __float2half2_rn(__half2float(d_h) * (float) (ls - 32));
    const uint32_t ws[4] = { q0.x, q0.y, q1.x, q1.y };
    __half2 lo_r[8], hi_r[8];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t qw = ws[i];
        lo_r[i * 2 + 0] = __hmul2(dl, __halves2half2(__shfl_sync(0xffffffffu, reg_lut, (qw >>  0) & 0xFu),
                                                     __shfl_sync(0xffffffffu, reg_lut, (qw >>  8) & 0xFu)));
        lo_r[i * 2 + 1] = __hmul2(dl, __halves2half2(__shfl_sync(0xffffffffu, reg_lut, (qw >> 16) & 0xFu),
                                                     __shfl_sync(0xffffffffu, reg_lut, (qw >> 24) & 0xFu)));
        hi_r[i * 2 + 0] = __hmul2(dl, __halves2half2(__shfl_sync(0xffffffffu, reg_lut, (qw >>  4) & 0xFu),
                                                     __shfl_sync(0xffffffffu, reg_lut, (qw >> 12) & 0xFu)));
        hi_r[i * 2 + 1] = __hmul2(dl, __halves2half2(__shfl_sync(0xffffffffu, reg_lut, (qw >> 20) & 0xFu),
                                                     __shfl_sync(0xffffffffu, reg_lut, (qw >> 28) & 0xFu)));
    }
    if (write_smem) {
        *(uint4 *) (dst32 +  0) = *(uint4 *) (&lo_r[0]);
        *(uint4 *) (dst32 +  8) = *(uint4 *) (&lo_r[4]);
        *(uint4 *) (dst32 + 16) = *(uint4 *) (&hi_r[0]);
        *(uint4 *) (dst32 + 24) = *(uint4 *) (&hi_r[4]);
    }
}

// Volta (sm_72) FP16 WMMA MoE kernel for Q4_K, Q5_K, Q6_K, IQ4_XS.
// BN_OUT = 128, J_TOK = 64, BK = 64. 256 threads (8 warps: 4x2 of 32x32 tiles).
// Zero stack spills, single-buffered smem with register prefetch, and warp-uniform M-tile skip.
template <ggml_type type_x, int J_TOK, typename dst_t>
__global__ void __launch_bounds__(256, 2)
mul_mat_id_volta_wmma_kernel(
        const char * __restrict__ src0,
        const __half * __restrict__ src1_h,
        const int32_t * __restrict__ ids_src1,
        const int32_t * __restrict__ ids_dst,
        const ggml_cuda_mm_id_tile_spec * __restrict__ tile_spec,
        dst_t * __restrict__ dst,
        int64_t N, int64_t K, int64_t s01, int64_t s02, int64_t s1_dst) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA && __CUDA_ARCH__ < GGML_CUDA_CC_TURING
    using namespace nvcuda;
    static_assert(J_TOK == 64, "J_TOK must be 64");
    constexpr int BN_OUT = 128;
    constexpr int N_WARP_TILES = 2; // 32 rows of N per warp
    constexpr int M_WARP_TILES = 2; // 32 rows of M per warp

    const int n0 = blockIdx.x * BN_OUT;
    if (n0 >= N) {
        return;
    }

    const ggml_cuda_mm_id_tile_spec ts = tile_spec[blockIdx.y];
    if (ts.expert < 0) {
        return;
    }

    const int col_low = ts.col_low;
    const int n_cols  = ts.col_high - col_low;
    if (n_cols <= 0) {
        return;
    }

    union SmemBuf {
        struct {
            __half A[BN_OUT][64 + 8];
            __half B[J_TOK][64 + 8];
        } in;
        float out[BN_OUT][J_TOK];
    };
    __shared__ SmemBuf smem;

    const int tid    = threadIdx.x;  // 0..255
    const int warpId = tid >> 5;     // 0..7
    const int lane   = tid & 31;
    const int warp_n = warpId & 3;   // 0..3 -> 32 rows of N each
    const int warp_m = warpId >> 2;  // 0..1 -> 32 rows of M each
    const int m_warp_base = warp_m * 32;

    const __half reg_lut = (type_x == GGML_TYPE_IQ4_XS) ? wmma_init_iq4nl_reg(lane) : __float2half(0.0f);

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[N_WARP_TILES][M_WARP_TILES];
    #pragma unroll
    for (int ni = 0; ni < N_WARP_TILES; ++ni) {
        #pragma unroll
        for (int mi = 0; mi < M_WARP_TILES; ++mi) {
            wmma::fill_fragment(acc[ni][mi], 0.0f);
        }
    }

    const char * exp_base = src0 + (int64_t) ts.expert * s02;

    constexpr int B_PASSES = 2;
    const int b_lane_k = (tid & 7) * 8;
    const int b_row_in_pass = tid >> 3; // 0..31
    int32_t b_src_row[B_PASSES];
    #pragma unroll
    for (int p = 0; p < B_PASSES; ++p) {
        const int m = p * 32 + b_row_in_pass;
        b_src_row[p] = (m < n_cols) ? ids_src1[col_low + m] : -1;
    }

    const int a_row    = tid >> 1; // 0..127
    const int a_col    = tid & 1;  // 0..1
    const int col0     = a_col * 16;
    const int gn       = n0 + a_row;
    const bool a_valid = gn < N;
    const char * row_ptr = a_valid ? (exp_base + (int64_t) gn * s01) : nullptr;

    auto run_mma_k64 = [&]() {
        if (m_warp_base >= n_cols) {
            return;
        }
        #pragma unroll
        for (int kk = 0; kk < 64; kk += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a_frag[N_WARP_TILES];
            #pragma unroll
            for (int ni = 0; ni < N_WARP_TILES; ++ni) {
                wmma::load_matrix_sync(a_frag[ni], &smem.in.A[warp_n * 32 + ni * 16][kk], 64 + 8);
            }
            #pragma unroll
            for (int mi = 0; mi < M_WARP_TILES; ++mi) {
                if (m_warp_base + mi * 16 >= n_cols) {
                    continue;
                }
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b_frag;
                wmma::load_matrix_sync(b_frag, &smem.in.B[m_warp_base + mi * 16][kk], 64 + 8);
                #pragma unroll
                for (int ni = 0; ni < N_WARP_TILES; ++ni) {
                    wmma::mma_sync(acc[ni][mi], a_frag[ni], b_frag, acc[ni][mi]);
                }
            }
        }
    };

    const int n_steps = (int) (K / QK_K) * 4;
    if constexpr (type_x == GGML_TYPE_Q4_K || type_x == GGML_TYPE_Q5_K) {
        uint4 cur_hdr = make_uint4(0, 0, 0, 0);
        uint4 cur_qs  = make_uint4(0, 0, 0, 0);
        uint4 cur_qh  = make_uint4(0, 0, 0, 0);
        uint4 cur_b[B_PASSES];

        if (a_valid) {
            cur_hdr = *(const uint4 *) row_ptr;
            if constexpr (type_x == GGML_TYPE_Q4_K) {
                const block_q4_K * blk = (const block_q4_K *) row_ptr;
                cur_qs = *(const uint4 *) (blk->qs + col0);
            } else {
                const block_q5_K * blk = (const block_q5_K *) row_ptr;
                cur_qs = *(const uint4 *) (blk->qs + col0);
                cur_qh = *(const uint4 *) (blk->qh + col0);
            }
        }
        #pragma unroll
        for (int p = 0; p < B_PASSES; ++p) {
            const int srow = b_src_row[p];
            cur_b[p] = (srow >= 0) ? *(const uint4 *) (src1_h + (int64_t) srow * K + b_lane_k) : make_uint4(0, 0, 0, 0);
        }

        if (a_valid) {
            if constexpr (type_x == GGML_TYPE_Q4_K) {
                wmma_unpack_q4k_half(0, cur_hdr, cur_qs,
                    &smem.in.A[a_row][col0], &smem.in.A[a_row][col0 + 32]);
            } else {
                wmma_unpack_q5k_half(0, cur_hdr, cur_qs, cur_qh,
                    &smem.in.A[a_row][col0], &smem.in.A[a_row][col0 + 32]);
            }
        } else {
            *(uint4 *) (&smem.in.A[a_row][col0 +  0]) = make_uint4(0, 0, 0, 0);
            *(uint4 *) (&smem.in.A[a_row][col0 +  8]) = make_uint4(0, 0, 0, 0);
            *(uint4 *) (&smem.in.A[a_row][col0 + 32]) = make_uint4(0, 0, 0, 0);
            *(uint4 *) (&smem.in.A[a_row][col0 + 40]) = make_uint4(0, 0, 0, 0);
        }
        #pragma unroll
        for (int p = 0; p < B_PASSES; ++p) {
            if (p * 32 < n_cols) {
                *(uint4 *) (&smem.in.B[p * 32 + b_row_in_pass][b_lane_k]) = cur_b[p];
            }
        }
        __syncthreads();

        #pragma unroll 1
        for (int s = 0; s < n_steps; ++s) {
            const int next_s = s + 1;
            const bool has_next = next_s < n_steps;
            uint4 nxt_hdr = cur_hdr;
            uint4 nxt_qs  = make_uint4(0, 0, 0, 0);
            uint4 nxt_qh  = cur_qh;
            uint4 nxt_b[B_PASSES];

            if (has_next) {
                const int nkb = next_s >> 2;
                const int nil = next_s & 3;
                const int k_off = next_s * 64;
                if (a_valid) {
                    if constexpr (type_x == GGML_TYPE_Q4_K) {
                        const block_q4_K * blk = (const block_q4_K *) row_ptr + nkb;
                        if (nil == 0) {
                            nxt_hdr = *(const uint4 *) blk;
                        }
                        nxt_qs = *(const uint4 *) (blk->qs + 32 * nil + col0);
                    } else {
                        const block_q5_K * blk = (const block_q5_K *) row_ptr + nkb;
                        if (nil == 0) {
                            nxt_hdr = *(const uint4 *) blk;
                            nxt_qh  = *(const uint4 *) (blk->qh + col0);
                        }
                        nxt_qs = *(const uint4 *) (blk->qs + 32 * nil + col0);
                    }
                }
                #pragma unroll
                for (int p = 0; p < B_PASSES; ++p) {
                    const int srow = b_src_row[p];
                    nxt_b[p] = (srow >= 0) ? *(const uint4 *) (src1_h + (int64_t) srow * K + k_off + b_lane_k) : make_uint4(0, 0, 0, 0);
                }
            }

            run_mma_k64();

            if (has_next) {
                __syncthreads();
                cur_hdr = nxt_hdr;
                cur_qh  = nxt_qh;
                const int nil = next_s & 3;
                if (a_valid) {
                    if constexpr (type_x == GGML_TYPE_Q4_K) {
                        wmma_unpack_q4k_half(nil, cur_hdr, nxt_qs,
                            &smem.in.A[a_row][col0], &smem.in.A[a_row][col0 + 32]);
                    } else {
                        wmma_unpack_q5k_half(nil, cur_hdr, nxt_qs, cur_qh,
                            &smem.in.A[a_row][col0], &smem.in.A[a_row][col0 + 32]);
                    }
                }
                #pragma unroll
                for (int p = 0; p < B_PASSES; ++p) {
                    if (p * 32 < n_cols) {
                        *(uint4 *) (&smem.in.B[p * 32 + b_row_in_pass][b_lane_k]) = nxt_b[p];
                    }
                }
                __syncthreads();
            }
        }
    } else if constexpr (type_x == GGML_TYPE_Q6_K) {
        float cur_d = 0.0f;
        uint16_t cur_sc = 0;
        uint4 cur_ql0 = make_uint4(0, 0, 0, 0);
        uint4 cur_ql1 = make_uint4(0, 0, 0, 0);
        uint4 cur_qh  = make_uint4(0, 0, 0, 0);
        uint4 cur_b[B_PASSES];

        if (a_valid) {
            const block_q6_K * blk = (const block_q6_K *) row_ptr;
            __half d_h;
            memcpy(&d_h, &blk->d, sizeof(__half));
            cur_d = __half2float(d_h);
            cur_sc = (uint16_t) ((uint8_t) blk->scales[a_col + 0]) |
                    ((uint16_t) ((uint8_t) blk->scales[a_col + 2]) << 8);
            cur_ql0 = wmma_load_u16b_align2(blk->ql + col0);
            cur_ql1 = wmma_load_u16b_align2(blk->ql + 32 + col0);
            cur_qh  = wmma_load_u16b_align2(blk->qh + col0);
        }
        #pragma unroll
        for (int p = 0; p < B_PASSES; ++p) {
            const int srow = b_src_row[p];
            cur_b[p] = (srow >= 0) ? *(const uint4 *) (src1_h + (int64_t) srow * K + b_lane_k) : make_uint4(0, 0, 0, 0);
        }
        if (a_valid) {
            wmma_unpack_q6k_half(0, cur_d, cur_sc, cur_ql0, cur_ql1, cur_qh,
                &smem.in.A[a_row][col0], &smem.in.A[a_row][col0 + 32]);
        } else {
            *(uint4 *) (&smem.in.A[a_row][col0 +  0]) = make_uint4(0, 0, 0, 0);
            *(uint4 *) (&smem.in.A[a_row][col0 +  8]) = make_uint4(0, 0, 0, 0);
            *(uint4 *) (&smem.in.A[a_row][col0 + 32]) = make_uint4(0, 0, 0, 0);
            *(uint4 *) (&smem.in.A[a_row][col0 + 40]) = make_uint4(0, 0, 0, 0);
        }
        #pragma unroll
        for (int p = 0; p < B_PASSES; ++p) {
            if (p * 32 < n_cols) {
                *(uint4 *) (&smem.in.B[p * 32 + b_row_in_pass][b_lane_k]) = cur_b[p];
            }
        }
        __syncthreads();

        #pragma unroll 1
        for (int s = 0; s < n_steps; ++s) {
            const int next_s = s + 1;
            const bool has_next = next_s < n_steps;
            float nxt_d = cur_d;
            uint16_t nxt_sc = 0;
            uint4 nxt_ql0 = make_uint4(0, 0, 0, 0);
            uint4 nxt_ql1 = make_uint4(0, 0, 0, 0);
            uint4 nxt_qh  = make_uint4(0, 0, 0, 0);
            uint4 nxt_b[B_PASSES];

            if (has_next) {
                const int nkb = next_s >> 2;
                const int nil = next_s & 3;
                const int ip = nil >> 1;
                const int is_hi = nil & 1;
                const int k_off = next_s * 64;
                if (a_valid) {
                    const block_q6_K * blk = (const block_q6_K *) row_ptr + nkb;
                    if (nil == 0) {
                        __half d_h;
                        memcpy(&d_h, &blk->d, sizeof(__half));
                        nxt_d = __half2float(d_h);
                    }
                    const int sb = 8 * ip + a_col + 4 * is_hi;
                    nxt_sc = (uint16_t) ((uint8_t) blk->scales[sb + 0]) |
                            ((uint16_t) ((uint8_t) blk->scales[sb + 2]) << 8);
                    nxt_ql0 = wmma_load_u16b_align2(blk->ql + 64 * ip + col0);
                    nxt_ql1 = wmma_load_u16b_align2(blk->ql + 64 * ip + 32 + col0);
                    nxt_qh  = wmma_load_u16b_align2(blk->qh + 32 * ip + col0);
                }
                #pragma unroll
                for (int p = 0; p < B_PASSES; ++p) {
                    const int srow = b_src_row[p];
                    nxt_b[p] = (srow >= 0) ? *(const uint4 *) (src1_h + (int64_t) srow * K + k_off + b_lane_k) : make_uint4(0, 0, 0, 0);
                }
            }

            run_mma_k64();

            if (has_next) {
                __syncthreads();
                cur_d = nxt_d;
                if (a_valid) {
                    wmma_unpack_q6k_half(next_s & 3, cur_d, nxt_sc, nxt_ql0, nxt_ql1, nxt_qh,
                        &smem.in.A[a_row][col0], &smem.in.A[a_row][col0 + 32]);
                }
                #pragma unroll
                for (int p = 0; p < B_PASSES; ++p) {
                    if (p * 32 < n_cols) {
                        *(uint4 *) (&smem.in.B[p * 32 + b_row_in_pass][b_lane_k]) = nxt_b[p];
                    }
                }
                __syncthreads();
            }
        }
    } else if constexpr (type_x == GGML_TYPE_IQ4_XS) {
        uint2 cur_hdr = make_uint2(0, 0);
        uint2 cur_q0  = make_uint2(0, 0);
        uint2 cur_q1  = make_uint2(0, 0);
        uint4 cur_b[B_PASSES];

        if (a_valid) {
            const block_iq4_xs * blk = (const block_iq4_xs *) row_ptr;
            cur_hdr = *(const uint2 *) blk;
            const uint2 * qp = (const uint2 *) (blk->qs + 16 * a_col);
            cur_q0 = qp[0];
            cur_q1 = qp[1];
        }
        #pragma unroll
        for (int p = 0; p < B_PASSES; ++p) {
            const int srow = b_src_row[p];
            cur_b[p] = (srow >= 0) ? *(const uint4 *) (src1_h + (int64_t) srow * K + b_lane_k) : make_uint4(0, 0, 0, 0);
        }
        wmma_unpack_iq4xs_half(reg_lut, a_col, cur_hdr, cur_q0, cur_q1, &smem.in.A[a_row][a_col * 32], a_valid);
        if (!a_valid) {
            *(uint4 *) (&smem.in.A[a_row][a_col * 32 +  0]) = make_uint4(0, 0, 0, 0);
            *(uint4 *) (&smem.in.A[a_row][a_col * 32 +  8]) = make_uint4(0, 0, 0, 0);
            *(uint4 *) (&smem.in.A[a_row][a_col * 32 + 16]) = make_uint4(0, 0, 0, 0);
            *(uint4 *) (&smem.in.A[a_row][a_col * 32 + 24]) = make_uint4(0, 0, 0, 0);
        }
        #pragma unroll
        for (int p = 0; p < B_PASSES; ++p) {
            if (p * 32 < n_cols) {
                *(uint4 *) (&smem.in.B[p * 32 + b_row_in_pass][b_lane_k]) = cur_b[p];
            }
        }
        __syncthreads();

        #pragma unroll 1
        for (int s = 0; s < n_steps; ++s) {
            const int next_s = s + 1;
            const bool has_next = next_s < n_steps;
            uint2 nxt_hdr = cur_hdr;
            uint2 nxt_q0  = make_uint2(0, 0);
            uint2 nxt_q1  = make_uint2(0, 0);
            uint4 nxt_b[B_PASSES];

            if (has_next) {
                const int nkb = next_s >> 2;
                const int nil = next_s & 3;
                const int ib = nil * 2 + a_col;
                const int k_off = next_s * 64;
                if (a_valid) {
                    const block_iq4_xs * blk = (const block_iq4_xs *) row_ptr + nkb;
                    if (nil == 0) {
                        nxt_hdr = *(const uint2 *) blk;
                    }
                    const uint2 * qp = (const uint2 *) (blk->qs + 16 * ib);
                    nxt_q0 = qp[0];
                    nxt_q1 = qp[1];
                }
                #pragma unroll
                for (int p = 0; p < B_PASSES; ++p) {
                    const int srow = b_src_row[p];
                    nxt_b[p] = (srow >= 0) ? *(const uint4 *) (src1_h + (int64_t) srow * K + k_off + b_lane_k) : make_uint4(0, 0, 0, 0);
                }
            }

            run_mma_k64();

            if (has_next) {
                __syncthreads();
                cur_hdr = nxt_hdr;
                wmma_unpack_iq4xs_half(reg_lut, (next_s & 3) * 2 + a_col, cur_hdr, nxt_q0, nxt_q1,
                    &smem.in.A[a_row][a_col * 32], a_valid);
                #pragma unroll
                for (int p = 0; p < B_PASSES; ++p) {
                    if (p * 32 < n_cols) {
                        *(uint4 *) (&smem.in.B[p * 32 + b_row_in_pass][b_lane_k]) = nxt_b[p];
                    }
                }
                __syncthreads();
            }
        }
    }

    __syncthreads();
    if (m_warp_base < n_cols) {
        #pragma unroll
        for (int ni = 0; ni < N_WARP_TILES; ++ni) {
            #pragma unroll
            for (int mi = 0; mi < M_WARP_TILES; ++mi) {
                if (m_warp_base + mi * 16 < n_cols) {
                    wmma::store_matrix_sync(&smem.out[warp_n * 32 + ni * 16][m_warp_base + mi * 16], acc[ni][mi], J_TOK, wmma::mem_row_major);
                }
            }
        }
    }
    __syncthreads();

    const int n_tid = tid & 127;
    const int m_tid = tid >> 7;
    const int gn_out = n0 + n_tid;
    if (gn_out < N) {
        for (int m = m_tid; m < n_cols; m += 2) {
            dst[(int64_t) ids_dst[col_low + m] * s1_dst + gn_out] = ggml_cuda_cast<dst_t>(smem.out[n_tid][m]);
        }
    }
    GGML_UNUSED(reg_lut);
#else
    GGML_UNUSED_VARS(src0, src1_h, ids_src1, ids_dst, tile_spec, dst, N, K, s01, s02, s1_dst);
    NO_DEVICE_CODE;
#endif
}

// Fused Volta FP16 WMMA gate + up + SwiGLU kernel (BN = 64 gate + 64 up = 128 weight rows, J_TOK = 64).
// Eliminates separate silu kernel, 64 MB FP32 intermediate write/read, and redundant B/ids/src1_h work.
template <ggml_type type_x, int J_TOK>
__global__ void __launch_bounds__(256, 2)
mul_mat_id_volta_wmma_glu_kernel(
        const char * __restrict__ w_gate,
        const char * __restrict__ w_up,
        const __half * __restrict__ src1_h,
        const int32_t * __restrict__ ids_src1,
        const int32_t * __restrict__ ids_dst,
        const ggml_cuda_mm_id_tile_spec * __restrict__ tile_spec,
        float * __restrict__ dst,
        int64_t N, int64_t K, int64_t s01, int64_t s02, int64_t s1_dst) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA && __CUDA_ARCH__ < GGML_CUDA_CC_TURING
    using namespace nvcuda;
    static_assert(J_TOK == 64, "J_TOK must be 64");
    constexpr int BN = 64;
    constexpr int N_WARP_TILES = 2;
    constexpr int M_WARP_TILES = 2;

    const int n0 = blockIdx.x * BN;
    if (n0 >= N) {
        return;
    }

    const ggml_cuda_mm_id_tile_spec ts = tile_spec[blockIdx.y];
    if (ts.expert < 0) {
        return;
    }

    const int col_low = ts.col_low;
    const int n_cols  = ts.col_high - col_low;
    if (n_cols <= 0) {
        return;
    }

    union SmemBuf {
        struct {
            __half A[2 * BN][64 + 8];
            __half B[J_TOK][64 + 8];
        } in;
        struct {
            float g[BN][J_TOK];
            float u[BN][J_TOK];
        } out;
    };
    __shared__ SmemBuf smem;

    const int tid    = threadIdx.x;
    const int warpId = tid >> 5;
    const int lane   = tid & 31;
    const int warp_n = warpId & 3;
    const int warp_m = warpId >> 2;
    const int m_warp_base = warp_m * 32;

    const __half reg_lut = (type_x == GGML_TYPE_IQ4_XS) ? wmma_init_iq4nl_reg(lane) : __float2half(0.0f);

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[N_WARP_TILES][M_WARP_TILES];
    #pragma unroll
    for (int ni = 0; ni < N_WARP_TILES; ++ni) {
        #pragma unroll
        for (int mi = 0; mi < M_WARP_TILES; ++mi) {
            wmma::fill_fragment(acc[ni][mi], 0.0f);
        }
    }

    constexpr int B_PASSES = 2;
    const int b_lane_k = (tid & 7) * 8;
    const int b_row_in_pass = tid >> 3;
    int32_t b_src_row[B_PASSES];
    #pragma unroll
    for (int p = 0; p < B_PASSES; ++p) {
        const int m = p * 32 + b_row_in_pass;
        b_src_row[p] = (m < n_cols) ? ids_src1[col_low + m] : -1;
    }

    const int a_row = tid >> 1;
    const int a_col = tid & 1;
    const int col0  = a_col * 16;
    const bool is_up = (a_row >= BN);
    const int gn = n0 + (is_up ? (a_row - BN) : a_row);
    const bool a_valid = gn < N;
    const char * row_ptr = a_valid ? ((is_up ? w_up : w_gate) + (int64_t) ts.expert * s02 + (int64_t) gn * s01) : nullptr;

    auto run_mma_k64 = [&]() {
        if (m_warp_base >= n_cols) {
            return;
        }
        #pragma unroll
        for (int kk = 0; kk < 64; kk += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a_frag[N_WARP_TILES];
            #pragma unroll
            for (int ni = 0; ni < N_WARP_TILES; ++ni) {
                wmma::load_matrix_sync(a_frag[ni], &smem.in.A[warp_n * 32 + ni * 16][kk], 64 + 8);
            }
            #pragma unroll
            for (int mi = 0; mi < M_WARP_TILES; ++mi) {
                if (m_warp_base + mi * 16 >= n_cols) {
                    continue;
                }
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b_frag;
                wmma::load_matrix_sync(b_frag, &smem.in.B[m_warp_base + mi * 16][kk], 64 + 8);
                #pragma unroll
                for (int ni = 0; ni < N_WARP_TILES; ++ni) {
                    wmma::mma_sync(acc[ni][mi], a_frag[ni], b_frag, acc[ni][mi]);
                }
            }
        }
    };

    const int n_steps = (int) (K / QK_K) * 4;
    if constexpr (type_x == GGML_TYPE_Q4_K || type_x == GGML_TYPE_Q5_K) {
        uint4 cur_hdr = make_uint4(0, 0, 0, 0);
        uint4 cur_qs  = make_uint4(0, 0, 0, 0);
        uint4 cur_qh  = make_uint4(0, 0, 0, 0);
        uint4 cur_b[B_PASSES];

        if (a_valid) {
            cur_hdr = *(const uint4 *) row_ptr;
            if constexpr (type_x == GGML_TYPE_Q4_K) {
                const block_q4_K * blk = (const block_q4_K *) row_ptr;
                cur_qs = *(const uint4 *) (blk->qs + col0);
            } else {
                const block_q5_K * blk = (const block_q5_K *) row_ptr;
                cur_qs = *(const uint4 *) (blk->qs + col0);
                cur_qh = *(const uint4 *) (blk->qh + col0);
            }
        }
        #pragma unroll
        for (int p = 0; p < B_PASSES; ++p) {
            const int srow = b_src_row[p];
            cur_b[p] = (srow >= 0) ? *(const uint4 *) (src1_h + (int64_t) srow * K + b_lane_k) : make_uint4(0, 0, 0, 0);
        }

        if (a_valid) {
            if constexpr (type_x == GGML_TYPE_Q4_K) {
                wmma_unpack_q4k_half(0, cur_hdr, cur_qs,
                    &smem.in.A[a_row][col0], &smem.in.A[a_row][col0 + 32]);
            } else {
                wmma_unpack_q5k_half(0, cur_hdr, cur_qs, cur_qh,
                    &smem.in.A[a_row][col0], &smem.in.A[a_row][col0 + 32]);
            }
        } else {
            *(uint4 *) (&smem.in.A[a_row][col0 +  0]) = make_uint4(0, 0, 0, 0);
            *(uint4 *) (&smem.in.A[a_row][col0 +  8]) = make_uint4(0, 0, 0, 0);
            *(uint4 *) (&smem.in.A[a_row][col0 + 32]) = make_uint4(0, 0, 0, 0);
            *(uint4 *) (&smem.in.A[a_row][col0 + 40]) = make_uint4(0, 0, 0, 0);
        }
        #pragma unroll
        for (int p = 0; p < B_PASSES; ++p) {
            if (p * 32 < n_cols) {
                *(uint4 *) (&smem.in.B[p * 32 + b_row_in_pass][b_lane_k]) = cur_b[p];
            }
        }
        __syncthreads();

        #pragma unroll 1
        for (int s = 0; s < n_steps; ++s) {
            const int next_s = s + 1;
            const bool has_next = next_s < n_steps;
            uint4 nxt_hdr = cur_hdr;
            uint4 nxt_qs  = make_uint4(0, 0, 0, 0);
            uint4 nxt_qh  = cur_qh;
            uint4 nxt_b[B_PASSES];

            if (has_next) {
                const int nkb = next_s >> 2;
                const int nil = next_s & 3;
                const int k_off = next_s * 64;
                if (a_valid) {
                    if constexpr (type_x == GGML_TYPE_Q4_K) {
                        const block_q4_K * blk = (const block_q4_K *) row_ptr + nkb;
                        if (nil == 0) {
                            nxt_hdr = *(const uint4 *) blk;
                        }
                        nxt_qs = *(const uint4 *) (blk->qs + 32 * nil + col0);
                    } else {
                        const block_q5_K * blk = (const block_q5_K *) row_ptr + nkb;
                        if (nil == 0) {
                            nxt_hdr = *(const uint4 *) blk;
                            nxt_qh  = *(const uint4 *) (blk->qh + col0);
                        }
                        nxt_qs = *(const uint4 *) (blk->qs + 32 * nil + col0);
                    }
                }
                #pragma unroll
                for (int p = 0; p < B_PASSES; ++p) {
                    const int srow = b_src_row[p];
                    nxt_b[p] = (srow >= 0) ? *(const uint4 *) (src1_h + (int64_t) srow * K + k_off + b_lane_k) : make_uint4(0, 0, 0, 0);
                }
            }

            run_mma_k64();

            if (has_next) {
                __syncthreads();
                cur_hdr = nxt_hdr;
                cur_qh  = nxt_qh;
                const int nil = next_s & 3;
                if (a_valid) {
                    if constexpr (type_x == GGML_TYPE_Q4_K) {
                        wmma_unpack_q4k_half(nil, cur_hdr, nxt_qs,
                            &smem.in.A[a_row][col0], &smem.in.A[a_row][col0 + 32]);
                    } else {
                        wmma_unpack_q5k_half(nil, cur_hdr, nxt_qs, cur_qh,
                            &smem.in.A[a_row][col0], &smem.in.A[a_row][col0 + 32]);
                    }
                }
                #pragma unroll
                for (int p = 0; p < B_PASSES; ++p) {
                    if (p * 32 < n_cols) {
                        *(uint4 *) (&smem.in.B[p * 32 + b_row_in_pass][b_lane_k]) = nxt_b[p];
                    }
                }
                __syncthreads();
            }
        }
    } else if constexpr (type_x == GGML_TYPE_IQ4_XS) {
        uint2 cur_hdr = make_uint2(0, 0);
        uint2 cur_q0  = make_uint2(0, 0);
        uint2 cur_q1  = make_uint2(0, 0);
        uint4 cur_b[B_PASSES];

        if (a_valid) {
            const block_iq4_xs * blk = (const block_iq4_xs *) row_ptr;
            cur_hdr = *(const uint2 *) blk;
            const uint2 * qp = (const uint2 *) (blk->qs + 16 * a_col);
            cur_q0 = qp[0];
            cur_q1 = qp[1];
        }
        #pragma unroll
        for (int p = 0; p < B_PASSES; ++p) {
            const int srow = b_src_row[p];
            cur_b[p] = (srow >= 0) ? *(const uint4 *) (src1_h + (int64_t) srow * K + b_lane_k) : make_uint4(0, 0, 0, 0);
        }
        wmma_unpack_iq4xs_half(reg_lut, a_col, cur_hdr, cur_q0, cur_q1, &smem.in.A[a_row][a_col * 32], a_valid);
        if (!a_valid) {
            *(uint4 *) (&smem.in.A[a_row][a_col * 32 +  0]) = make_uint4(0, 0, 0, 0);
            *(uint4 *) (&smem.in.A[a_row][a_col * 32 +  8]) = make_uint4(0, 0, 0, 0);
            *(uint4 *) (&smem.in.A[a_row][a_col * 32 + 16]) = make_uint4(0, 0, 0, 0);
            *(uint4 *) (&smem.in.A[a_row][a_col * 32 + 24]) = make_uint4(0, 0, 0, 0);
        }
        #pragma unroll
        for (int p = 0; p < B_PASSES; ++p) {
            if (p * 32 < n_cols) {
                *(uint4 *) (&smem.in.B[p * 32 + b_row_in_pass][b_lane_k]) = cur_b[p];
            }
        }
        __syncthreads();

        #pragma unroll 1
        for (int s = 0; s < n_steps; ++s) {
            const int next_s = s + 1;
            const bool has_next = next_s < n_steps;
            uint2 nxt_hdr = cur_hdr;
            uint2 nxt_q0  = make_uint2(0, 0);
            uint2 nxt_q1  = make_uint2(0, 0);
            uint4 nxt_b[B_PASSES];

            if (has_next) {
                const int nkb = next_s >> 2;
                const int nil = next_s & 3;
                const int ib = nil * 2 + a_col;
                const int k_off = next_s * 64;
                if (a_valid) {
                    const block_iq4_xs * blk = (const block_iq4_xs *) row_ptr + nkb;
                    if (nil == 0) {
                        nxt_hdr = *(const uint2 *) blk;
                    }
                    const uint2 * qp = (const uint2 *) (blk->qs + 16 * ib);
                    nxt_q0 = qp[0];
                    nxt_q1 = qp[1];
                }
                #pragma unroll
                for (int p = 0; p < B_PASSES; ++p) {
                    const int srow = b_src_row[p];
                    nxt_b[p] = (srow >= 0) ? *(const uint4 *) (src1_h + (int64_t) srow * K + k_off + b_lane_k) : make_uint4(0, 0, 0, 0);
                }
            }

            run_mma_k64();

            if (has_next) {
                __syncthreads();
                cur_hdr = nxt_hdr;
                wmma_unpack_iq4xs_half(reg_lut, (next_s & 3) * 2 + a_col, cur_hdr, nxt_q0, nxt_q1,
                    &smem.in.A[a_row][a_col * 32], a_valid);
                #pragma unroll
                for (int p = 0; p < B_PASSES; ++p) {
                    if (p * 32 < n_cols) {
                        *(uint4 *) (&smem.in.B[p * 32 + b_row_in_pass][b_lane_k]) = nxt_b[p];
                    }
                }
                __syncthreads();
            }
        }
    }

    __syncthreads();
    if (m_warp_base < n_cols) {
        #pragma unroll
        for (int ni = 0; ni < N_WARP_TILES; ++ni) {
            const int rb = warp_n * 32 + ni * 16;
            #pragma unroll
            for (int mi = 0; mi < M_WARP_TILES; ++mi) {
                if (m_warp_base + mi * 16 < n_cols) {
                    if (rb < BN) {
                        wmma::store_matrix_sync(&smem.out.g[rb][m_warp_base + mi * 16], acc[ni][mi], J_TOK, wmma::mem_row_major);
                    } else {
                        wmma::store_matrix_sync(&smem.out.u[rb - BN][m_warp_base + mi * 16], acc[ni][mi], J_TOK, wmma::mem_row_major);
                    }
                }
            }
        }
    }
    __syncthreads();

    const int n_tid = tid & 63;
    const int m_tid = tid >> 6;
    const int gn_out = n0 + n_tid;
    if (gn_out < N) {
        for (int m = m_tid; m < n_cols; m += 4) {
            const float g = smem.out.g[n_tid][m];
            const float u = smem.out.u[n_tid][m];
            dst[(int64_t) ids_dst[col_low + m] * s1_dst + gn_out] = (g / (1.0f + expf(-g))) * u;
        }
    }
    GGML_UNUSED(reg_lut);
#else
    GGML_UNUSED_VARS(w_gate, w_up, src1_h, ids_src1, ids_dst, tile_spec, dst, N, K, s01, s02, s1_dst);
    NO_DEVICE_CODE;
#endif
}

static bool ggml_cuda_volta_wmma_moe_enabled() {
    static const bool enabled = [] {
        const char * f = getenv("GGML_CUDA_MMQ_FORCE");
        if (f != nullptr && atoi(f) != 0) {
            return false;
        }
        const char * e = getenv("GGML_CUDA_VOLTA_WMMA_MOE");
        return e == nullptr || atoi(e) != 0;
    }();
    return enabled;
}

static bool ggml_cuda_volta_wmma_exp_align_enabled() {
    static const bool enabled = [] {
        const char * e = getenv("GGML_CUDA_VOLTA_WMMA_EXP_ALIGN");
        return e == nullptr || atoi(e) != 0;
    }();
    return enabled;
}

static bool ggml_cuda_volta_wmma_glu_enabled() {
    static const bool enabled = [] {
        const char * e = getenv("GGML_CUDA_VOLTA_WMMA_GLU");
        return e == nullptr || atoi(e) != 0;
    }();
    return enabled;
}

template <typename dst_t>
static void wmma_build_routing(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids,
        ggml_tensor * dst, int J_tok, int ntj,
        int32_t * ids_src1, int32_t * ids_dst, ggml_cuda_mm_id_tile_spec * tile_spec,
        cudaStream_t stream) {
    const int64_t ne0  = dst->ne[0];
    const int64_t ne02 = src0->ne[2];
    const int64_t ne11 = src1->ne[1];
    const int64_t ne12 = src1->ne[2];
    const int64_t n_expert_used = ids->ne[0];
    const int si1  = (int) (ids->nb[1] / sizeof(int32_t));
    const int sis1 = (int) (src1->nb[2] / src1->nb[1]);
    const int64_t s1_dst = dst->nb[1] / ggml_type_size(dst->type);
    const int64_t s2_dst = dst->nb[2] / ggml_type_size(dst->type);

    if (ggml_cuda_volta_wmma_exp_align_enabled()) {
        ggml_cuda_pool_alloc<int32_t> counts(ctx.pool(), ne02);
        ggml_cuda_pool_alloc<int32_t> write_pos(ctx.pool(), ne02);
        CUDA_CHECK(cudaMemsetAsync(counts.get(), 0, (size_t) ne02 * sizeof(int32_t), stream));
        const int total = (int) (ne12 * n_expert_used);
        const int nblk = (total + 255) / 256;
        wmma_ids_count_kernel<<<nblk, 256, 0, stream>>>(
            (const int32_t *) ids->data, counts.get(), (int) ne12, (int) n_expert_used, si1, (int) ne02);
        wmma_ids_scan_tiles_kernel<<<1, 256, 0, stream>>>(
            counts.get(), write_pos.get(), tile_spec, (int) ne02, J_tok, ntj);
        wmma_ids_scatter_kernel<dst_t><<<nblk, 256, 0, stream>>>(
            (const int32_t *) ids->data, write_pos.get(), ids_src1, ids_dst,
            (dst_t *) dst->data, (int) ne12, (int) n_expert_used, (int) ne11,
            si1, sis1, (int) ne02, (int) ne0, s1_dst, s2_dst);
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    ggml_cuda_launch_mm_ids_helper(
        (const int32_t *) ids->data, ids_src1, ids_dst, tile_spec,
        (int) ne02, (int) ne12, (int) n_expert_used, (int) ne11, J_tok,
        si1, sis1, /*write_inverse =*/ false, dst->data, (int) ne0, s1_dst, s2_dst, dst->type, stream);
    CUDA_CHECK(cudaGetLastError());
}

template <ggml_type type_x, int J_TOK>
static void launch_volta_wmma_moe_dst(
        const ggml_tensor * src0, const __half * src1_h,
        const int32_t * ids_src1, const int32_t * ids_dst,
        const ggml_cuda_mm_id_tile_spec * tile_spec,
        ggml_tensor * dst, int ntj, cudaStream_t stream) {
    const int64_t N = dst->ne[0];
    const int64_t K = src0->ne[0];
    const int64_t s01 = src0->nb[1];
    const int64_t s02 = src0->nb[2];
    const int64_t s1_dst = dst->nb[1] / ggml_type_size(dst->type);

    const dim3 grid((unsigned int) ((N + 127) / 128), (unsigned int) ntj, 1);
    const dim3 block(256, 1, 1);

    if (dst->type == GGML_TYPE_BF16) {
        mul_mat_id_volta_wmma_kernel<type_x, J_TOK, nv_bfloat16><<<grid, block, 0, stream>>>(
            (const char *) src0->data, src1_h, ids_src1, ids_dst, tile_spec,
            (nv_bfloat16 *) dst->data, N, K, s01, s02, s1_dst);
    } else {
        mul_mat_id_volta_wmma_kernel<type_x, J_TOK, float><<<grid, block, 0, stream>>>(
            (const char *) src0->data, src1_h, ids_src1, ids_dst, tile_spec,
            (float *) dst->data, N, K, s01, s02, s1_dst);
    }
}

bool ggml_cuda_should_use_volta_wmma_moe(
        const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, const ggml_tensor * dst, int cc) {
#if defined(GGML_CUDA_FORCE_MMQ) || defined(GGML_CUDA_FORCE_CUBLAS) || defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    GGML_UNUSED_VARS(src0, src1, ids, dst, cc);
    return false;
#else
    if (!volta_mma_available(cc) || !ggml_cuda_volta_wmma_moe_enabled() || ids == nullptr) {
        return false;
    }
    if (src1->type != GGML_TYPE_F32 || (dst->type != GGML_TYPE_F32 && dst->type != GGML_TYPE_BF16)) {
        return false;
    }
    if (ggml_get_src_scale(dst, 0) != nullptr) {
        return false;
    }
    static const bool q6k_enabled = [] {
        const char * e = getenv("GGML_CUDA_VOLTA_WMMA_Q6K");
        return e == nullptr || atoi(e) != 0;
    }();
    static const bool iq4xs_enabled = [] {
        const char * e = getenv("GGML_CUDA_VOLTA_WMMA_IQ4XS");
        return e == nullptr || atoi(e) != 0;
    }();
    switch (src0->type) {
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
            if (src0->ne[0] % QK_K != 0) {
                return false;
            }
            break;
        case GGML_TYPE_Q6_K:
            if (!q6k_enabled || src0->ne[0] % QK_K != 0 || ((uintptr_t) src0->data & 3u) != 0u) {
                return false;
            }
            break;
        case GGML_TYPE_IQ4_XS:
            if (!iq4xs_enabled || src0->ne[0] % QK_K != 0 || ((uintptr_t) src0->data & 7u) != 0u) {
                return false;
            }
            break;
        default:
            return false;
    }
    const int64_t n_tokens = src1->ne[2];
    const int64_t n_experts = src0->ne[2];
    const int64_t n_expert_used = ids->ne[0];
    if (n_tokens < 256 || src1->ne[3] != 1 || n_experts <= 0 || n_tokens * src1->ne[1] > 65535) {
        return false;
    }
    static const int64_t env_min_avg = [] {
        const char * e = getenv("GGML_CUDA_VOLTA_WMMA_MIN_AVG");
        return e != nullptr ? (int64_t) atoi(e) : -1;
    }();
    const int64_t min_avg = env_min_avg >= 0 ? env_min_avg
        : ((src0->type == GGML_TYPE_Q4_K || src0->type == GGML_TYPE_IQ4_XS) ? 24 : 32);
    const int64_t avg_cols = (n_tokens * n_expert_used) / n_experts;
    if (avg_cols < min_avg) {
        return false;
    }
    const size_t ts_src0 = ggml_type_size(src0->type);
    const size_t ts_src1 = ggml_type_size(src1->type);
    const size_t ts_dst  = ggml_type_size(dst->type);
    if (src0->nb[0] != ts_src0 || src1->nb[0] != ts_src1 || dst->nb[0] != ts_dst || ids->nb[0] != sizeof(int32_t)) {
        return false;
    }
    if (src1->nb[2] != src1->ne[1] * src1->nb[1] || dst->nb[2] != dst->ne[1] * dst->nb[1]) {
        return false;
    }
    if ((src1->nb[1] & 15) != 0 || ((uintptr_t) src1->data & 15) != 0) {
        return false;
    }
    return true;
#endif
}

bool ggml_cuda_should_fuse_volta_wmma_moe_glu(
        const ggml_tensor * up, const ggml_tensor * gate, const ggml_tensor * glu, int cc) {
#if defined(GGML_CUDA_FORCE_MMQ) || defined(GGML_CUDA_FORCE_CUBLAS) || defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    GGML_UNUSED_VARS(up, gate, glu, cc);
    return false;
#else
    if (!ggml_cuda_volta_wmma_glu_enabled() || !up || !gate || !glu) {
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
    if (ggml_get_src_scale(up, 0) != nullptr || ggml_get_src_scale(gate, 0) != nullptr) {
        return false;
    }
    if (w_up->type == GGML_TYPE_IQ4_XS && (((uintptr_t) w_gate->data & 7u) != 0u || ((uintptr_t) w_up->data & 7u) != 0u)) {
        return false;
    }
    return ggml_cuda_should_use_volta_wmma_moe(w_up, src1, ids, glu, cc);
#endif
}

void ggml_cuda_mul_mat_id_volta_wmma(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    const ggml_tensor * ids  = dst->src[2];

    cudaStream_t stream = ctx.stream();

    const int64_t ne02 = src0->ne[2];
    const int64_t ne10 = src1->ne[0];
    const int64_t ne11 = src1->ne[1];
    const int64_t ne12 = src1->ne[2];
    const int64_t n_expert_used = ids->ne[0];
    const int64_t ne_get_rows = ne12 * n_expert_used;

    constexpr int J_tok = 64;

    ggml_cuda_pool_alloc<int32_t> ids_src1(ctx.pool(), ne_get_rows);
    ggml_cuda_pool_alloc<int32_t> ids_dst(ctx.pool(), ne_get_rows + J_tok - 1);
    const int ntj = (int) ((ne_get_rows + J_tok - 1) / J_tok + ne02);
    ggml_cuda_pool_alloc<ggml_cuda_mm_id_tile_spec> tile_spec(ctx.pool(), ntj);

    if (dst->type == GGML_TYPE_BF16) {
        wmma_build_routing<nv_bfloat16>(ctx, src0, src1, ids, dst, J_tok, ntj,
            ids_src1.get(), ids_dst.get(), tile_spec.get(), stream);
    } else {
        wmma_build_routing<float>(ctx, src0, src1, ids, dst, J_tok, ntj,
            ids_src1.get(), ids_dst.get(), tile_spec.get(), stream);
    }

    const int64_t n_src1_rows = ne12 * ne11;
    ggml_cuda_pool_alloc<__half> src1_h(ctx.pool(), n_src1_rows * ne10);
    {
        const int64_t s11 = src1->nb[1] / sizeof(float);
        const dim3 cvt_block(64, 1, 1);
        const dim3 cvt_grid((unsigned int) ((ne10 / 4 + 63) / 64), (unsigned int) n_src1_rows, 1);
        wmma_f32_to_f16_rows<<<cvt_grid, cvt_block, 0, stream>>>(
            (const float *) src1->data, src1_h.get(), ne10, s11, n_src1_rows);
        CUDA_CHECK(cudaGetLastError());
    }

    switch (src0->type) {
        case GGML_TYPE_Q4_K:
            launch_volta_wmma_moe_dst<GGML_TYPE_Q4_K, 64>(src0, src1_h.get(), ids_src1.get(), ids_dst.get(), tile_spec.get(), dst, ntj, stream);
            break;
        case GGML_TYPE_Q5_K:
            launch_volta_wmma_moe_dst<GGML_TYPE_Q5_K, 64>(src0, src1_h.get(), ids_src1.get(), ids_dst.get(), tile_spec.get(), dst, ntj, stream);
            break;
        case GGML_TYPE_Q6_K:
            launch_volta_wmma_moe_dst<GGML_TYPE_Q6_K, 64>(src0, src1_h.get(), ids_src1.get(), ids_dst.get(), tile_spec.get(), dst, ntj, stream);
            break;
        case GGML_TYPE_IQ4_XS:
            launch_volta_wmma_moe_dst<GGML_TYPE_IQ4_XS, 64>(src0, src1_h.get(), ids_src1.get(), ids_dst.get(), tile_spec.get(), dst, ntj, stream);
            break;
        default:
            GGML_ABORT("unsupported type for Volta WMMA MoE");
    }
    CUDA_CHECK(cudaGetLastError());
}

void ggml_cuda_mul_mat_id_volta_wmma_glu(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * w_gate, const ggml_tensor * w_up,
        const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * glu) {
    cudaStream_t stream = ctx.stream();

    const int64_t N    = glu->ne[0];
    const int64_t K    = w_up->ne[0];
    const int64_t s01  = w_up->nb[1];
    const int64_t s02  = w_up->nb[2];
    const int64_t ne02 = w_up->ne[2];
    const int64_t ne11 = src1->ne[1];
    const int64_t ne12 = src1->ne[2];
    const int64_t n_expert_used = ids->ne[0];
    const int64_t ne_get_rows = ne12 * n_expert_used;
    const int64_t s1_dst = glu->nb[1] / sizeof(float);

    constexpr int J_tok = 64;

    ggml_cuda_pool_alloc<int32_t> ids_src1(ctx.pool(), ne_get_rows);
    ggml_cuda_pool_alloc<int32_t> ids_dst(ctx.pool(), ne_get_rows + J_tok - 1);
    const int ntj = (int) ((ne_get_rows + J_tok - 1) / J_tok + ne02);
    ggml_cuda_pool_alloc<ggml_cuda_mm_id_tile_spec> tile_spec(ctx.pool(), ntj);

    wmma_build_routing<float>(ctx, w_up, src1, ids, glu, J_tok, ntj,
        ids_src1.get(), ids_dst.get(), tile_spec.get(), stream);

    const int64_t n_src1_rows = ne12 * ne11;
    ggml_cuda_pool_alloc<__half> src1_h(ctx.pool(), n_src1_rows * K);
    {
        const int64_t s11 = src1->nb[1] / sizeof(float);
        const dim3 cvt_block(64, 1, 1);
        const dim3 cvt_grid((unsigned int) ((K / 4 + 63) / 64), (unsigned int) n_src1_rows, 1);
        wmma_f32_to_f16_rows<<<cvt_grid, cvt_block, 0, stream>>>(
            (const float *) src1->data, src1_h.get(), K, s11, n_src1_rows);
        CUDA_CHECK(cudaGetLastError());
    }

    const dim3 grid((unsigned int) ((N + 63) / 64), (unsigned int) ntj, 1);
    const dim3 block(256, 1, 1);
    switch (w_up->type) {
        case GGML_TYPE_Q4_K:
            mul_mat_id_volta_wmma_glu_kernel<GGML_TYPE_Q4_K, 64><<<grid, block, 0, stream>>>(
                (const char *) w_gate->data, (const char *) w_up->data, src1_h.get(),
                ids_src1.get(), ids_dst.get(), tile_spec.get(), (float *) glu->data,
                N, K, s01, s02, s1_dst);
            break;
        case GGML_TYPE_Q5_K:
            mul_mat_id_volta_wmma_glu_kernel<GGML_TYPE_Q5_K, 64><<<grid, block, 0, stream>>>(
                (const char *) w_gate->data, (const char *) w_up->data, src1_h.get(),
                ids_src1.get(), ids_dst.get(), tile_spec.get(), (float *) glu->data,
                N, K, s01, s02, s1_dst);
            break;
        case GGML_TYPE_IQ4_XS:
            mul_mat_id_volta_wmma_glu_kernel<GGML_TYPE_IQ4_XS, 64><<<grid, block, 0, stream>>>(
                (const char *) w_gate->data, (const char *) w_up->data, src1_h.get(),
                ids_src1.get(), ids_dst.get(), tile_spec.get(), (float *) glu->data,
                N, K, s01, s02, s1_dst);
            break;
        default:
            GGML_ABORT("unsupported type for Volta WMMA MoE GLU");
    }
    CUDA_CHECK(cudaGetLastError());
}
