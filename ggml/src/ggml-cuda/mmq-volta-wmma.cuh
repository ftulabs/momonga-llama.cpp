#pragma once

#include "common.cuh"
#include "mmid.cuh"
#include "mmid-volta.cuh"

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA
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

static __device__ __forceinline__ void wmma_get_scale_min_k4_u32(int j, const uint32_t * sc32, uint8_t & d, uint8_t & m) {
    const uint8_t * q = (const uint8_t *) sc32;
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >>  4) | ((q[j - 0] >> 6) << 4);
    }
}

static __device__ __forceinline__ __half2 wmma_u16x2_bias_to_h2(uint32_t packed, float bias_f) {
    const __half2 v = *reinterpret_cast<const __half2 *>(&packed);
    const __half2 bias = __float2half2_rn(bias_f);
    return __hsub2(v, bias);
}

static __device__ __forceinline__ void wmma_unpack_q4k_half(
        int il, uint32_t dm_u32, const uint32_t * sc32, uint4 q16,
        __half * dst_lo, __half * dst_hi) {
    const __half2 dm = *reinterpret_cast<const __half2 *>(&dm_u32);
    const float dall = __half2float(__low2half(dm));
    const float dmin = __half2float(__high2half(dm));
    uint8_t sc1, m1, sc2, m2;
    wmma_get_scale_min_k4_u32(2 * il + 0, sc32, sc1, m1);
    wmma_get_scale_min_k4_u32(2 * il + 1, sc32, sc2, m2);
    const __half2 d1  = __float2half2_rn(dall * (float) sc1);
    const __half2 mn1 = __float2half2_rn(-dmin * (float) m1);
    const __half2 d2  = __float2half2_rn(dall * (float) sc2);
    const __half2 mn2 = __float2half2_rn(-dmin * (float) m2);

    const uint32_t words[4] = { q16.x, q16.y, q16.z, q16.w };
    #pragma unroll
    for (int w = 0; w < 4; ++w) {
        const uint32_t qw = words[w];
        const uint32_t plo0 = ((qw & 0x000Fu) | ((qw & 0x0F00u) << 8)) | 0x64006400u;
        const uint32_t plo1 = (((qw >> 16) & 0x000Fu) | ((qw >> 8) & 0x0F0000u)) | 0x64006400u;
        const uint32_t phi0 = (((qw >> 4) & 0x000Fu) | ((qw & 0xF000u) << 4)) | 0x64006400u;
        const uint32_t phi1 = (((qw >> 20) & 0x000Fu) | ((qw >> 12) & 0x0F0000u)) | 0x64006400u;

        *(__half2 *) (dst_lo + w * 4 + 0) = __hfma2(d1, wmma_u16x2_bias_to_h2(plo0, 1024.0f), mn1);
        *(__half2 *) (dst_lo + w * 4 + 2) = __hfma2(d1, wmma_u16x2_bias_to_h2(plo1, 1024.0f), mn1);
        *(__half2 *) (dst_hi + w * 4 + 0) = __hfma2(d2, wmma_u16x2_bias_to_h2(phi0, 1024.0f), mn2);
        *(__half2 *) (dst_hi + w * 4 + 2) = __hfma2(d2, wmma_u16x2_bias_to_h2(phi1, 1024.0f), mn2);
    }
}

static __device__ __forceinline__ void wmma_unpack_q5k_half(
        int il, uint32_t dm_u32, const uint32_t * sc32, uint4 q16, uint4 qh16,
        __half * dst_lo, __half * dst_hi) {
    const __half2 dm = *reinterpret_cast<const __half2 *>(&dm_u32);
    const float dall = __half2float(__low2half(dm));
    const float dmin = __half2float(__high2half(dm));
    uint8_t sc1, m1, sc2, m2;
    wmma_get_scale_min_k4_u32(2 * il + 0, sc32, sc1, m1);
    wmma_get_scale_min_k4_u32(2 * il + 1, sc32, sc2, m2);
    const __half2 d1  = __float2half2_rn(dall * (float) sc1);
    const __half2 mn1 = __float2half2_rn(-dmin * (float) m1);
    const __half2 d2  = __float2half2_rn(dall * (float) sc2);
    const __half2 mn2 = __float2half2_rn(-dmin * (float) m2);

    const uint32_t words[4]  = { q16.x, q16.y, q16.z, q16.w };
    const uint32_t hwords[4] = { qh16.x, qh16.y, qh16.z, qh16.w };
    const int sh_lo = 2 * il;
    const int sh_hi = 2 * il + 1;
    #pragma unroll
    for (int w = 0; w < 4; ++w) {
        const uint32_t qw  = words[w];
        const uint32_t qhw = hwords[w];
        const uint32_t l0 = ((qw >>  0) & 0xFu) | (((qhw >> ( 0 + sh_lo)) & 1u) << 4);
        const uint32_t l1 = ((qw >>  8) & 0xFu) | (((qhw >> ( 8 + sh_lo)) & 1u) << 4);
        const uint32_t l2 = ((qw >> 16) & 0xFu) | (((qhw >> (16 + sh_lo)) & 1u) << 4);
        const uint32_t l3 = ((qw >> 24) & 0xFu) | (((qhw >> (24 + sh_lo)) & 1u) << 4);
        const uint32_t h0 = ((qw >>  4) & 0xFu) | (((qhw >> ( 0 + sh_hi)) & 1u) << 4);
        const uint32_t h1 = ((qw >> 12) & 0xFu) | (((qhw >> ( 8 + sh_hi)) & 1u) << 4);
        const uint32_t h2 = ((qw >> 20) & 0xFu) | (((qhw >> (16 + sh_hi)) & 1u) << 4);
        const uint32_t h3 = ((qw >> 28) & 0xFu) | (((qhw >> (24 + sh_hi)) & 1u) << 4);

        *(__half2 *) (dst_lo + w * 4 + 0) = __hfma2(d1, wmma_u16x2_bias_to_h2((l0 | (l1 << 16)) | 0x64006400u, 1024.0f), mn1);
        *(__half2 *) (dst_lo + w * 4 + 2) = __hfma2(d1, wmma_u16x2_bias_to_h2((l2 | (l3 << 16)) | 0x64006400u, 1024.0f), mn1);
        *(__half2 *) (dst_hi + w * 4 + 0) = __hfma2(d2, wmma_u16x2_bias_to_h2((h0 | (h1 << 16)) | 0x64006400u, 1024.0f), mn2);
        *(__half2 *) (dst_hi + w * 4 + 2) = __hfma2(d2, wmma_u16x2_bias_to_h2((h2 | (h3 << 16)) | 0x64006400u, 1024.0f), mn2);
    }
}

// Volta (sm_72) FP16 WMMA MoE kernel for Q4_K, Q5_K, Q6_K, Q8_0.
// BN_OUT = 128, J_TOK = 64, BK = 64. 256 threads (8 warps: 4x2 of 32x32 tiles).
// Prefetches next global A/B chunk in registers while computing current WMMA tiles.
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
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA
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
    const int warp_n = warpId & 3;   // 0..3 -> 32 rows of N each
    const int warp_m = warpId >> 2;  // 0..1 -> 32 rows of M each

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[N_WARP_TILES][M_WARP_TILES];
    #pragma unroll
    for (int ni = 0; ni < N_WARP_TILES; ++ni) {
        #pragma unroll
        for (int mi = 0; mi < M_WARP_TILES; ++mi) {
            wmma::fill_fragment(acc[ni][mi], 0.0f);
        }
    }

    const char * exp_base = src0 + (int64_t) ts.expert * s02;

    // B loader: 256 threads -> 8 threads/row (uint4 = 8 halfs -> 64 halfs/row), 32 rows/pass
    constexpr int B_PASSES = 2;
    const int b_lane_k = (tid & 7) * 8;
    const int b_row_in_pass = tid >> 3; // 0..31
    int32_t b_src_row[B_PASSES];
    #pragma unroll
    for (int p = 0; p < B_PASSES; ++p) {
        const int m = p * 32 + b_row_in_pass;
        b_src_row[p] = (m < n_cols) ? ids_src1[col_low + m] : -1;
    }

    // A loader: 256 threads -> 2 threads/row across 128 rows
    const int a_row    = tid >> 1; // 0..127
    const int a_col    = tid & 1;  // 0..1
    const int col0     = a_col * 16;
    const int gn       = n0 + a_row;
    const bool a_valid = gn < N;
    const char * row_ptr = a_valid ? (exp_base + (int64_t) gn * s01) : nullptr;

    auto run_mma_k64 = [&]() {
        #pragma unroll
        for (int kk = 0; kk < 64; kk += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a_frag[N_WARP_TILES];
            #pragma unroll
            for (int ni = 0; ni < N_WARP_TILES; ++ni) {
                wmma::load_matrix_sync(a_frag[ni], &smem.in.A[warp_n * 32 + ni * 16][kk], 64 + 8);
            }
            #pragma unroll
            for (int mi = 0; mi < M_WARP_TILES; ++mi) {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b_frag;
                wmma::load_matrix_sync(b_frag, &smem.in.B[warp_m * 32 + mi * 16][kk], 64 + 8);
                #pragma unroll
                for (int ni = 0; ni < N_WARP_TILES; ++ni) {
                    wmma::mma_sync(acc[ni][mi], a_frag[ni], b_frag, acc[ni][mi]);
                }
            }
        }
    };

    if constexpr (type_x == GGML_TYPE_Q4_K || type_x == GGML_TYPE_Q5_K) {
        const int n_steps = (int) (K / QK_K) * 4;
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
            const uint32_t sc32[3] = { cur_hdr.y, cur_hdr.z, cur_hdr.w };
            if constexpr (type_x == GGML_TYPE_Q4_K) {
                wmma_unpack_q4k_half(0, cur_hdr.x, sc32, cur_qs,
                    &smem.in.A[a_row][col0], &smem.in.A[a_row][col0 + 32]);
            } else {
                wmma_unpack_q5k_half(0, cur_hdr.x, sc32, cur_qs, cur_qh,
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
            const int m = p * 32 + b_row_in_pass;
            *(uint4 *) (&smem.in.B[m][b_lane_k]) = cur_b[p];
        }
        __syncthreads();

        #pragma unroll 1
        for (int s = 0; s < n_steps; ++s) {
            const int next_s = s + 1;
            const bool has_next = next_s < n_steps;
            uint4 nxt_hdr = cur_hdr;
            uint4 nxt_qs  = make_uint4(0, 0, 0, 0);
            uint4 nxt_qh  = make_uint4(0, 0, 0, 0);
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
                        }
                        nxt_qs = *(const uint4 *) (blk->qs + 32 * nil + col0);
                        nxt_qh = *(const uint4 *) (blk->qh + col0);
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
                const int nil = next_s & 3;
                if (a_valid) {
                    const uint32_t sc32[3] = { cur_hdr.y, cur_hdr.z, cur_hdr.w };
                    if constexpr (type_x == GGML_TYPE_Q4_K) {
                        wmma_unpack_q4k_half(nil, cur_hdr.x, sc32, nxt_qs,
                            &smem.in.A[a_row][col0], &smem.in.A[a_row][col0 + 32]);
                    } else {
                        wmma_unpack_q5k_half(nil, cur_hdr.x, sc32, nxt_qs, nxt_qh,
                            &smem.in.A[a_row][col0], &smem.in.A[a_row][col0 + 32]);
                    }
                }
                #pragma unroll
                for (int p = 0; p < B_PASSES; ++p) {
                    const int m = p * 32 + b_row_in_pass;
                    *(uint4 *) (&smem.in.B[m][b_lane_k]) = nxt_b[p];
                }
                __syncthreads();
            }
        }
    } else if constexpr (type_x == GGML_TYPE_Q6_K) {
        const int nb = (int) (K / QK_K);
        #pragma unroll 1
        for (int kb = 0; kb < nb; ++kb) {
            float dall = 0.0f;
            const block_q6_K * blk = a_valid ? ((const block_q6_K *) row_ptr + kb) : nullptr;
            if (a_valid) {
                __half d_h;
                memcpy(&d_h, &blk->d, sizeof(__half));
                dall = __half2float(d_h);
            }
            #pragma unroll 1
            for (int il = 0; il < 4; ++il) {
                const int k_off = kb * 256 + il * 64;
                if (a_valid) {
                    const int ip    = il >> 1;
                    const int is_hi = il & 1;
                    const int sc_base = 8 * ip + a_col + 2 * is_hi;
                    const __half2 d1 = __float2half2_rn(dall * (float) blk->scales[sc_base + 0]);
                    const __half2 d2 = __float2half2_rn(dall * (float) blk->scales[sc_base + 2]);

                    const uint16_t * ql0p = (const uint16_t *) (blk->ql + 64 * ip + col0);
                    const uint16_t * ql1p = (const uint16_t *) (blk->ql + 64 * ip + 32 + col0);
                    const uint16_t * qhp  = (const uint16_t *) (blk->qh + 32 * ip + col0);
                    const int ql_sh  = is_hi * 4;
                    const int qh_sh0 = is_hi * 4;
                    const int qh_sh1 = is_hi * 4 + 2;

                    #pragma unroll
                    for (int w = 0; w < 8; ++w) {
                        const uint32_t ql0_16 = ql0p[w];
                        const uint32_t ql1_16 = ql1p[w];
                        const uint32_t qh_16  = qhp[w];

                        const uint32_t a0 = ((ql0_16 >> (0 + ql_sh)) & 0xFu) | (((qh_16 >> (0 + qh_sh0)) & 3u) << 4);
                        const uint32_t a1 = ((ql0_16 >> (8 + ql_sh)) & 0xFu) | (((qh_16 >> (8 + qh_sh0)) & 3u) << 4);
                        const uint32_t b0 = ((ql1_16 >> (0 + ql_sh)) & 0xFu) | (((qh_16 >> (0 + qh_sh1)) & 3u) << 4);
                        const uint32_t b1 = ((ql1_16 >> (8 + ql_sh)) & 0xFu) | (((qh_16 >> (8 + qh_sh1)) & 3u) << 4);

                        *(__half2 *) (&smem.in.A[a_row][col0 + w * 2 +  0]) = __hmul2(d1, wmma_u16x2_bias_to_h2((a0 | (a1 << 16)) | 0x64006400u, 1056.0f));
                        *(__half2 *) (&smem.in.A[a_row][col0 + w * 2 + 32]) = __hmul2(d2, wmma_u16x2_bias_to_h2((b0 | (b1 << 16)) | 0x64006400u, 1056.0f));
                    }
                } else {
                    *(uint4 *) (&smem.in.A[a_row][col0 +  0]) = make_uint4(0, 0, 0, 0);
                    *(uint4 *) (&smem.in.A[a_row][col0 +  8]) = make_uint4(0, 0, 0, 0);
                    *(uint4 *) (&smem.in.A[a_row][col0 + 32]) = make_uint4(0, 0, 0, 0);
                    *(uint4 *) (&smem.in.A[a_row][col0 + 40]) = make_uint4(0, 0, 0, 0);
                }
                #pragma unroll
                for (int p = 0; p < B_PASSES; ++p) {
                    const int m = p * 32 + b_row_in_pass;
                    const int srow = b_src_row[p];
                    *(uint4 *) (&smem.in.B[m][b_lane_k]) = (srow >= 0)
                        ? *(const uint4 *) (src1_h + (int64_t) srow * K + k_off + b_lane_k)
                        : make_uint4(0, 0, 0, 0);
                }
                __syncthreads();
                run_mma_k64();
                __syncthreads();
            }
        }
    }

    __syncthreads();
    #pragma unroll
    for (int ni = 0; ni < N_WARP_TILES; ++ni) {
        #pragma unroll
        for (int mi = 0; mi < M_WARP_TILES; ++mi) {
            wmma::store_matrix_sync(&smem.out[warp_n * 32 + ni * 16][warp_m * 32 + mi * 16], acc[ni][mi], J_TOK, wmma::mem_row_major);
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
#else
    GGML_UNUSED_VARS(src0, src1_h, ids_src1, ids_dst, tile_spec, dst, N, K, s01, s02, s1_dst);
    NO_DEVICE_CODE;
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA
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
        return e != nullptr && atoi(e) != 0;
    }();
    switch (src0->type) {
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
            if (src0->ne[0] % QK_K != 0) {
                return false;
            }
            break;
        case GGML_TYPE_Q6_K:
            if (!q6k_enabled || src0->ne[0] % QK_K != 0) {
                return false;
            }
            break;
        default:
            return false;
    }
    const int64_t n_tokens = src1->ne[2];
    const int64_t n_experts = src0->ne[2];
    const int64_t n_expert_used = ids->ne[0];
    if (n_tokens < 256 || src1->ne[3] != 1 || n_experts <= 0) {
        return false;
    }
    static const int64_t env_min_avg = [] {
        const char * e = getenv("GGML_CUDA_VOLTA_WMMA_MIN_AVG");
        return e != nullptr ? (int64_t) atoi(e) : -1;
    }();
    const int64_t min_avg = env_min_avg >= 0 ? env_min_avg : (src0->type == GGML_TYPE_Q4_K ? 24 : 32);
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

void ggml_cuda_mul_mat_id_volta_wmma(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    const ggml_tensor * ids  = dst->src[2];

    cudaStream_t stream = ctx.stream();

    const int64_t ne0  = dst->ne[0];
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

    const int si1  = (int) (ids->nb[1] / sizeof(int32_t));
    const int sis1 = (int) (src1->nb[2] / src1->nb[1]);
    const int64_t s1_dst = dst->nb[1] / ggml_type_size(dst->type);
    const int64_t s2_dst = dst->nb[2] / ggml_type_size(dst->type);

    ggml_cuda_launch_mm_ids_helper(
        (const int32_t *) ids->data, ids_src1.get(), ids_dst.get(), tile_spec.get(),
        (int) ne02, (int) ne12, (int) n_expert_used, (int) ne11, J_tok,
        si1, sis1, /*write_inverse =*/ false, dst->data, (int) ne0, s1_dst, s2_dst, dst->type, stream);
    CUDA_CHECK(cudaGetLastError());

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
        default:
            GGML_ABORT("unsupported type for Volta WMMA MoE");
    }
    CUDA_CHECK(cudaGetLastError());
}
