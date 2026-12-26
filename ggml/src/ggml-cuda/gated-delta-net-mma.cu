#include "common-arch.cuh"
#include "common-context.cuh"
#include "common-reduce.cuh"
#include "common-math.cuh"
#include "gated-delta-net-mma.cuh"
#include "convert.cuh"
#include "mma.cuh"

#include <climits>
#include <mutex>
#include <type_traits>
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA && __CUDA_ARCH__ < GGML_CUDA_CC_TURING
#include <mma.h>
#endif

namespace ggml_cuda_gated_delta_net_mma {
constexpr int D = 128;
using bf16      = nv_bfloat16;

template <int R, int C> struct matrix {
#ifdef GGML_USE_HIP
    static constexpr int alloc = C + 4;
#else
    static constexpr int alloc = C;
#endif // GGML_USE_HIP
    bf16 hi[R * alloc], lo[R * alloc];

    static __device__ __forceinline__ int index(int r, int c) {
#ifdef GGML_USE_HIP
        return r * alloc + c;
#else
        return 2 * ggml_cuda_mma::swizzle<C / 2, nv_bfloat162>(r * (C / 2) + c / 2, r) + c % 2;
#endif // GGML_USE_HIP
    }

    __device__ __forceinline__ void store2(int r, int c, float2 x) {
#ifdef GGML_USE_MUSA
        store(r, c, x.x);
        store(r, c + 1, x.y);
#else
        const int    i                            = index(r, c);
        const auto   h                            = __float22bfloat162_rn(x);
        const float2 rounded                      = __bfloat1622float2(h);
        *reinterpret_cast<nv_bfloat162 *>(hi + i) = h;
        *reinterpret_cast<nv_bfloat162 *>(lo + i) =
            __float22bfloat162_rn(make_float2(x.x - rounded.x, x.y - rounded.y));
#endif // GGML_USE_MUSA
    }

    __device__ __forceinline__ void store(int r, int c, float x) {
        const int  i = index(r, c);
        const bf16 h = __float2bfloat16(x);
        hi[i]        = h;
        lo[i]        = __float2bfloat16(x - __bfloat162float(h));
    }
};

template <int C, int V> struct alignas(128) shared {
    matrix<C, D> q, k;
    matrix<C, C> p, inverse;
    matrix<C, V> delta;

    union {
        matrix<D, V> state;
        matrix<C, V> solved;
    } scratch;

    float lower[C * C], prefix[C], beta[C];

    static __device__ __forceinline__ int lower_index(int r, int c) { return r * C + c; }
};

#if defined(AMPERE_MMA_AVAILABLE) || (defined(AMD_WMMA_AVAILABLE) && defined(RDNA3)) || defined(AMD_MFMA_AVAILABLE)
using namespace ggml_cuda_mma;
#ifdef GGML_USE_HIP
using acc    = tile<16, 16, float, DATA_LAYOUT_J_MAJOR>;
using a_tile = tile<16, 8, nv_bfloat162, get_input_data_layout()>;
using b_tile = a_tile;
#else
using acc    = tile<16, 8, float>;
using a_tile = tile<16, 8, nv_bfloat162>;
using b_tile = tile<8, 8, nv_bfloat162>;
#endif // GGML_USE_HIP

template <class tile_t, bool TRANS, int R, int C>
__device__ __forceinline__ tile_t load(const matrix<R, C> & m, int row, int col, bool low) {
    tile_t       t;
    const bf16 * data = low ? m.lo : m.hi;
#ifdef GGML_USE_HIP
#ifdef AMD_MFMA_AVAILABLE
    if constexpr (!TRANS) {
#pragma unroll
        for (int i = 0; i < tile_t::ne; ++i) {
            const int r = row + tile_t::get_i(i), c = col + 2 * tile_t::get_j(i);
            t.x[i] = *reinterpret_cast<const nv_bfloat162 *>(data + m.index(r, c));
        }
    } else {
#pragma unroll
        for (int i = 0; i < tile_t::ne; ++i) {
            const int  r = row + tile_t::get_i(i), c = col + 2 * tile_t::get_j(i);
            const bf16 x = data[m.index(c, r)];
            const bf16 y = data[m.index(c + 1, r)];
            t.x[i]       = __float22bfloat162_rn(make_float2(__bfloat162float(x), __bfloat162float(y)));
        }
    }
#else
#pragma unroll
    for (int i = 0; i < tile_t::ne; ++i) {
        const int  r = row + tile_t::get_i(i), c = col + 2 * tile_t::get_j(i);
        const bf16 x = data[TRANS ? m.index(c, r) : m.index(r, c)];
        const bf16 y = data[TRANS ? m.index(c + 1, r) : m.index(r, c + 1)];
        t.x[i]       = __float22bfloat162_rn(make_float2(__bfloat162float(x), __bfloat162float(y)));
    }
#endif // AMD_MFMA_AVAILABLE
#else
    const auto * packed = reinterpret_cast<const nv_bfloat162 *>(data);
    if constexpr (TRANS) {
        load_ldmatrix_trans_swizzled<C / 2>(t, packed, col * (C / 2) + row / 2);
    } else {
        load_ldmatrix_swizzled<C / 2>(t, packed, row * (C / 2) + col / 2);
    }
#endif // GGML_USE_HIP
    return t;
}

// B is addressed as B-transpose. Preserve both BF16 first-order residual terms.
template <int K, bool TA = false, bool TB = false, int AR, int AC, int BR, int BC>
__device__ __forceinline__ void product(acc & c, const matrix<AR, AC> & a, const matrix<BR, BC> & b, int row, int col) {
#pragma unroll
    for (int k = 0; k < K; k += 16) {
        const auto ah = load<a_tile, TA>(a, row, k, false);
        const auto al = load<a_tile, TA>(a, row, k, true);
        const auto bh = load<b_tile, TB>(b, col, k, false);
        const auto bl = load<b_tile, TB>(b, col, k, true);
        mma(c, al, bh);
        mma(c, ah, bl);
        mma(c, ah, bh);
    }
}

template <int R, int C> __device__ __forceinline__ void store(matrix<R, C> & m, const acc & x, int r, int c) {
#pragma unroll
#ifdef GGML_USE_HIP
    for (int i = 0; i < acc::ne; ++i) {
        m.store(r + acc::get_i(i), c + acc::get_j(i), x.x[i]);
    }
#else
    for (int i = 0; i < acc::ne; i += 2) {
        m.store2(r + acc::get_i(i), c + acc::get_j(i), make_float2(x.x[i], x.x[i + 1]));
    }
#endif // GGML_USE_HIP
}
#endif // defined(AMPERE_MMA_AVAILABLE) || (defined(AMD_WMMA_AVAILABLE) && defined(RDNA3)) || defined(AMD_MFMA_AVAILABLE)

// Each block owns V independent value columns and advances by C tokens.
// Keep recurrent state in FP32; pack high/residual BF16 operands inside the block.
// T: type of q, k and v
template <typename T, int C, int V, int BLOCKS = 1>
static __global__ __launch_bounds__(256, BLOCKS) void gdn_single(ggml_cuda_gdn_mma_args<T> a) {
#if defined(AMPERE_MMA_AVAILABLE) || (defined(AMD_WMMA_AVAILABLE) && defined(RDNA3)) || defined(AMD_MFMA_AVAILABLE)
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    static_assert(256 % warp_size == 0, "block must span a whole number of waves");
    constexpr int warps = 256 / warp_size;
    constexpr int input_rows = warp_size / 32;  // input rows a wave stages per step
#ifdef GGML_USE_HIP
    constexpr int N = 16;
#else
    constexpr int N = 8;
#endif // GGML_USE_HIP
    static_assert(C >= 16 && (C & (C - 1)) == 0 && V % N == 0 && D % V == 0, "invalid GDN tile");
    extern __shared__ __align__(128) unsigned char bytes[];
    auto & s    = *reinterpret_cast<shared<C, V> *>(bytes);
    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int tid = warp * warp_size + lane;
    const int sub = warp_size > 32 ? lane / 32 : 0;
    const int slane = warp_size > 32 ? lane % 32 : lane;
    const int slice = blockIdx.x % (D / V);
    const int h = (blockIdx.x / (D / V)) % a.H;
    const int seq = blockIdx.x / ((D / V) * a.H);
    const int v0 = slice * V;
    const int64_t soff = ((int64_t) seq * a.H + h) * D * D;
    const int64_t qoff = (seq / a.rq3) * a.sq3 + (h % a.H_k) * a.sq1;
    const int64_t voff = seq * a.sv3 + h * a.sv1 + v0;
    const int64_t goff = seq * a.sb3 + h * a.sb1;
    float * out = a.dst + ((int64_t) seq * a.n_tokens * a.H + h) * D + v0;
    constexpr int state_tiles = (D / 16) * (V / N);
    constexpr int PER_WARP = state_tiles / warps;
    static_assert(state_tiles % warps == 0, "state must divide across warps");
    acc state[PER_WARP];
#pragma unroll
    for (int j = 0; j < PER_WARP; ++j) {
        const int tile_index = warp + j * warps, r = (tile_index / (V / N)) * 16, c = (tile_index % (V / N)) * N;
#pragma unroll
        for (int i = 0; i < acc::ne; ++i) {
            state[j].x[i] = a.state[soff + (v0 + c + acc::get_j(i)) * D + r + acc::get_i(i)];
        }
    }
    auto read_qk = [&](int64_t t, float4 & q, float4 & k) {
        q = k = make_float4(0, 0, 0, 0);
        if (t < a.n_tokens) {
            const int64_t off = qoff + t * a.sq2 + 4 * slane;
            if constexpr (std::is_same_v<T, float>) {
                if ((((uintptr_t) (a.q + off) | (uintptr_t) (a.k + off)) & 15) == 0) {
                    q = *reinterpret_cast<const float4 *>(a.q + off);
                    k = *reinterpret_cast<const float4 *>(a.k + off);
                    return;
                }
            }
            q = make_float4(ggml_cuda_cast<float>(a.q[off]),     ggml_cuda_cast<float>(a.q[off + 1]),
                            ggml_cuda_cast<float>(a.q[off + 2]), ggml_cuda_cast<float>(a.q[off + 3]));
            k = make_float4(ggml_cuda_cast<float>(a.k[off]),     ggml_cuda_cast<float>(a.k[off + 1]),
                            ggml_cuda_cast<float>(a.k[off + 2]), ggml_cuda_cast<float>(a.k[off + 3]));
        }
    };
    // Carry the first eight input rows across chunks to hide global-load latency.
    constexpr int  QK_ROWS  = warps * input_rows;
    constexpr bool PREFETCH = C == 16 && V == 32;
    float4 next_q;
    float4 next_k;
    if constexpr (PREFETCH) {
        read_qk(warp * input_rows + sub, next_q, next_k);
    }
    for (int64_t t0 = 0; t0 < a.n_tokens; t0 += C) {
        const int valid = min((int64_t) C, a.n_tokens - t0);
#pragma unroll
        for (int j = 0; j < C / QK_ROWS; ++j) {
            const int t = warp * input_rows + sub + QK_ROWS * j;
            const int d = 4 * slane;
            float4 q;
            float4 k;
            if (PREFETCH && j == 0) {
                q = next_q;
                k = next_k;
            } else {
                read_qk(t0 + t, q, k);
            }
            s.q.store2(t, d, make_float2(q.x * a.scale, q.y * a.scale));
            s.q.store2(t, d + 2, make_float2(q.z * a.scale, q.w * a.scale));
            s.k.store2(t, d, make_float2(k.x, k.y));
            s.k.store2(t, d + 2, make_float2(k.z, k.w));
        }
        // Load gates in parallel before the FP32 prefix scan.
        if (warp == 0) {
            float carry = 0.f;
            for (int base = 0; base < C; base += warp_size) {
                const int   t    = base + lane;
                float       g    = t < valid ? a.g[goff + (t0 + t) * a.sb2] : 0.f;
                const float beta = t < valid ? a.beta[goff + (t0 + t) * a.sb2] : 0.f;
#pragma unroll
                for (int offset = 1; offset < warp_size; offset *= 2) {
                    const float previous = ggml_cuda_shfl_up(g, offset, warp_size);
                    if (lane >= offset) {
                        g += previous;
                    }
                }
                g += carry;
                if (t < C) {
                    s.prefix[t] = g;
                    s.beta[t]   = beta;
                }
                carry = ggml_cuda_shfl(g, warp_size - 1, warp_size);
            }
        }
#pragma unroll
        for (int j = 0; j < PER_WARP; ++j) {
            const int ti = warp + j * warps;
            store(s.scratch.state, state[j], (ti / (V / N)) * 16, (ti % (V / N)) * N);
        }
        __syncthreads();
        if constexpr (PREFETCH) {
            if (t0 + C < a.n_tokens) {
                read_qk(t0 + C + warp * input_rows + sub, next_q, next_k);
            }
        }
        // V32 overlaps Gram work with one output tile per projection warp.
        constexpr bool SPLIT_PROJECTION = C == 16 && V == 32;
        acc            base_output[((C / 16) * (V / N) + warps - 1) / warps];
        // delta = beta * (v - decay * K S), base output = decay * Q S
        auto           project = [&]() {
            if constexpr (V == 32) {
                if (warp < 4) {
                    return;
                }
            }
            for (int ti = (V == 32 ? warp - 4 : warp); ti < (C / 16) * (V / N); ti += (V == 32 ? 4 : warps)) {
                const int r = (ti / (V / N)) * 16;
                const int c = (ti % (V / N)) * N;
                acc qs;
                acc ks;
                product<D, false, true>(qs, s.q, s.scratch.state, r, c);
                product<D, false, true>(ks, s.k, s.scratch.state, r, c);
#pragma unroll
                for (int i = 0; i < acc::ne; ++i) {
                    const int t = r + acc::get_i(i);
                    const int v = c + acc::get_j(i);
                    const float decay = expf(s.prefix[t]);
                    const float vv    = t < valid ? ggml_cuda_cast<float>(a.v[voff + (t0 + t) * a.sv2 + v]) : 0.f;
                    s.delta.store(t, v, s.beta[t] * (vv - decay * ks.x[i]));
                    base_output[ti / warps].x[i] = decay * qs.x[i];
                }
            }
        };
        // A = beta * strict_tril(K K^T * decay), P = tril(Q K^T * decay)
        for (int ti = warp; ti < 2 * (C / 16) * (C / N) && (V != 32 || warp < 4); ti += (V == 32 ? 4 : warps)) {
            const bool gram = ti < (C / 16) * (C / N);
            const int  t = ti % ((C / 16) * (C / N)), r = (t / (C / N)) * 16, c = (t % (C / N)) * N;
            acc        x;
            if (gram) {
                product<D>(x, s.k, s.k, r, c);
            } else {
                product<D>(x, s.q, s.k, r, c);
            }
#pragma unroll
            for (int i = 0; i < acc::ne; ++i) {
                const int   rr = r + acc::get_i(i), cc = c + acc::get_j(i);
                const float v = rr < valid && cc <= rr ? x.x[i] * expf(s.prefix[rr] - s.prefix[cc]) : 0.f;
                if (gram) {
                    if (cc < rr) {
                        s.lower[s.lower_index(rr, cc)] = v * s.beta[rr];
                    }
                } else {
                    s.p.store(rr, cc, v);
                }
            }
        }
        if constexpr (V == 32) {
            project();
        }
        __syncthreads();
        // inverse = (I + A)^-1 by forward substitution
        for (int row = warp; row < C; row += warps) {
            float x[(C + warp_size - 1) / warp_size];
#pragma unroll
            for (int j = 0; j < (C + warp_size - 1) / warp_size; ++j) {
                const int col = lane + warp_size * j;
                x[j] = col == row ? 1.f : (col < row ? -s.lower[s.lower_index(row, col)] : 0.f);
            }
            for (int pivot = row - 1; pivot > 0; --pivot) {
                const float xp = ggml_cuda_shfl(x[pivot / warp_size], pivot % warp_size, warp_size);
#pragma unroll
                for (int j = 0; j < (C + warp_size - 1) / warp_size; ++j) {
                    const int col = lane + warp_size * j;
                    if (col < pivot) {
                        x[j] -= xp * s.lower[s.lower_index(pivot, col)];
                    }
                }
            }
#pragma unroll
            for (int j = 0; j < (C + warp_size - 1) / warp_size; ++j) {
                if (lane + warp_size * j < C) {
                    s.inverse.store(row, lane + warp_size * j, x[j]);
                }
            }
        }
        if constexpr (V != 32) {
            project();
        }
        __syncthreads();
        // solved = inverse * delta
        for (int ti = warp; ti < (C / 16) * (V / N); ti += warps) {
            const int r = (ti / (V / N)) * 16;
            const int c = (ti % (V / N)) * N;
            acc       x;
            product<C, false, true>(x, s.inverse, s.delta, r, c);
            store(s.scratch.solved, x, r, c);
        }
        __syncthreads();
        // out = base output + P * solved
        for (int ti = (SPLIT_PROJECTION ? warp - 4 : warp); ti < (C / 16) * (V / N) && (!SPLIT_PROJECTION || warp >= 4);
             ti += warps) {
            const int r = (ti / (V / N)) * 16;
            const int c = (ti % (V / N)) * N;
            acc       x;
            product<C, false, true>(x, s.p, s.scratch.solved, r, c);
#pragma unroll
            for (int i = 0; i < acc::ne; ++i) {
                const int t = r + acc::get_i(i);
                const int v = c + acc::get_j(i);
                if (t < valid) {
                    out[(t0 + t) * a.H * D + v] = base_output[ti / warps].x[i] + x.x[i];
                }
            }
        }
        // S = decay(chunk) * S + K^T * (solved * decay to chunk end)
        for (int i = tid; i < C * V; i += warps * warp_size) {
            const int t = i / V;
            const int v = i % V;
            const int j = s.scratch.solved.index(t, v);
            const float x = __bfloat162float(s.scratch.solved.hi[j]) + __bfloat162float(s.scratch.solved.lo[j]);
            s.delta.store(t, v, x * expf(s.prefix[valid - 1] - s.prefix[t]));
        }
        __syncthreads();
        const float decay = expf(s.prefix[valid - 1]);
#pragma unroll
        for (int j = 0; j < PER_WARP; ++j) {
            const int ti = warp + j * warps;
            const int r = (ti / (V / N)) * 16;
            const int c = (ti % (V / N)) * N;
#pragma unroll
            for (int i = 0; i < acc::ne; ++i) {
                state[j].x[i] *= decay;
            }
            product<C, true, true>(state[j], s.k, s.delta, r, c);
        }
        __syncthreads();
    }
#pragma unroll
    for (int j = 0; j < PER_WARP; ++j) {
        const int ti = warp + j * warps;
        const int r = (ti / (V / N)) * 16;
        const int c = (ti % (V / N)) * N;
#pragma unroll
        for (int i = 0; i < acc::ne; ++i) {
            a.state_out[soff + (v0 + c + acc::get_j(i)) * D + r + acc::get_i(i)] = state[j].x[i];
        }
    }
#else
    GGML_UNUSED_VARS(a);
    NO_DEVICE_CODE;
#endif // defined(AMPERE_MMA_AVAILABLE) || (defined(AMD_WMMA_AVAILABLE) && defined(RDNA3)) || defined(AMD_MFMA_AVAILABLE)
}

template <typename T, int C, int V, int BLOCKS = 1>
static bool init(int device) {
    static std::once_flag once[GGML_CUDA_MAX_DEVICES];
    static bool           available[GGML_CUDA_MAX_DEVICES] = {};
    std::call_once(once[device], [device] {
        ggml_cuda_set_device(device);
        if (sizeof(shared<C, V>) > ggml_cuda_info().devices[device].smpbo) {
            return;
        }
        const auto status = cudaFuncSetAttribute((const void *) gdn_single<T, C, V, BLOCKS>,
                                                 cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(shared<C, V>));
        available[device] = status == cudaSuccess;
        if (status != cudaSuccess) {
            (void) cudaGetLastError();
        }
    });
    return available[device];
}

template <int R, int C> struct matrix_v {
    static constexpr int alloc = C + 8;
    __half hi[R * alloc];

    static __device__ __forceinline__ int index(int r, int c) { return r * alloc + c; }

    __device__ __forceinline__ void store2(int r, int c, float2 x) {
        *reinterpret_cast<__half2 *>(hi + index(r, c)) = __float22half2_rn(x);
    }

    __device__ __forceinline__ void store(int r, int c, float x) {
        hi[index(r, c)] = __float2half(x);
    }
};

template <int C, int V> struct alignas(128) shared_volta {
    matrix_v<C, D> q, k;
    matrix_v<C, C> p, inverse;
    matrix_v<C, V> delta;
    union {
        matrix_v<D, V> state;
        matrix_v<C, V> solved;
    } scratch;
    float fbuf[8][256];
    float lower[C * C], prefix[C], beta[C], exp_p[C], exp_tail[C];
};
static_assert(sizeof(shared_volta<32, 32>) <= 49152, "shared_volta<32, 32> must fit 2 blocks in 96KB Volta SMEM");

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA && __CUDA_ARCH__ < GGML_CUDA_CC_TURING
template <int K, bool TA = false, bool TB = false, int AR, int AC, int BR, int BC>
__device__ __forceinline__ void product_v_acc(
        nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> & c,
        const matrix_v<AR, AC> & a, const matrix_v<BR, BC> & b, int row, int col) {
    using namespace nvcuda;
#pragma unroll
    for (int k = 0; k < K; k += 16) {
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half,
            typename std::conditional<TA, wmma::col_major, wmma::row_major>::type> ah;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half,
            typename std::conditional<TB, wmma::row_major, wmma::col_major>::type> bh;
        if constexpr (TA) {
            wmma::load_matrix_sync(ah, a.hi + a.index(k, row), a.alloc);
        } else {
            wmma::load_matrix_sync(ah, a.hi + a.index(row, k), a.alloc);
        }
        if constexpr (TB) {
            wmma::load_matrix_sync(bh, b.hi + b.index(k, col), b.alloc);
        } else {
            wmma::load_matrix_sync(bh, b.hi + b.index(col, k), b.alloc);
        }
        wmma::mma_sync(c, ah, bh, c);
    }
}
#endif

template <typename T, int C, int V>
static __global__ __launch_bounds__(256, 2) void gdn_single_volta(ggml_cuda_gdn_mma_args<T> a) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA && __CUDA_ARCH__ < GGML_CUDA_CC_TURING
    using namespace nvcuda;
    static_assert(C == 32 && V == 32 && D == 128, "Volta GDN WMMA requires C=32, V=32, D=128");
    extern __shared__ __align__(128) unsigned char bytes[];
    auto & s = *reinterpret_cast<shared_volta<C, V> *>(bytes);

    const int lane  = threadIdx.x; // 0..31
    const int warp  = threadIdx.y; // 0..7
    const int slice = blockIdx.x % (D / V);
    const int h     = (blockIdx.x / (D / V)) % a.H;
    const int seq   = blockIdx.x / ((D / V) * a.H);
    const int v0    = slice * V;

    const int64_t soff = ((int64_t) seq * a.H + h) * D * D;
    const int64_t qoff = (seq / a.rq3) * a.sq3 + (h % a.H_k) * a.sq1;
    const int64_t voff = seq * a.sv3 + h * a.sv1 + v0;
    const int64_t goff = seq * a.sb3 + h * a.sb1;
    float *       out  = a.dst + ((int64_t) seq * a.n_tokens * a.H + h) * D + v0;

    // 128x32 state = 8x2 = 16 tiles of 16x16 -> 2 tiles per warp
    constexpr int STATE_TILES = (D / 16) * (V / 16);
    constexpr int PER_WARP = STATE_TILES / 8; // 2
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> state_frag[PER_WARP];
    #pragma unroll
    for (int j = 0; j < PER_WARP; ++j) {
        const int ti = warp + j * 8;
        const int r = (ti >> 1) * 16;
        const int c = (ti & 1) * 16;
        wmma::load_matrix_sync(state_frag[j], a.state + soff + (int64_t) (v0 + c) * D + r, D, wmma::mem_col_major);
    }

    for (int64_t t0 = 0; t0 < a.n_tokens; t0 += C) {
        const int valid = min((int64_t) C, a.n_tokens - t0);

        #pragma unroll
        for (int j = 0; j < C / 8; ++j) {
            const int t = warp + 8 * j;
            const int d = 4 * lane;
            float4 q = make_float4(0, 0, 0, 0);
            float4 k = make_float4(0, 0, 0, 0);
            if (t0 + t < a.n_tokens) {
                const int64_t off = qoff + (t0 + t) * a.sq2 + d;
                if ((((uintptr_t) (a.q + off) | (uintptr_t) (a.k + off)) & 15) == 0) {
                    q = *reinterpret_cast<const float4 *>(a.q + off);
                    k = *reinterpret_cast<const float4 *>(a.k + off);
                } else {
                    q = make_float4(a.q[off], a.q[off + 1], a.q[off + 2], a.q[off + 3]);
                    k = make_float4(a.k[off], a.k[off + 1], a.k[off + 2], a.k[off + 3]);
                }
            }
            s.q.store2(t, d + 0, make_float2(q.x * a.scale, q.y * a.scale));
            s.q.store2(t, d + 2, make_float2(q.z * a.scale, q.w * a.scale));
            s.k.store2(t, d + 0, make_float2(k.x, k.y));
            s.k.store2(t, d + 2, make_float2(k.z, k.w));
        }

        if (warp == 0) {
            const int t = lane;
            float g = (t < valid) ? a.g[goff + (t0 + t) * a.sb2] : 0.f;
            const float beta = (t < valid) ? a.beta[goff + (t0 + t) * a.sb2] : 0.f;
            #pragma unroll
            for (int offset = 1; offset < 32; offset *= 2) {
                const float prev = ggml_cuda_shfl_up(g, offset, 32);
                if (lane >= offset) {
                    g += prev;
                }
            }
            const float g_last = ggml_cuda_shfl(g, valid - 1, 32);
            s.prefix[t]   = g;
            s.beta[t]     = beta;
            s.exp_p[t]    = expf(g);
            s.exp_tail[t] = (t < valid) ? expf(g_last - g) : 0.f;
        }

        #pragma unroll
        for (int j = 0; j < PER_WARP; ++j) {
            const int ti = warp + j * 8;
            const int r = (ti >> 1) * 16;
            const int c = (ti & 1) * 16;
            wmma::store_matrix_sync(s.fbuf[warp], state_frag[j], 16, wmma::mem_row_major);
            for (int i = lane; i < 256; i += 32) {
                s.scratch.state.store(r + (i >> 4), c + (i & 15), s.fbuf[warp][i]);
            }
        }
        __syncthreads();

        // 8 warps work in parallel:
        // warps 0..3: gram (32x32 -> 4 tiles) AND P (32x32 -> 4 tiles)
        // warps 4..7: ks   (32x32 -> 4 tiles) FIRST, then qs (32x32 -> 4 tiles) left in s.fbuf[warp]
        //             so no base_out_frag stays live across the inverse/solved barriers (STACK:0).
        if (warp < 4) {
            const int r = (warp >> 1) * 16;
            const int c = (warp & 1) * 16;
            // gram tile (only strictly lower triangular needed; still fast to check c <= r)
            if (c <= r) {
                wmma::fragment<wmma::accumulator, 16, 16, 16, float> xg;
                wmma::fill_fragment(xg, 0.0f);
                product_v_acc<D, false, false>(xg, s.k, s.k, r, c);
                wmma::store_matrix_sync(s.fbuf[warp], xg, 16, wmma::mem_row_major);
                for (int i = lane; i < 256; i += 32) {
                    const int rr = r + (i >> 4), cc = c + (i & 15);
                    if (cc < rr) {
                        const float v = (rr < valid) ? s.fbuf[warp][i] * expf(s.prefix[rr] - s.prefix[cc]) : 0.f;
                        s.lower[rr * C + cc] = v * s.beta[rr];
                    }
                }
            }
            // P tile (lower triangular)
            if (c <= r) {
                wmma::fragment<wmma::accumulator, 16, 16, 16, float> xp;
                wmma::fill_fragment(xp, 0.0f);
                product_v_acc<D, false, false>(xp, s.q, s.k, r, c);
                wmma::store_matrix_sync(s.fbuf[warp], xp, 16, wmma::mem_row_major);
                for (int i = lane; i < 256; i += 32) {
                    const int rr = r + (i >> 4), cc = c + (i & 15);
                    const float v = (rr < valid && cc <= rr) ? s.fbuf[warp][i] * expf(s.prefix[rr] - s.prefix[cc]) : 0.f;
                    s.p.store(rr, cc, v);
                }
            } else {
                for (int i = lane; i < 256; i += 32) {
                    s.p.store(r + (i >> 4), c + (i & 15), 0.f);
                }
            }
        } else {
            const int ti = warp - 4;
            const int r = (ti >> 1) * 16;
            const int c = (ti & 1) * 16;

            wmma::fragment<wmma::accumulator, 16, 16, 16, float> ks;
            wmma::fill_fragment(ks, 0.0f);
            product_v_acc<D, false, true>(ks, s.k, s.scratch.state, r, c);
            wmma::store_matrix_sync(s.fbuf[warp], ks, 16, wmma::mem_row_major);
            for (int i = lane; i < 256; i += 32) {
                const int t = r + (i >> 4), v = c + (i & 15);
                const float decay = s.exp_p[t];
                const float vv = (t < valid) ? ggml_cuda_cast<float>(a.v[voff + (t0 + t) * a.sv2 + v]) : 0.f;
                s.delta.store(t, v, s.beta[t] * (vv - decay * s.fbuf[warp][i]));
            }

            wmma::fragment<wmma::accumulator, 16, 16, 16, float> qs;
            wmma::fill_fragment(qs, 0.0f);
            product_v_acc<D, false, true>(qs, s.q, s.scratch.state, r, c);
            wmma::store_matrix_sync(s.fbuf[warp], qs, 16, wmma::mem_row_major);
            for (int i = lane; i < 256; i += 32) {
                const int t = r + (i >> 4);
                s.fbuf[warp][i] *= s.exp_p[t];
            }
        }
        __syncthreads();

        for (int row = warp; row < C; row += 8) {
            float xv = (lane == row) ? 1.f : (lane < row ? -s.lower[row * C + lane] : 0.f);
            for (int pivot = row - 1; pivot > 0; --pivot) {
                const float xp = ggml_cuda_shfl(xv, pivot, 32);
                if (lane < pivot) {
                    xv -= xp * s.lower[pivot * C + lane];
                }
            }
            s.inverse.store(row, lane, xv);
        }
        __syncthreads();

        // 4 warps compute solved = inverse * delta (32x32 = 4 tiles)
        if (warp < 4) {
            const int r = (warp >> 1) * 16;
            const int c = (warp & 1) * 16;
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> xs;
            wmma::fill_fragment(xs, 0.0f);
            product_v_acc<C, false, true>(xs, s.inverse, s.delta, r, c);
            wmma::store_matrix_sync(s.fbuf[warp], xs, 16, wmma::mem_row_major);
            for (int i = lane; i < 256; i += 32) {
                const int t = r + (i >> 4), v = c + (i & 15);
                const float val = s.fbuf[warp][i];
                s.scratch.solved.store(t, v, val);
                s.delta.store(t, v, (t < valid) ? val * s.exp_tail[t] : 0.f);
            }
        }
        __syncthreads();

        // Warps 4..7 reload base_out from s.fbuf[warp] and accumulate P * solved.
        if (warp >= 4) {
            const int ti = warp - 4;
            const int r = (ti >> 1) * 16;
            const int c = (ti & 1) * 16;
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> base_out_frag;
            wmma::load_matrix_sync(base_out_frag, s.fbuf[warp], 16, wmma::mem_row_major);
            product_v_acc<C, false, true>(base_out_frag, s.p, s.scratch.solved, r, c);
            wmma::store_matrix_sync(s.fbuf[warp], base_out_frag, 16, wmma::mem_row_major);
            for (int i = lane; i < 256; i += 32) {
                const int t = r + (i >> 4), v = c + (i & 15);
                if (t < valid) {
                    out[(t0 + t) * a.H * D + v] = s.fbuf[warp][i];
                }
            }
        }

        const float decay = s.exp_p[valid - 1];
        #pragma unroll
        for (int j = 0; j < PER_WARP; ++j) {
            const int ti = warp + j * 8;
            const int r = (ti >> 1) * 16;
            const int c = (ti & 1) * 16;
            #pragma unroll
            for (int i = 0; i < state_frag[j].num_elements; ++i) {
                state_frag[j].x[i] *= decay;
            }
            product_v_acc<C, true, true>(state_frag[j], s.k, s.delta, r, c);
        }
        __syncthreads();
    }

    #pragma unroll
    for (int j = 0; j < PER_WARP; ++j) {
        const int ti = warp + j * 8;
        const int r = (ti >> 1) * 16;
        const int c = (ti & 1) * 16;
        wmma::store_matrix_sync(a.state_out + soff + (int64_t) (v0 + c) * D + r, state_frag[j], D, wmma::mem_col_major);
    }
#else
    GGML_UNUSED_VARS(a);
    NO_DEVICE_CODE;
#endif
}

template <int C, int V>
static bool init_volta(int device) {
    static std::once_flag once[GGML_CUDA_MAX_DEVICES];
    static bool           available[GGML_CUDA_MAX_DEVICES] = {};
    std::call_once(once[device], [device] {
        ggml_cuda_set_device(device);
        if (sizeof(shared_volta<C, V>) > ggml_cuda_info().devices[device].smpbo) {
            return;
        }
        const auto status = cudaFuncSetAttribute((const void *) gdn_single_volta<float, C, V>,
                                                 cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(shared_volta<C, V>));
        available[device] = status == cudaSuccess;
        if (status != cudaSuccess) {
            (void) cudaGetLastError();
        }
    });
    return available[device];
}

enum class gdn_path {
    ar,
    slice32_one_block,
    slice32_two_blocks,
    slice64,
    whole_head,
    volta_slice16
};

template <typename T>
static gdn_path select_gdn_mma_path(int device, const ggml_cuda_gdn_mma_args<T> & a) {
    GGML_ASSERT(device >= 0 && device < GGML_CUDA_MAX_DEVICES);
    if (!a.eligible || a.H_k != 16 || (a.H != 16 && a.H != 32 && a.H != 48 && a.H != 64) || a.n_tokens < 64 ||
        a.n_tokens > INT64_MAX - 32 || a.rq3 <= 0 || a.n_seqs <= 0 || a.n_seqs > INT_MAX / (a.H * 4)) {
        return gdn_path::ar;
    }
    const auto & info = ggml_cuda_info().devices[device];
#ifdef GGML_USE_HIP
    if (GGML_CUDA_CC_IS_RDNA3_5(info.cc)) {
        if (a.n_tokens < 2048) {
            return gdn_path::ar;
        }
        return init<T, 16, 64>(device) ? gdn_path::slice64 : gdn_path::ar;
    }
    if (GGML_CUDA_CC_IS_CDNA(info.cc)) {
        if (!amd_mfma_available(info.cc)) {
            return gdn_path::ar;
        }
        const int64_t blocks            = a.H * a.n_seqs * 2;
        const int64_t blocks_nwaves     = (blocks + info.nsm - 1) / info.nsm;
        const int64_t blocks_efficiency = 100 * blocks / (info.nsm * blocks_nwaves);
        if (blocks_nwaves > 1 && blocks_efficiency < 60) {
            return gdn_path::ar;
        }
        return init<T, 16, 64>(device) ? gdn_path::slice64 : gdn_path::ar;
    }
    return gdn_path::ar;
#elif defined(GGML_USE_MUSA)
    GGML_UNUSED_VARS(info);
    return gdn_path::ar;
#else
    // Enable only architectures benchmarked for this schedule. MMA support alone does not imply a speedup.
    if (volta_mma_available(info.cc)) {
        static const bool volta_gdn_enabled = [] {
            const char * e = getenv("GGML_CUDA_VOLTA_GDN_WMMA");
            return e == nullptr || atoi(e) != 0;
        }();
        if (!volta_gdn_enabled) {
            return gdn_path::ar;
        }
        return init_volta<32, 32>(device) ? gdn_path::volta_slice16 : gdn_path::ar;
    }
    if (!ampere_mma_available(info.cc) ||
        (info.cc != GGML_CUDA_CC_AMPERE_GA10X && info.cc != GGML_CUDA_CC_ADA_LOVELACE &&
         info.cc != GGML_CUDA_CC_BLACKWELL && info.cc != GGML_CUDA_CC_GB10)) {
        return gdn_path::ar;
    }
    // Value splitting pays off when whole heads leave at least half the SMs idle.
    if (a.H * a.n_seqs * 2 <= info.nsm) {
        // A grid that already fits in one wave benefits from a larger register budget.
        if (a.H * a.n_seqs * 4 <= info.nsm) {
            return init<T, 16, 32, 1>(device) ? gdn_path::slice32_one_block : gdn_path::ar;
        }
        return init<T, 16, 32, 2>(device) ? gdn_path::slice32_two_blocks : gdn_path::ar;
    }
    return init<T, 16, 128>(device) ? gdn_path::whole_head : gdn_path::ar;
#endif // GGML_USE_HIP
}
}  // namespace
using namespace ggml_cuda_gated_delta_net_mma;

template <typename T>
bool ggml_cuda_gdn_mma_supported(int device, const ggml_cuda_gdn_mma_args<T> & a) {
    return a.state_out && select_gdn_mma_path(device, a) != gdn_path::ar;
}

template <typename T>
bool ggml_cuda_gdn_mma_launch(int device, const ggml_cuda_gdn_mma_args<T> & a, cudaStream_t stream) {
    if (!a.state_out) {
        return false;
    }
    const auto path = select_gdn_mma_path(device, a);
    if (path == gdn_path::ar) {
        return false;
    }
#ifdef GGML_USE_HIP
    const int warp_size = ggml_cuda_info().devices[device].warp_size;
    gdn_single<T, 16, 64><<<a.H * a.n_seqs * 2, dim3(warp_size, 256 / warp_size), sizeof(shared<16, 64>), stream>>>(a);
#else
    if (path == gdn_path::volta_slice16) {
        gdn_single_volta<T, 32, 32><<<a.H * a.n_seqs * (D / 32), dim3(32, 8), sizeof(shared_volta<32, 32>), stream>>>(a);
    } else if (path == gdn_path::slice32_two_blocks) {
        gdn_single<T, 16, 32, 2><<<a.H * a.n_seqs * 4, dim3(32, 8), sizeof(shared<16, 32>), stream>>>(a);
    } else if (path == gdn_path::slice32_one_block) {
        gdn_single<T, 16, 32, 1><<<a.H * a.n_seqs * 4, dim3(32, 8), sizeof(shared<16, 32>), stream>>>(a);
    } else {
        gdn_single<T, 16, 128><<<a.H * a.n_seqs, dim3(32, 8), sizeof(shared<16, 128>), stream>>>(a);
    }
#endif // GGML_USE_HIP
    CUDA_CHECK(cudaGetLastError());
    return true;
}

template bool ggml_cuda_gdn_mma_supported<float>(int, const ggml_cuda_gdn_mma_args<float> &);
template bool ggml_cuda_gdn_mma_supported<nv_bfloat16>(int, const ggml_cuda_gdn_mma_args<nv_bfloat16> &);
template bool ggml_cuda_gdn_mma_launch<float>(int, const ggml_cuda_gdn_mma_args<float> &, cudaStream_t);
template bool ggml_cuda_gdn_mma_launch<nv_bfloat16>(int, const ggml_cuda_gdn_mma_args<nv_bfloat16> &, cudaStream_t);
