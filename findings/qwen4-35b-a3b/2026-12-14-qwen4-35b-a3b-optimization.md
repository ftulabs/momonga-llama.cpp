# Qwen4 35B A3B (`qwen4exp`) Optimization on Jetson AGX Xavier (`sm_72`)

**Date:** 2026-12-14
**Architecture:** `qwen4exp` (30 Gated DeltaNet + 10 QSA sparse attention + 1 NextN MTP `blk.40`, 256 experts / 8 active, 248,320 vocab, 14.08 GB lazy PLE table `per_layer_token_embd.weight`)
**Model & Attachments (all verified active together):**
- Main model: `/mnt/ssd/models/recompute-20261205/gguf/Qwen4-35B-A3B-Uncensored-AD-Q4_K_M.gguf` (38.54 GB)
- LoRA repair adapter: `/mnt/ssd/models/Qwen4-35B-A3B-Uncensored-Repair-LoRA.gguf` (`output.weight.lora_a` `(2048,8)` F16 + `output.weight.lora_b` `(8,248320)` F16, alpha 8.0)
- Vision projector: `/mnt/ssd/models/mmproj-Qwen4-35B-A3B-F16.gguf` (899 MB, `qwen3vl_merger`)
**Hardware:** Jetson AGX Xavier, Volta `sm_72`, CUDA 11.4, 30,991 MiB unified LPDDR4x (~110 GB/s DRAM ceiling, 8-core Carmel ARM64)
**Turnkey Runner:** [`runbest/run-qwen4-35b-a3b.sh`](../../runbest/run-qwen4-35b-a3b.sh)

---

## 1. Headline Summary (Before vs After)

| Metric | Baseline (unmodified fork) | Final Verified (`run-qwen4-35b-a3b.sh`) | Delta |
|---|---|---|---|
| Decode `NPRED=400`, `temp=0.0` (5 reps, `prompt2.txt`) | 18.57 tok/s | **21.73 tok/s** (21.76 warm median) | **+17.0%** |
| Decode `NPRED=400`, `temp=0.25` (5 reps, `prompt2.txt`) | 18.51 tok/s | **21.25 tok/s** (`21.52` on `q81id` earlier; `21.11` prior `f16`) | **+14.8%** |
| Long-context decode (~12-13k ctx, `temp=0.25`) | ~17.85 tok/s (after QSA FA) | **20.43 tok/s** (at 12,918 tokens, 0 reallocs) | **+14.5%** |
| Optional Coding MTP (`MTP=1`, `n-max 2, p-min 0.50`, `code8k` `temp=0.25`) | 17.75 tok/s (`n-max 6 p-min 0.5`) | **25.71 - 26.34 tok/s** w/ `draft-vocab-32k.json` (`27.20` peak; acc `0.890-0.901`) | **+44.8% - +48.4%** vs MTP baseline |
| Prefill `pp2k` (`2,385` tok, `cache_prompt=false`) | 275.68 tok/s (`248.8` QSA FA) | **374.2 tok/s** (`6,381 ms` TTFT) | **+50.4%** vs QSA |
| Prefill `pp9.5k` (`9,563` tok, `cache_prompt=false`) | 276.37 tok/s (`221.1` QSA FA) | **391.3 tok/s** (`391.6` rep3, `24,461 ms` TTFT) | **+77.0%** vs QSA |
| Prefill `pp13.7k` (`13,739` tok, `cache_prompt=false`) | ~259.77 tok/s (`12.9k`) | **389.7 tok/s** (`35,275 ms` TTFT, flat curve) | **+50.0%** |
| Cold first-prompt stall (`WARMUP=0`, `cuBLAS` lazy init) | +5.16s to +5.41s (`cudaFree`) | **~0.22s** (`cublasCreate` moved to backend init) | **-5.2 s cold TTFT** |
| Lazy PLE mode (`--lazy-mode auto` default) | Fails without `--lazy-mode on` | **Auto-enabled via CPU `mmap_support`** | Clean UX |
| Multimodal Vision (`mmproj` + LoRA, `/v1/chat/completions`, `temp=0.25`) | Tested | **Verified live** (`matmul.png`: `2,116` tok in `17.18s`, `20.73 tok/s`) | Exact |

---

## 2. Implemented Changes & Root-Cause Evidence

### 2.1. Auto Lazy-Loading on iGPU (`src/llama-model.cpp`)
- **Problem:** `Qwen4-35B-A3B` stores `per_layer_token_embd.weight` (`14.08 GB`, `Q5_0`, `TENSOR_READ_LAZY`), totaling `38.54 GB` on a `30.99 GB` board. Under `--lazy-mode auto`, `llama-model.cpp:1905-1915` only checked `dev->caps.mmap_support` on model GPU devices (false on CUDA), forcing users to pass `--lazy-mode on`.
- **Fix:** Check `cpu_dev` (`GGML_BACKEND_DEVICE_TYPE_CPU`) `props.caps.mmap_support` when selecting `LLAMA_LAZY_MODE_AUTO`, enabling automatic CPU-mmap streaming for lazy tensors on unified memory.

### 2.2. BF16 Direct Depthwise Conv for PLE (`ggml/src/ggml-cuda/conv2d-dw.cu`, `ggml-cuda.cu`)
- **Problem:** PLE dilated 1D causal convolutions fall back unless `GGML_TYPE_BF16` direct depthwise conv is supported, printing `resolve_fused_ops` warnings.
- **Fix:** Parameterized `conv2d_dw_launch<Layout>` to support `nv_bfloat16` (`GGML_TYPE_BF16`) alongside `F32`/`F16` and allowed `src[0]->type == GGML_TYPE_BF16` in `ggml_cuda_supports_op`. Zero `resolve_fused_ops` warnings remain.

### 2.3. QSA Sparse `kv_rows` FlashAttention on Volta (`fattn.cu`, `fattn-tile.cuh`, `fattn-mma-f16.cuh`)
- **Problem:** Qwen4 QSA layers pass `sel_rows` (`dst->src[5]`) to `GGML_OP_FLASH_ATTN_EXT`, which was disabled on Volta `sm_72`, causing prefill to fall back/degrade at long contexts (`405.9 -> 276.4 tok/s`).
- **Fix:** Enabled `volta_mma_available(cc)` for `kv_rows` in `fattn.cu` (`vec_rows` when `<= 2` cols, `BEST_FATTN_KERNEL_TILE` for `<= 16`, `BEST_FATTN_KERNEL_MMA_F16` for `>= 32`), added `bool use_kv_rows` indirection to `fattn-tile.cuh` and `fattn-mma-f16.cuh`, and added `ggml_cuda_fattn_mma_get_dense_kernel` helper for CUDA 11.4 compatibility (`shared_memory_limit_raised` per specialization, avoiding `NaN`/`INT_MAX` crash at 12k tokens).
- **Measured:** Prefill stays flat through 12.9k tokens (`259.1 -> 259.8` -> later `311.6 tok/s` with subsequent passes), and 12k decode ran coherently at `17.85 tok/s` (later `20.43 tok/s`).

### 2.4. Coalesced Small-K MMVF for Repair LoRA (`ggml/src/ggml-cuda/mmvf.cu`)
- **Problem:** `Repair-LoRA` attaches `output.weight.lora_b` (`K=8, N=248320`, F16), which ran through `mul_mat_vec_f` (`block_size=256`) with 124/256 warp lanes idle per `K=8` row -> **`2.05 ms/pass`** (~3.3% of decode).
- **Fix:** Added `mul_mat_vec_f_small_k` (1 thread per row, shared `ys` cache, 128-bit `int4` coalesced loads when `!has_ids && !has_fusion && ncols <= 32 && nrows >= 256` for 16B-aligned `half` rows, `ncols_dst=1..8`).
- **Measured:** `output.weight.lora_b` dropped from `2.05 ms/pass` to **`<0.1 ms/pass`** (disappeared from top-40 `nsys` kernels); decode jumped `18.57 -> 19.29 tok/s` (`T=0`) and `18.51 -> 19.24 tok/s` (`T=0.25`).

### 2.5. Volta MoE Unfusion + Selective `halve_iters` MMVQ (`fusion.cu`, `mmvq.cu`)
- **Problem:** Fused `up+gate` MMVQ on Volta `sm_72` for `Q4_K`/`Q5_K`/`Q6_K` hurt occupancy and shared/register limits (`83 us` vs `55 us` on `Q4_K`, `105 us` vs `69 us` on `Q5_K`), and wide `nwarps` MMVQ slowed `Q5_K`/`Q6_K` MoE down projections (`122 -> 74.5 us` with `halve_iters`) and `Q8_0` intermediate dense projections (`N=2048..8192`).
- **Fix:** Unfused `Q4_K`/`Q5_K`/`Q6_K` on Volta for `MUL_MAT` and `MUL_MAT_ID` in `fusion.cu:171-178`; implemented `volta_should_halve()` in `mmvq.cu:1400-1411` (`Q4_K`, `Q5_K`, `Q6_K` when `blocks_per_row_x < cover_q6k`, and `Q8_0` when `(nrows_x > 512 && nrows_x < 65536) || has_fusion` -- keeping `N=260` `hc_*_down_inject` and `N=248320` `output.weight` on `small_k`).
- **Measured:** Decode jumped from `19.29 / 19.24 tok/s` -> **`21.59 / 21.28 tok/s`** (+16.3% / +15.0% cumulative!). Note: standalone `opbench` had suggested `Q8_0` `HALVE=1` lost slightly at `N=260`/`248320`, while end-to-end `llama-server` proved selective `Q8_0` `512 < N < 65536` saves `-1.38 ms/pass`, beating both blanket `SMALLK` (`21.00`) and blanket `HALVE` (`21.38`).

### 2.6. Coalesced Tiled Transpose `concat_non_cont` (`ggml/src/ggml-cuda/concat.cu`)
- **Root Cause (`nsys` prefill profile):** `concat_non_cont<unsigned int, 0>` (`grid=(8192,1,1), block=(256,1,1)`) consumed **`3,480.86 ms` (`15.18%` of all prefill GPU time, `28.07 ms/call`)**. In `qwen4exp.cpp` `build_conv_state_at` (both 30 GDN layers and PLE dilated conv), `ggml_concat(ctx0, state, ggml_transpose(ctx0, x), 0)` had `src1->nb[0] = 32768`, `nb[1] = 4`, so `concat_non_cont`'s inner `i0` thread loop read `src1` at 32 KB stride per warp thread (1/32 cache-line efficiency).
- **Fix:** Added `concat_dim0_try_fast_transpose<T>` dispatching `concat_copy_slice_cont0` for contiguous dim-0 slices and a 32x32 shared-memory padded transpose tile (`concat_copy_slice_transpose_01`) for dim-1 contiguous (`nb[1] == sizeof(T)`) slices, achieving 100% coalesced reads along `i1` and 100% coalesced writes along `i0`.
- **Measured:** `prefill.sh` (`cache_prompt=false`, `n_predict=1`) jumped **`259.08 -> 286.60 tok/s`** at 2,385 tokens and **`259.08 -> 290.60 tok/s` (+12.2%)** at 9,563 tokens (`-3.3 s` predicted, `-2.6 s` measured at 9.5k).

### 2.7. Volta FP16 Tensor Core WMMA MoE (`mmq-volta-wmma.cuh`, `mmid-volta.cuh`, `mmid.cu`, `ggml-cuda.cu`)
- **Root Cause (`nsys` + `ncu`):** `mul_mat_q` (`Q4_K`/`Q5_K`/`Q6_K`) accounted for **`8,886 ms` (`38.75%`)** of prefill GPU time because Volta `sm_72` uses CUDA-core `dp4a` (~2.8 TOPS peak, `ncu` showed 70.06% SM throughput, `9.03B` integer insts, `430 MB` DRAM sectors on `Q4_K[2048x512x256moe]`). Meanwhile Volta FP16 Tensor Cores (`nvcuda::wmma`) offer ~11-14 TFLOPS.
- **Implementation:** Reused `ggml_cuda_launch_mm_ids_helper` (CUDA Graph safe, zero CPU sync), pre-converted `src1` `F32 -> F16` once per op (`wmma_f32_to_f16_rows`), and built `mul_mat_id_volta_wmma_kernel` (`BN=64, J_TOK=64, BK=64`, `union` 18.4 KB shared memory, `grid=(N/64, ntj)` for L2 `src1` sharing, `0x6400` FP16 nibble bias unpacking with `__hfma2`).
- **`opbench` Microbenchmark & Narrowing (`OPBENCH_FILL=1 OPBENCH_SUM=1`, parity <= 0.04% sum diff):**
  - `tok=2048, K=2048, N=512, Q4_K`: `21.402 -> 17.490 ms` (**-18.3%**, `sum -26077.69 vs -26088.81`)
  - `tok=2048, K=2048, N=512, Q5_K`: `22.746 -> 19.003 ms` (**-16.5%**, `sum -26404.96 vs -26430.42`)
  - `tok=2048, K=512, N=2048, Q5_K`: `25.141 -> 21.704 ms` (**-13.7%**, `sum +28804.11 vs +28880.62`)
  - `tok=2048, Q6_K`: `25.024 -> 25.088 ms` (**tie -> excluded, stays on MMQ**)
  - `tok=2048, Q8_0`: `20.141 -> 21.157 ms` (**loss -> excluded, stays on MMQ**)
  - `tok=256/512/910` (`J=32`): `4.99->9.03 ms`, `6.57->9.17 ms`, `10.64->11.18 ms` (**loss -> excluded, `avg_cols >= 48` only**)
- **Measured E2E:** All-types WMMA (`v1`) reached `293.15` (2k) / `308.91 tok/s` (9.5k); narrowed strictly to `Q4_K`/`Q5_K` at `avg_cols >= 48` (`v2`) reached **`313.97 tok/s`** at 2,385 tokens and **`319.06 tok/s`** at 9,563 tokens (**+23.1% vs QSA baseline!**). Tunable escape hatch: `GGML_CUDA_VOLTA_WMMA_MOE=0` disables it cleanly.

### 2.8. Eager `cuBLAS` Handle Init (`ggml/src/ggml-cuda/ggml-cuda.cu`)
- **Root Cause (`nsys` runtime trace):** Even with `WARMUP=0` or 1-token warmup, the first prefill request with `>= 64` tokens hit `ctx.cublas_handle()` lazily (`cuGetProcAddress` x200 -> `cuInit` -> `cudaFree(1817.94 ms) + cudaFree(3591.62 ms) = 5.41 s`), adding ~5.16s to first-prompt TTFT. (`LLAMA_SCHED_PER_SIZE=1` was tested first and rejected as the cause: rep1 stayed `12,880 ms` vs `8,130 ms` rep2.)
- **Fix:** Call `ctx->cublas_handle();` inside `ggml_backend_cuda_init(device)` before model weights fragment unified memory.
- **Measured (`WARMUP=0`):** Cold `rep1 len~512` TTFT dropped from ~7.5s -> **`2,537 ms`** (+219 ms over warm rep2 `2,318 ms`); `rep1 len~2048` dropped `12,880-13,303 ms -> 7,955 ms` (`-5.3 s`).

### 2.9. Host Threading, `--poll`, KV Cache, and MTP vs Plain Strategy
- **Threads & `--poll` (`A-B-B-A` with A/A noise floor check on `plain` `NPRED=400`, `prompt2.txt`):**
  - `t=2, tb=2, poll=0` (pos 1): median `21.31` (`20.85, 21.35, 21.31`), `pp2k = 315.81`
  - `t=2, tb=2, poll=0` (pos 6): median `21.40` (`21.01, 21.40, 21.53`), `pp2k = 313.84` (A/A noise floor = **0.42%**)
  - **`t=4, tb=4, poll=50`** (pos 2): median **`21.64`** (`21.22, 21.73, 21.64`, **+1.33%** > floor), `pp2k = 316.86` -> **Adopted**
  - `t=6, tb=6, poll=50` (pos 3): median `21.61` (`21.20, 21.61, 21.68`), `pp2k = 316.57` (no gain over `-t 4`)
  - `t=4, tb=4, poll=0` (pos 4): median `21.45` (`21.03, 21.48, 21.45`), `pp2k = 317.04`
  - `t=2, tb=2, poll=50` (pos 5): median `21.44` (`20.98, 21.44, 21.55`), `pp2k = 307.32`
- **KV Cache (`-ctk`/`-ctv` at `-c 16384`, `temp=0.25`):** `f16` (`21.52 tok/s`, `pp2k 308.76`) > `q8_0` (`21.30 tok/s`, `pp2k 303.40`) > `q4_0` (`21.16 tok/s`, `pp2k 295.70`). Because `qwen4exp` only allocates KV for 10 QSA layers, `-ctk f16 -ctv f16` fits `-c 16384` easily; `q8_0` remains clean for `-c 32768+`.
- **MTP (`draft-mtp`) vs Plain (`-ub 2048 -b 2048`):**
  Unlike Cyber-Tiel, Qwen4 has **no decode cliff at `-ub 2048`** (`24.8-25.6 tok/s` code vs `108.6` prefill at `-ub 32` -> `-ub 32` is obsolete here). However, MTP still adds `+1.68s` (`255.6 vs 311.3 tok/s`) on 2k prefill and drops prose below/near plain (`18.5-22.4` variable) while winning decisively on code:
  - `plain` (`--spec-type none`, default): `21.37` (`T=0`), `21.11` (`T=0.25`), `306-319 tok/s` prefill.
  - `mtp-ub2048-fulln2` (`-n-max 2 -p-min 0.40`, `MTP=1`): `24.81 / 25.34 tok/s` code (`acc 0.821-0.828`, `len 2.51-2.55`), `19.01 / 22.44` prose, `255.6 tok/s` prefill. With `--spec-draft-vocab /mnt/ssd/models/draft-vocab-32k.json` (verified `0` diff across all `248,320` tokens between Qwen4 and Cyber-Tiel) and memory-safe `-ub 1024 -b 1024 -ctk q8_0 -ctv q8_0` (needed when `blk.40` + `mmproj` F16 co-reside within `30.99 GiB`), **`n-max 2, p-min 0.50`** outperformed `0.35/0.40/0.45/0.55` and `n-max 3/4`: **`25.71 tok/s`** 5-rep median (`26.34` 3-rep median, `27.20` peak; `acc 0.890-0.901`) on `prompt-8k.txt` (`T=0.25`) and **`21.04 - 21.34 tok/s`** (`acc 0.692-0.712`, matching plain) on `prompt2.txt` prose (`T=0.25`). Earlier `d2-p0.40` without LoRA (`LORA=none`) read `0.782` code / `0.525` prose (`26.38 / 19.92 tok/s`), proving prose acceptance variance is intrinsic to `AD-Q4_K_M` `blk.40` + `T=0.25`, not caused by `Repair-LoRA`.
  - Negative MTP configs: `d3-p0.35` (`24.42` code / `19.21` prose), `d3-p0.40` (`24.38` code / `19.62` prose), `d3-p0.45` (`24.93` code / `20.27` prose), `d2-p0.55` (`25.55` code / `20.64` prose), `full n-max 3 p-min 0.45` (`17.68/18.01` prose, `23.86` code), `dv48k` (`18.36/20.59` prose, `234.4` prefill), `dv32k -ub 32` (`108.6 tok/s` prefill), and `MTP=1` + `f16` KV + `-ub 2048` + `mmproj` (OOMs by `~858 MiB` when `blk.40` co-loads).

### 2.10. Second Optimization Pass: `dsv4-hc` `vec4`, WMMA v3 + Per-Type Threshold, Volta GDN WMMA, `MUL_MAT_ID` `q8_1` Cache, 2D Tiled `concat`, and `moe_weighted_reduction` `vec4`
- **`dsv4-hc.cu` (`vec4` 1-pass HC Pre/Post):** `dsv4_hc_pre_vec4_f32` (`112.4 GB/s`) and `dsv4_hc_post_hc4_vec4_f32` (`108.4 GB/s`) read `residual` and `x` once per `float4` instead of 4x scalar. Prefill rose `306.09 -> 315.8 tok/s` (`pp2k`) and `311.86 -> 318.1 tok/s` (`pp9.5k`); decode nudged `21.37 -> 21.47 tok/s`.
- **Volta WMMA MoE v3 & Per-Type Thresholds (`mmq-volta-wmma.cuh`):** Widened tile to `BN_OUT=128, J_TOK=64` with `__launch_bounds__(256, 2)`, `uint4` 16-byte global header+qs loads, register prefetch overlapping `wmma::mma_sync`, and fixed `Q6_K` `2*is_hi`. `opbench` (`OPBENCH_FILL=1 OPBENCH_SUM=1`, `tok=2048`): `Q4_K 2048x512` `17.956 -> 13.547 ms` (`-24.6%`, `ncu` `17.01 -> 12.58 ms`, smem bank conflicts `-62.7%`, tensor active `26.58% -> 35.96%`, exact hash `74672903`); `Q5_K 2048x512` `19.413 -> 15.281 ms` (`-21.3%`, hash `0636ec66`); `Q5_K 512x2048` `21.955 -> 17.875 ms` (`-18.6%`, hash `3738ee05`). Crossover sweep lowered thresholds from `48` to `avg_cols >= 24` (`Q4_K`, `-21.0%` at `tok=768`, `-33.4%` at `tok=1024`) and `avg_cols >= 32` (`Q5_K`, `-11.5%` to `-26.7%` at `tok=1024`). Rejected `(256, 3)` (`27.064 ms`, register spill) and `Q6_K` WMMA (`26.719 vs 25.269 ms`). E2E prefill rose `315.8 -> 339.6 tok/s` (`pp2k`) and `318.1 -> 344.7 tok/s` (`pp9.5k`).
- **Volta FP16 GDN Chunked MMA (`gated-delta-net-mma.cu`):** Implemented `gdn_single_volta<32, 32>` single-pass FP16 `wmma` with FP32 `state_frag`, `2 CTAs/SM` (`GGML_CUDA_VOLTA_GDN_WMMA=0/1`). Rejected `hi+lo` 3-MMA (`20.556-24.112 ms` vs `16.415 ms` scalar). Single-FP16 runs `16.415 -> 9.457 ms` (**1.74x** faster), standalone `T=2044` parity `attn_out max_abs=7.6e-6 rel_max=0.00058`, `state max_abs=5.4e-5 rel_max=0.00039`, `llama-perplexity` (`prompt-32k.txt --chunks 8 -ub 512`) `1.9502 +/- 0.07537` vs scalar `1.9460 +/- 0.07522` (`+0.21%`, within noise). E2E prefill jumped `339.6 -> 365.7 tok/s` (`pp2k`) and `344.7 -> 370.9 tok/s` (`pp9.5k`).
- **`MUL_MAT_ID` `src1` `Q8_1` Cache (`ggml-cuda.cu`):** Factored `ggml_cuda_get_or_quantize_q8_1` and enabled `tls_src1_conv_cache` on `MUL_MAT_ID`, removing 40 redundant `quantize_q8_1` launches per pass (`pp9.5k -> 372.1 tok/s`, decode `21.52-21.57 tok/s`).
- **2D Super-Tiled `concat_copy_slice_transpose_01` & `float4` `moe_weighted_reduction` (`concat.cu`, `moe-weighted-reduction.cu`):** Post-GDN `nsys` showed `concat_copy_slice_transpose_01` (`grid=(64,256,1)`, `49 KB`-strided `src` x `8 KB`-strided `dst`) stalled at `7.02 ms/call` (`221 ms` across 31 calls = `19 GB/s`) due to TLB/row-span thrashing, while `moe_weighted_reduction<float>` (`91.65 ms`, `2.20 ms/call`) used scalar loads. Adding `gx=min(4,nx), gy=min(8,ny)` 2D super-tile ordering in `concat.cu` and `moe_weighted_reduction_f32_vec4` (`1.644 -> 1.345 ms` standalone `112 GB/s`, `0.00e+00` diff) lifted `pp9.5k` to `383.3 tok/s` (`-ub 1536` tested slower at `357.5 / 373.4 tok/s`).

---

## 3. Comprehensive Verification & ServerBench

- **Final `plain` (`MTP=0`) verification** (`-c 16384 -ub 2048 -b 2048 -t 4 -tb 4 --poll 50 -ctk f16 -ctv f16 -fa on --spec-type none`, LoRA + mmproj attached):
  - Decode `NPRED=400`, `temp=0.0` (5 reps, `prompt2.txt`): `21.27, 21.81, 21.67, 21.73, 21.79` -> **21.73 tok/s** median (`21.76` warm median, coherent).
  - Decode `NPRED=400`, `temp=0.25` (5 reps, `prompt2.txt`): `21.15, 21.32, 21.25, 21.18, 21.26` -> **21.25 tok/s** median (coherent).
  - Prefill (`cache_prompt=false`, warm mean of reps 2-3): `590` tok = **285.7 tok/s** (`2,070 ms` TTFT); `2,385` tok = **374.2 tok/s** (`6,381 ms` TTFT); `9,563` tok = **391.3 tok/s** (`391.6` rep3, `24,461 ms` TTFT); `13,739` tok = **389.7 tok/s** (`35,275 ms` TTFT).
  - Long-context decode (`12,918` tok, `200` pred, `temp=0.25`, earlier pass): **20.43 tok/s** (`0` graph reallocs).
  - Live multimodal vision (`/v1/chat/completions`, `media/matmul.png`, `temp=0.25`): `2,116` prompt+image tokens (`17,184.5 ms`), `355` tokens generated at **20.73 tok/s** with accurate row-/column-major diagram summary.
- **Final `MTP=1` Coding Verification** (`run-qwen4-35b-a3b.sh`, `-c 16384 -ub 1024 -b 1024 -ctk q8_0 -ctv q8_0 --spec-draft-n-max 2 --spec-draft-p-min 0.50 --spec-draft-vocab /mnt/ssd/models/draft-vocab-32k.json`, LoRA + mmproj attached, `temp=0.25`, `NPRED=400`, 5 reps):
  - `code8k` (`prompt-8k.txt`): `24.50, 25.57, 26.04, 25.71, 27.20` -> **25.71 tok/s** median, **0.890** median acceptance (`26.34 tok/s` / `0.901` acc in 3-rep sweep).
  - `prose` (`prompt2.txt`): `20.19, 21.04, 20.42, 21.25, 26.94` -> **21.04 tok/s** median, **0.712** median acceptance (matches plain decode without regression).
- **ServerBench (`bench/serverbench_eval.py`, `serverbench_coding_sessions.json`, `sudo tegrastats`):**
  - Duration `73.05 s`, `14,129` gross tokens (**193.42 gross tok/s**), Mean Power **35.42 W**, Total Energy **2,553.00 J** (**5.53 gross tok/J**), `p90 TTFT 27.845 s`, `p90 TPOT 53.22 ms` (`0%` attainment against Cyber-Tiel's 45 ms TPOT / 6 s TTFT bars).

---

## 4. Hardware Ceiling Audit (`50 tok/s` Gen & `1000 tok/s` Prefill Gap Analysis)

Under verified `MAXN` clocks (`GPU 1,377 MHz`, `EMC 2,133 MHz FreqOverride=1`, `CPU 2,265.6 MHz`), `nsys` traces (`eba89ca7`) and GGUF weight measurements explain why neither `50 tok/s` decode (`T=0.25`) nor `1,000 tok/s` exact prefill can be reached locally on Xavier without off-device retraining + lossy compression/pruning:

1. **Decode DRAM Wall (`3.181 GB` active/token vs `110 GB/s` LPDDR4x):**
   - Active weight bytes per 1-token target pass total **`3,180.99 MB` (`3.181 GB`)**: `1,878.67 MB` `Q8_0` dense GDN/QSA + `90.92 MB` F32 + `26.28 MB` BF16 + `540.34 MB` `Q8_0` `output.weight` + `640.29 MB` active MoE (`8/256` of `20,489 MB` `Q4_K`/`Q5_K`/`Q6_K`) + `4.49 MB` norms. Even at **100%** of Xavier's `110 GB/s` sequential DRAM ceiling, single-pass non-speculative decode cannot exceed **`34.6 tok/s`**.
   - In `nsys` (`16` decode tokens = `792.2 ms` GPU = `49.5 ms/tok`): `mul_mat_vec_q` takes `558.9 ms` (`70.5%`), led by `Q8_0` (`439.4 ms`, `2.42 GB` read at **`88.1 GB/s`** = **80% of physical DRAM ceiling**), `mul_mat_vec_f` `26.7 ms`, `gated_delta_net_cuda` `25.8 ms`, `quantize_q8_1` `24.3 ms`, and `flash_attn_tile` `13.8 ms`.
   - Reaching `50 tok/s` at `T=0.25` requires BOTH shrinking trunk bytes (`Q8_0 -> Q4_K`/`Q5_K`, `exps -> Q4_K`/`IQ4_XS`) **and** retraining the `915 MB` `blk.40` MTP head against those requantized activations (like Cyber-Tiel's `0.975` greedy `n-max 6`, which even with 26% lighter dense weights, no PLE, and no HC still maxed at `43.97 tok/s` overall / `47.5-48.4` `tg_3s` at `T=0.0`). On Xavier alone (`ml` T4 unavailable), requantizing the trunk collapses `blk.40` acceptance below `0.65`.

2. **Full-Sequence Prefill Compute Floor (`2,207` tokens in `7,763 ms` wall / `6,989 ms` GPU):**
   - `nsys` breakdown of `2,207`-token prefill (`-ub 2048 -b 2048`):
     - MoE: **`2,833.7 ms` (`36.5%`)** (`2,154.0 ms` WMMA `Q4_K`/`Q5_K` + `679.7 ms` MMQ `Q6_K` and `163`-tok tail).
     - Non-MoE compute + host: **`4,929 ms`** (`1,338 ms` dense `cuBLAS` FP16/FP32 GEMMs + `822 ms` `gated_delta_net_cuda` + `317 ms` `dsv4_hc_pre/post` + `236 ms` `flash_attn_ext_f16` + `181 ms` `concat_transpose_01` + `240 ms` `rms_norm`/`ssm_conv` + `~1,795 ms` elementwise/PLE/CPU gap).
   - Even if MoE took **0.00 ms**, the remaining non-MoE layers alone cap `2,207`-token prefill at **`~448 tok/s`** (over `2x` slower than the `<= 2.21 s` needed for `1,000 tok/s`). Only lossy token pruning (e.g., training a Layer-3 TokenGate adapter + LoRA off-device, absent for `qwen4exp`) can cross `1,000 tok/s` on long documents.

3. **Hardware Wall & Margin Summary:**
   - Single-pass `AD-Q4_K_M` (`3.181 GB` active reads vs `110 GB/s` DRAM) bounds plain decode near `~21-28 tok/s` and coding `MTP=1` (`25.7-27.5 tok/s`); reaching `35-50 tok/s` decode or `1,000 tok/s` prefill requires off-device weight/head/TokenGate retraining unavailable locally (`ml` T4 out of bounds). Meanwhile prefill jumped `221 -> 391.3 tok/s` (`9.5k`, `+77%`), right up against the Xavier compute/DRAM roof (`390 tok/s` flat through `13.7k`).
