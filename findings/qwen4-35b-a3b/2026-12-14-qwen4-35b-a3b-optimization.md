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
| Decode `NPRED=400`, `temp=0.0` (5 reps, `prompt2.txt`) | 18.57 tok/s | **21.37 tok/s** (peak 21.64-21.73 in flag A/B) | **+15.1%** |
| Decode `NPRED=400`, `temp=0.25` (5 reps, `prompt2.txt`) | 18.51 tok/s | **21.11 tok/s** (21.52 on `plain-f16` code/prose) | **+14.0%** |
| Long-context decode (~12-13k ctx, `temp=0.25`) | ~17.85 tok/s (after QSA FA) | **20.43 tok/s** (at 12,918 tokens, 0 reallocs) | **+14.5%** |
| Optional Coding MTP (`MTP=1`, `n-max 2, p-min 0.40`, code `temp=0.25`) | 17.75 tok/s (`n-max 6 p-min 0.5`) | **26.07 - 27.46 tok/s** w/ `draft-vocab-32k.json` (`24.81-25.34` full vocab; acc 0.805-0.828) | **+50%** vs MTP baseline |
| Prefill `pp2k` (`~2,387` tok, `cache_prompt=false`) | 275.68 tok/s (259.1 w/ QSA FA) | **306.09 - 316.86 tok/s** | **+18.1% - +22.3%** vs QSA |
| Prefill `pp9.5k` (`~9,571` tok, `cache_prompt=false`) | 276.37 tok/s (259.1 w/ QSA FA) | **311.86 - 319.06 tok/s** | **+20.4% - +23.1%** vs QSA |
| Prefill `pp12.9k` (`12,918` tok, `cache_prompt=false`) | ~259.77 tok/s | **311.64 tok/s** (flat curve) | **+20.0%** |
| Cold first-prompt stall (`WARMUP=0`, `cuBLAS` lazy init) | +5.16s to +5.41s (`cudaFree`) | **~0.22s** (`cublasCreate` moved to backend init) | **-5.2 s cold TTFT** |
| Lazy PLE mode (`--lazy-mode auto` default) | Fails without `--lazy-mode on` | **Auto-enabled via CPU `mmap_support`** | Clean UX |
| Multimodal Vision (`mmproj` + LoRA, `/v1/chat/completions`) | Tested | **Verified live** (`"A red circle on a blue background."`) | Exact |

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
  - `mtp-ub2048-fulln2` (`-n-max 2 -p-min 0.40`, `MTP=1`): `24.81 / 25.34 tok/s` code (`acc 0.821-0.828`, `len 2.51-2.55`), `19.01 / 22.44` prose, `255.6 tok/s` prefill. With `--spec-draft-vocab /mnt/ssd/models/draft-vocab-32k.json` (verified `0` diff across all `248,320` tokens between Qwen4 and Cyber-Tiel): **`26.07 - 27.46 tok/s`** code (`acc 0.805-0.828`, `temp=0.25`), `19.71 tok/s` (`acc 156/294 = 0.531`) on `prompt2.txt` prose. Without LoRA (`LORA=none`), acceptance was slightly lower (`0.782` code / `0.525` prose -> `26.38 / 19.92 tok/s`), proving the low prose acceptance is intrinsic to the shipped `AD-Q4_K_M` `blk.40` mismatch + stochastic `T=0.25`, not caused by `Repair-LoRA`.
  - Negative MTP configs: `full n-max 3 p-min 0.45` (`17.68/18.01` prose, `23.86` code), `dv48k` (`18.36/20.59` prose, `234.4` prefill), `dv32k -ub 32` (`108.6 tok/s` prefill).

---

## 3. Comprehensive Verification & ServerBench

- **Final `plain` 5-rep verification** (`-c 16384 -ub 2048 -b 2048 -t 4 -tb 4 --poll 50 -ctk f16 -ctv f16 -fa on --spec-type none`, LoRA + mmproj attached):
  - Decode `temp=0.0`: `20.96, 21.41, 21.44, 21.35, 21.37` -> **21.37 tok/s** median (coherent output verified).
  - Decode `temp=0.25`: `21.17, 20.95, 21.09, 21.11, 21.17` -> **21.11 tok/s** median (coherent output verified).
  - Prefill (`cache_prompt=false`, rep 2): `572` tok = **257.46 tok/s** (`2,227.8 ms`); `2,387` tok = **306.09 tok/s** (`7,809.3 ms`); `9,571` tok = **311.86 tok/s** (`30,714 ms`); `12,918` tok = **311.64 tok/s** (`41,488 ms`).
  - Long-context decode (`12,918` tok, `200` pred, `temp=0.25`): **20.43 tok/s** (`311.78 tok/s` prefill, coherent C++ output, **0 graph reallocs**).
  - Live multimodal vision (`/v1/chat/completions`, 128x128 PNG red circle on blue background, `temp=0.25`): `usage={prompt_tokens: 54, completion_tokens: 67}` -> `"A red circle on a blue background."`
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

3. **Remaining Local Marginal Headroom (Future):**
   - Volta FP16 `wmma` chunked `gated_delta_net` (`822 ms` -> ~`350 ms`) and shrinking only `blk.40` (`Q8_0 -> Q3_K`, zero trunk drift) could nudge exact `pp2k` toward ~`350-380 tok/s` and coding `MTP=1` toward ~`28-29 tok/s`, still far below `50` / `1000 tok/s`.
