# Qwen4-35B-A3B (`qwen4exp`) DFlash2 Conv Fusion, SWA Prefill Skip, Q4_K MMVQ nw=1, and Dynamic Draft Vocab Tail

**Date:** 2026-12-15
**Hardware:** NVIDIA Jetson AGX Xavier (Volta `sm_72`, CUDA 11.4, 30,991 MiB unified memory, `MAXN` + `jetson_clocks`)
**Target Stack:** `Qwen4-35B-A3B-Uncensored-AD-Q4_K_M.gguf` + `Qwen4-35B-A3B-Uncensored-Repair-LoRA.gguf` + `mmproj-Qwen4-35B-A3B-F16.gguf` + `Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf` (`--spec-draft-vocab /mnt/ssd/models/draft-vocab-qwen4-64k.json`, `--backend-sampling`, `--cache-ram 0`)

---

## 1. Summary of Results

| Workload / Metric | Prior DFlash2 Baseline | Final Stack | Delta |
|---|---:|---:|---:|
| `math_chat` (`T=0.25`, `NPRED=400`, 5 reps) | `39.87 tok/s` | **`40.65 tok/s`** (`acc 0.8811`, `mlen 3.60`) | **+0.78 tok/s (+2.0%)** |
| `math_chat` (`T=0.0`, `NPRED=400`, 3 reps) | `40.14 tok/s` | **`41.11 tok/s`** (`acc 0.8758`) | **+0.97 tok/s (+2.4%)** |
| `c8k_raw` (`prompt-8k.txt`, `T=0.25`, 5 reps) | `35.36 tok/s` | **`35.93 tok/s`** (`acc 0.7910`, `mlen 3.33`) | **+0.57 tok/s (+1.6%)** |
| `c8k_raw` (`T=0.0`, `NPRED=400`, 3 reps) | `34.62 tok/s` | **`34.90 tok/s`** (`acc 0.7480`) | **+0.28 tok/s (+0.8%)** |
| `sb_t1` (`T=0.25`, `NPRED=400`, 5 reps) | `26.50 tok/s` | **`28.21 tok/s`** (`acc 0.5361`, `mlen 2.60`) | **+1.71 tok/s (+6.5%)** |
| `prose_chat` (`T=0.25` / `T=0.0`) | `23.84 / 28.54 tok/s` | **`23.81 / 28.83 tok/s`** | parity / +0.29 |
| `p2_raw` (`T=0.25`, 5 reps) | `21.80 tok/s` | **`21.63 tok/s`** (`acc 0.3272`) | parity |
| `rare_vn` (out-of-64K Vietnamese tech prompt, `T=0.25`) | `14.70 tok/s` (`acc 0.0935`) | **`43.42 tok/s`** (`acc 0.9455`, `mlen 3.81`) | **+195% (2.95x)** |
| `c8k_raw` prefill (`cache_prompt=false`, 3 reps) | `383.37 tok/s` | **`387.87 tok/s`** (ckpt: `394.92 tok/s`) | **+4.50 tok/s (-260 ms)** |
| ServerBench (`bench/serverbench_eval.py`, `T=0.25`, `--power`) | `246.34 gross tok/s`, `2,208.32 J` | **`250.93 gross tok/s`**, **`2,189.82 J`** (`39.63 W`) | **-1.05 s, -18.5 J** |
| Perplexity (`prompt-32k.txt`, `--chunks 8`, LoRA active) | `2.1679 +/- 0.13497` | **`2.1760 +/- 0.13535`** | parity (`0.06 SE`) |
| Graph reallocs (`same / changed size`) | `0 / 0` | **`0 / 0`** | clean |

---

## 2. Implemented & Verified Changes

### 2.1 `Q4_K` MMVQ `nwarps=1` at `M=2..4` (`ggml/src/ggml-cuda/mmvq.cu`)
- In `calc_nwarps()` (`MMVQ_PARAMETERS_TURING`, `ncols_dst` in `2..4`), switched `GGML_TYPE_Q4_K` from multiple warps to `1` warp per block (`nw=1, rpb=4, min=1`) so Volta draft linear projections avoid cross-warp shared memory reductions.
- Guarded `tmp_shared` writes and `__syncthreads()` in `mul_mat_vec_q` under `if constexpr (nwarps > 1)`.
- **Microbenchmark parity + `ncu` (`M=4`):**
  - `[2048 x 6144]` (`tok=4`): `opbench` `0.252 -> 0.215 ms` (exact parity `sum=-0.751363 hash=957694c2`); `ncu` `180.70 -> 145.18 us` (`-19.7%`, `128` regs, `0` smem, occupancy `19.91% -> 23.73%`).
  - `[6144 x 2048]` (`tok=4`): `ncu` `149.57 -> 136.38 us` (`-8.8%`).
  - `[2048 x 2048]` (`tok=4`): `0.146 -> 0.130 ms` (`-11.0%`, `hash=ee729cda`); `[10240 x 2048]`: `0.328 -> 0.293 ms` (`-10.7%`).
- **Rejected sub-experiment:** `calc_min_blocks_per_sm=20` for `Q4_K M=2..4` caused `96`-register spills and regressed `[6144 x 2048]` (`149.57 -> 169.73 us`), `[2048 x 2048]` (`0.146 -> 0.192 ms`), and `[10240 x 2048]` (`0.328 -> 0.375 ms`); reverted to `min=1`.

### 2.2 SWA-Bounded Draft Prefill Skip (`common/speculative.{h,cpp}`, `tools/server/server-context.cpp`)
- `Qwen4-35B-A3B-DFlash2` is a pure full-SWA draft (`dflash.block_count=5`, `sliding_window=2048`, `pattern=[1,1,1,1,1]`). During `8,593`-token prompt processing, the baseline executed `46` `Inject` passes (`227.3 ms` wall / `154.2 ms` GPU) even for prefix tokens far outside the `2,048`-token attention window.
- Enabled `is_swa_bounded` when `n_swa_dft > 1 && llama_model_n_layer(model_dft) == llama_model_n_layer_swa(model_dft)` and added `common_speculative_set_prompt_rem()` so intermediate prefill chunks strictly outside `swa_bound = n_swa_dft - 1 + llama_n_rs_seq(ctx_tgt)` are skipped (guarded against `PromptCache` checkpoints).
- **Measured checkpoint (`ckpt1_eval.py`, with 2.1):** `c8k_raw` prefill `383.37 -> 394.92 tok/s` (`22,414.3 -> 21,758.8 ms`, `-655.5 ms`, `+3.01%`), `0` `pos_max` warnings; exact `seed=1234` decode acceptance parity (`0.8593` `math_chat`, `0.7307` `c8k_raw`).

### 2.3 Fused `dflash2_conv` Kernel (`ggml/src/ggml-cuda/internal-ops.cu`, `ggml/src/ggml-cpu/ops.cpp`, `src/models/dflash2.cpp`)
- Previously `build_dflash2_conv` emitted `~6-7` ggml ops per call (`cont`, `reshape`, `repeat_4d`, `add`, `pad_ext`, `mul`, `add`) across `20` calls per `Draft(4)` pass (`129` kernels = `47%` of all `274` Draft kernels, `0.49 ms` GPU + graph launch overhead).
- Replaced with internal custom op `ggml_internal_dflash2_conv` (both CUDA `dflash2_conv_f32<float|half>` and multi-threaded CPU implementation in `ops.cpp`).
- **Verified in `nsys` (`c8k_raw`):**
  - `Draft(4)` kernel count dropped **`274 -> 184`** (`-90` kernels).
  - `20x dflash2_conv_f32` took **`0.125 ms`** GPU (down from `0.49 ms`).
  - `Draft(4)` GPU time **`6.61 -> 5.50 ms`**, `Draft(4)` wall **`7.01 -> 5.62 ms`**, `cudaGraphLaunch` **`3.12 -> 1.72 ms`**.
  - Exact `seed=1234` acceptance parity (`0.8593` `math_chat`, `0.7307` `c8k_raw`).
- **Selector Walk Assessment (`nsys` + `perf`):** Confirmed host `dflash2` selector walk takes `<0.5%` CPU and selector tail `concat+pad+fill` takes only `0.029 ms` GPU; moving the walk onto GPU would still require transferring `dp.result_q` (`48` `{id,score,prob}` entries) plus syncing per-step host RNG draws before `Draft(4)`, so keeping the walk on host is strictly simpler and avoids H2D stalls.

### 2.4 Dynamic Prompt + LRU Tail in `--spec-draft-vocab` (`include/llama.h`, `src/llama-graph.h`, `src/llama-context.*`, `common/speculative.cpp`)
- Static `draft-vocab-qwen4-64k.json` covers IDs `0..65502` plus `33` special tokens (`>= 248000`). While standard English/code prompts miss `<= 1` token, out-of-vocabulary prompt terms (foreign text, rare technical identifiers) miss `vsub` completely and collapse speculative acceptance (measured `14.70 tok/s`, `acc 0.0935` on Vietnamese technical prose `rare_vn`).
- Extended `llama_context::vsub_init` to reserve a fixed `1,024`-slot dynamic LRU tail (`DFLASH2_VSUB_TAIL=1024` default, keeping all `65,536` static tokens untouched -> `66,560` fixed rows, `+2.23 MB`, `0` CUDA graph invalidations).
- Added `llama_vocab_subset_touch()` called on `dflash2::begin(prompt)` and `dflash2::draft(&dp.id_last)`: `O(1)` array lookup (`tok_to_slot`) triggers zero CUDA work on cache hits (`~99%+` of tokens) and updates dirty tail rows + `vsub->ids` in place on misses.
- **Measured (`ab_vsub_tail.py`, 5 reps):**
  - Out-of-64K `rare_vn`: **`14.70 -> 43.42 tok/s`** (`+195%` / `2.95x`, `acc 0.0935 -> 0.9455`, `mlen 1.28 -> 3.81`).
  - Standard 5 workloads (`DFLASH2_VSUB_TAIL=0` vs `1024`): within `<= 0.6%` (`+0.023 ms` per Draft for `+1024` rows), raising acceptance on `sb_t1` (`0.5315 -> 0.5429`), `math_chat` (`0.9009 -> 0.9122`), and `p2_raw` (`0.3649 -> 0.3686`), with `graph reallocs = 0 / 0`.

---

## 3. Closed / Negative Results: DFlash2 Suffix Skip and Extension

Following `1Cat-vLLM`'s `ngram_assist.py` + `lookup.py`, we implemented and swept `7` reverse-KMP suffix-lookup skip and conditional extension configurations on `Qwen4-35B-A3B` (`T=0.25`, `NPRED=400`, 3 reps across all 5 standard workloads):

| Arm (`N_SKIP / EXT_SKIP / N_FUSE / EXT_FUSE / AGREE`) | `sb_t1` | `math_chat` | `c8k_raw` (`acc`, `mlen`) | `prose_chat` | `p2_raw` | Verdict |
|---|---:|---:|---|---:|---:|---|
| Control (`0 / - / 0 / - / -`, sweep 1) | `26.60` | `39.84` | `35.60` (`0.7793`, `3.31`) | `22.62` | `21.35` | Baseline |
| `skip6_ext3` (`6 / 3 / 0 / - / -`) | `27.57` | `40.60` | `33.19` (`0.6933`, `3.05`) | `23.46` | `20.70` | **Rejected** (`-6.8%` on `c8k_raw`) |
| `fuse_only_6` (`0 / - / 4 / 6 / 3`) | `28.37` | `39.82` | `35.44` (`0.7876`, `3.74`) | `24.00` | `21.20` | **Rejected** (`Verify` cost + graph churn) |
| `skip12_fuse6` (`12 / 6 / 4 / 6 / 3`) | `28.30` | `39.85` | `33.59` (`0.7243`, `3.60`) | `23.43` | `21.47` | **Rejected** (`-6.6%` on `c8k_raw`) |
| `skip10_fuse8` (`10 / 8 / 4 / 8 / 3`) | `27.63` | `39.57` | `30.65` (`0.6494`, `3.74`) | `22.14` | `21.17` | **Rejected** (`-14.7%` on `c8k_raw`) |
| Control (`0 / - / 0 / - / -`, sweep 2, seeded) | `27.63` | `39.78` | `35.50` (`0.7793`, `3.31`) | `23.84` | `21.01` | Baseline 2 |
| `skip10_ext3` (`10 / 3 / 0 / - / -`) | `27.75` | `39.92` | `35.67` (`0.7701`, `3.28`) | `23.48` | `21.27` | **Sub-floor** (`<0.5%` ceiling) |
| `skip14_ext3` (`14 / 3 / 0 / - / -`) | `28.04` | `39.69` | `35.19` (`0.7701`, `3.28`) | `23.87` | `21.31` | **Sub-floor** (`<0.5%` ceiling) |
| `fuse_only_4` (`0 / - / 4 / 4 / 3`) | `28.51` | `39.45` | `33.35` (`0.7520`, `3.39`) | `23.58` | `21.29` | **Rejected** (`M=5` cliff + graph churn) |

**Root Causes Verified:**
1. **`Verify(M>4)` cliff on `Qwen4-35B-A3B` + Single-Graph Cache:** Crossing `M=4 -> M=5..9` shifts `Q8_0` MMVQ from `nwarps=4, rpb=4` to `nwarps=2, rpb=2`, touches up to `~1.5-2x` more `Q4_K` MoE experts, and breaks `ggml-cuda`'s single cached `ggml_cuda_graph` (`cudaGraphExecUpdate` failure -> `cudaGraphExecDestroy` + `cudaGraphInstantiate`, costing `+15-25 ms` on every `3 <-> 4..8` length transition). Even when `c8k_raw` `mlen` rose `+13%` (`3.31 -> 3.74`), `c8k_raw` throughput dropped (`35.95 -> 35.44 tok/s`).
2. **Amdahl ceiling for `M=4` skipping (`Draft(4)` only `5.6 ms`):** Skipping `Draft(4)` at `N_SKIP=6` hurts code acceptance (`0.779 -> 0.693`), while safe high thresholds (`N_SKIP=10..14`) fire too rarely (`<10%` of steps * `5.7%` cycle fraction = `<0.57%` Amdahl ceiling, inside the `0.7%` noise floor). Reverted cleanly from `common/common.h` and `common/speculative.cpp`.
