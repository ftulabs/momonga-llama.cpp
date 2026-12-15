# Qwen4-35B-A3B: MoE Sub-Warp MMVQ (`c_rows_per_warp=2`), MMVF Hoist & Block Sizing, and `top_k_rows_kernel` Rank Precompute

Date: 2026-12-15
Target: `/mnt/ssd/models/recompute-20261205/gguf/Qwen4-35B-A3B-Uncensored-AD-Q4_K_M.gguf` + Repair LoRA + F16 MMProj + `Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf` + `draft-vocab-qwen4-64k.json`
Hardware: NVIDIA Jetson AGX Xavier (`sm_72`, CUDA 11.4, `MAXN`, `jetson_clocks`, `30,991 MiB` UMA)

## Summary

Following the `ec8a8e6d` `nsys` audit, three decode hotspots were isolated and optimized without altering model numerics (`PPL = 2.1655 +/- 0.13580` vs `2.1679 +/- 0.13497` baseline):

1. **MoE MMVQ 2-row sub-warp (`c_rows_per_warp=2, c_nwarps=2`, `mmvq.cu`):**
   - `ncu` hardware counters revealed that `down_exps` (`K=512, N=2048`) in `mul_mat_vec_q_moe` ran at `66-72 GB/s` (vs `92-98 GB/s` for `gate/up` at `K=2048, N=512`) not from DRAM latency, but from **SM issue-slot saturation (`79.5%` busy, `3.18` IPC)** caused by launching `4x` more warps (`65,536` warps for 1 loop iteration of `Q5_K`/`Q6_K`) with `4x` redundant `ids[...]`/`fastmodulo` prologues and `5`-step `warp_reduce_sum` shuffles (`10.29M` vs `7.05M` instructions).
   - Splitting each 32-thread warp into two 16-thread sub-warps (`c_rows_per_warp=2`, `16` threads/row matching `qi / vdr = 16`, `4`-step `__shfl_xor_sync(__activemask(), ...)` reduction, `nrows_x % 2 == 0` guard, plus `__launch_bounds__(64, 24)` for `Q4_K` `rpw=2, nw=2`) cut standalone `ncu` kernel latency by `-8.8%` (`Q4_K` `227.6 -> 207.6 us`), `-16.8%` (`Q5_K down` `295.7 -> 246.1 us`, `93.81 GB/s`), and `-21.4%` (`Q6_K down` `377.7 -> 297.0 us`, `92.75 GB/s`) with `0..2.98e-8` parity.
   - In-situ `nsys` (`Verify(4)`): total MoE MMVQ dropped **`32.319 -> 28.996 ms/pass` (`-3.323 ms`, `-10.3%`)**: `Q5_K down` `10.497 -> 8.628 ms` (`-17.8%`), `Q6_K down` `4.000 -> 3.231 ms` (`-19.2%`, regs `48 -> 40`), `Q4_K up` `12.766 -> 12.331 ms` (`-3.4%`), `Q5_K up` `5.056 -> 4.806 ms` (`-4.9%`).
2. **`mul_mat_vec_f` BF16 cast hoist + small-M Volta block sizing (`mmvf.cu`):**
   - Hoisted `ggml_cuda_cast<float2>(x2[col2])` outside `for (int j = 0; j < ncols_dst; ++j)` (matching the `half` path) to cut `3/4` of `nv_bfloat16 -> float` unpacks at `M=4`, and defaulted `M <= 4` block size to `64` for `float` (`ffn_gate_inp` `[2048 x 256]`) and `32` for `nv_bfloat16` (`indexer.k/q_proj`, eliminating 8 `__syncthreads()` barriers).
   - In-situ `nsys` (`Verify(4)`): `MVF` dropped **`3.364 -> 2.722 ms/pass` (`-0.642 ms`, `-19.1%`)**: `F32` `2.335 -> 2.055 ms`, `BF16` `1.028 -> 0.667 ms` (`-35.1%`).
3. **`top_k_rows_kernel` block-shared pick rank precomputation (`top-k-mask.cu`):**
   - Replaced per-cell `int64_t` `O(n_top)` shared-memory rank loops (which repeated identical rank sums `n_blk=4` times per pick across `2,304` threads in both `<int>` and `<__half>` passes) with block-shared `block_ranks[256]` precomputed once per unique `k` (`4`-lane warp reduction for `n_k <= 64`, `int32_t` arithmetic).
   - In-situ `nsys` (`c8k_raw` decode, `51` passes): `top_k_rows_kernel` (`<__half>` + `<int>`) dropped **`64.77 -> 17.46 ms` (`1.270 -> 0.342 ms/pass`, `-0.928 ms/pass`, `-73.0%` / `3.71x`)** at identical `108/151` `c8k_raw` acceptance.

## Negative Results (Closed)

- **MoE MMVQ `c_rows_per_block > 1` (`rpb=2, 4`) and `c_nwarps=1` (`mmvq.cu`):**
  - On `math_chat` `nsys` (`T=0`, `base_1_2 = 32.701 ms`), `r1_nw1` regressed to `40.997 ms` (`+25.4%`, 32 blocks/SM caps occupancy at `50%`), `r2_nw1 = 34.311 ms`, `r4_nw1 = 34.417 ms`, `r2_nw2 = 33.733 ms`, `r4_nw2 = 34.319 ms` (`rpb > 1` raises regs `40/48 -> 56/64`). Removed/closed.
- **MoE `c_rows_per_warp=4` (`8` threads/row) and `2-block unroll` (`moe_down_probe.cu`):**
  - `rpw=4` jumped registers `32 -> 40` (`Q5_K down`: `278.6 us` vs `246.1 us` for `rpw=2`; `Q6_K down`: `368.0 us` vs `297.0 us`). Explicit 2-block `unroll_2blk` caused local spills (`L2` hit `8.4% -> 24.2%`, `433.8 us` `Q5_K`, `588.1 us` `Q6_K`). Closed.
- **MoE `c_rows_per_warp=2, c_nwarps=4` (`rpw2_nw4`):**
  - Tested in-situ in `llama-server`: slower across all quant types than `rpw2_nw2` (`MoE` `29.26 vs 29.00 ms`, `T=0` `math_chat` `38.54-38.71 vs 39.01 tok/s`). Closed.
- **Boot background services disabled:** `llama-embedding.service` and `llama-rerank.service` disabled via `sudo systemctl disable --now` (joining `llama-server.service`), keeping `25+ GiB` UMA headroom across reboots.

## Measurements

### Pooled Both-Orders `ABBA` A/B (`rpw2_nw2 + F32=64 + BF16=32` vs `base`, `NPRED=400`, `T=0.25`, `n=10/arm`)

- `math_chat`: `40.88 -> 42.62 tok/s` (**`+4.24%`**; A/A base drift `-5.19%` from stochastic acceptance `0.9009 -> 0.8304`)
- `c8k_raw`: `36.14 -> 36.88 tok/s` (**`+2.05%`** even with `base_2` acceptance luck `0.8080` vs `opt` `0.776`)
- Fixed-seed (`seed=1234`) `math_chat` adjacent `nsys` check: `T=0` `37.29 -> 39.01 tok/s` (`step 96.11 -> 91.88 ms`, `-4.4%`); `T=0.25` `39.18 -> 41.19 tok/s` (`step 90.93 -> 87.26 ms`, `-4.0%`).

### Final 5-Target Verification (with `mmvq.cu` + `mmvf.cu` + `top-k-mask.cu` defaults)

- **Greedy Decode (`T=0.0`, `NPRED=400`, 3 reps):**
  - `c8k_raw`: **`36.98 tok/s`** (`[36.78..37.15]`, `acc = 0.8382`, vs `34.90` on `ec8a8e6d`, **`+5.96%`**)
  - `math_chat`: **`40.38 tok/s`** (`[39.35..40.47]`, `acc = 0.8951`)
  - `prose_chat`: **`24.18 tok/s`** (`[23.86..24.28]`, `acc = 0.3934`)
- **Stochastic Decode (`T=0.25`, `NPRED=400`, 5 reps):**
  - `math_chat`: **`40.90 tok/s`** (`[38.79..41.79]`, `acc = 0.9037`, `mean_len = 3.67`)
  - `c8k_raw`: **`34.91 tok/s`** (`[33.82..36.72]`, `acc = 0.7658`, `mean_len = 3.28`)
  - `sb_t1`: **`27.27 tok/s`** (`[26.12..28.95]`, `acc = 0.5259`, `mean_len = 2.56`)
  - `prose_chat`: **`23.19 tok/s`** (`[21.22..24.57]`, `acc = 0.3754`, `mean_len = 2.12`)
  - `p2_raw`: **`21.20 tok/s`** (`[20.39..23.14]`, `acc = 0.3186`, `mean_len = 1.95`)
- **Prefill (`cache_prompt=false`, `n_predict=1`, 3 reps):** `sb_t1` (`1,467` tok) `365.95 tok/s` (`4,008.8 ms`), `c8k_raw` (`8,593` tok) `386.44 tok/s` (`22,236.1 ms`).
- **Live Vision (`mmproj` F16 + red PNG):** `'Red'`, `29.43 tok/s` (`31/51` acc).
- **Perplexity (`llama-perplexity`, `prompt-32k.txt`, `--chunks 8`, LoRA active):** `PPL = 2.1655 +/- 0.13580`.
- **ServerBench (`T=0.25`):** `57.07 s`, `14,129` gross tok (`247.59 tok/s`), `39.07 W`, `2,186.69 J` (`6.46` gross tok/J).
- **Production launcher (`runbest/run-qwen4-35b-a3b.sh`):** verified live (`31.04 tok/s`, `43/59` acc).
