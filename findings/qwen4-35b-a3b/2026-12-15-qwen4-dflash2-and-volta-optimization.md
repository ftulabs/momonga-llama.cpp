# Qwen4-35B-A3B DFlash2 Speculative Decoding, Volta SM72 Kernel Tuning, and 1Cat-vLLM Bottleneck Analysis (2026-12-15)

## 1. Goal and Deployed Artifact Set

Follow-up campaign on **Qwen4-35B-A3B (`qwen4exp`)** in `momonga-llama.cpp` on Jetson AGX Xavier (`sm_72` Volta, CUDA 11.4, `MAXN` clocks: CPU `2265.6 MHz`, GPU `1377 MHz`, EMC `2133 MHz`, `30,991 MiB` unified memory) with all three attachments active alongside the external DFlash2 drafter:

- Target model: `/mnt/ssd/models/recompute-20261205/gguf/Qwen4-35B-A3B-Uncensored-AD-Q4_K_M.gguf` (`qwen4exp`, 30 GDN + 10 QSA sparse attention layers, 256 experts / 8 active, `Q5_K`/`Q6_K` MoE on GDN layers, `Q4_K`/`Q5_K` MoE on QSA layers, `Q8_0` dense & `lm_head`, 14.08 GB lazy `Q5_0` `per_layer_token_embd.weight`)
- Adapter: `/mnt/ssd/models/Qwen4-35B-A3B-Uncensored-Repair-LoRA.gguf` (`output.weight.lora_a` `[2048, 8]`, `output.weight.lora_b` `[8, 248320]`, F16)
- Multimodal projector: `/mnt/ssd/models/mmproj-Qwen4-35B-A3B-F16.gguf` (858 MiB F16)
- Draft model: `/mnt/ssd/models/Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf` (230 MiB; `/mnt/ssd/models/dflash2-Qwen4-35B-A3B-Q8_0.gguf` deleted as unused after parity/speed A/B)
- Trimmed draft vocab: `/mnt/ssd/models/draft-vocab-qwen4-64k.json` (65,536 IDs of 248,320, built via `bench/build-draft-vocab.py`)

Target objectives: reach **`>= 35 tok/s`** at `temp = 0.25` while holding or raising `temp = 0.25` prefill/TTFT (`374.2 - 391.5 tok/s` plain), diagnose remaining bottlenecks, and document how `1CatAI/1Cat-vLLM` implements DFlash/DFlash2 and SM70 Qwen4 optimizations.

---

## 2. Headline Verified Results

All numbers below are from clean `MAXN` runs after stopping `llama-server`, `llama-embedding`, and `llama-rerank`, with `--parallel 1 --cache-ram 0 --load-mode none -c 16384 -fa on -ngl 99 -t 4 -tb 4 --poll 50 -ctk f16 -ctv f16 -ub 2048 -b 2048`.

### 2.1 Final DFlash2 Configuration (`n_max=3`, `draft-vocab-qwen4-64k.json`, `--backend-sampling`)

| Workload (`NPRED=400`, 5 reps `T=0.25` / 3 reps `T=0.0`) | Plain (`T=0.25`) | Initial DFlash2 (`v2`, `n=3`, `T=0.25`) | Final DFlash2 (`T=0.25`) | Final DFlash2 (`T=0.0` greedy) | Acceptance (`T=0.25` / `T=0.0`) |
|---|---:|---:|---:|---:|---|
| `math_chat` (coding + math) | 21.48 tok/s | 32.01 tok/s | **39.87 tok/s** (`[38.58..40.62]`) | **40.14 tok/s** (`[39.05..40.20]`) | `0.8675` (`mean_len=3.57`) / `0.8649` |
| `c8k_raw` (`prompt-8k.txt`, ~8.6k code/text) | 20.57 tok/s | 27.57 tok/s | **35.36 tok/s** (`[33.31..35.78]`) | **34.62 tok/s** (`[34.37..34.64]`) | `0.7887` (`mean_len=3.33`) / `0.7568` |
| `sb_t1` (`serverbench` session 1 turn 1, 1467 tok) | 20.88 tok/s | 23.55 tok/s | **26.50 tok/s** (`[25.53..27.71]`) | - | `0.4948` (`mean_len=2.47`) |
| `prose_chat` (Linux VM/TLB explanation) | 21.32 tok/s | 21.28 tok/s | **23.84 tok/s** (`[23.38..26.50]`) | **28.54 tok/s** (`[28.38..28.65]`) | `0.3902` (`mean_len=2.16`) / `0.5215` |
| `p2_raw` (`prompt2.txt`, raw prose) | 21.37 tok/s | 17.75 tok/s | **21.80 tok/s** (`[19.27..25.33]`) | - | `0.3300` (`mean_len=1.98`) |

- **Prefill (`cache_prompt=false`, `n_predict=1`, 3 reps):**
  - `sb_t1` (`1,467` tokens): **`371.56 tok/s`** (`3,948.2 ms` median `[336.21..377.90]`; pre-`nw2` `375.81 tok/s`, `--spec-draft-n-ubatch 512` ABBA pooled `376.66` vs `375.02` at `256`).
  - `c8k_raw` (`8,593` tokens): **`383.37 tok/s`** (`22,414.3 ms` median `[368.03..383.39]`, peak prior `385.66 tok/s`, vs `365.10 tok/s` initial DFlash2 and `391.52 tok/s` plain).
- **Perplexity Parity (`llama-perplexity`, `prompt-32k.txt`, `-c 256 -b 256 -ub 256 -ctk q8_0 -ctv q8_0 --chunks 8 -fa on --load-mode none --lora ...`):** `PPL = 2.1679 +/- 0.13497` (exact match before and after all final edits; `-b >= 1024` in `llama-perplexity` overflows unified RAM on the `1-2 GB` logits-all buffer).
- **Live Multimodal Vision (`mmproj-Qwen4-35B-A3B-F16.gguf` + 64x64 solid-red PNG, `T=0.25`):** Returned `"Red"` coherently at **`32.51 tok/s`** decode (`32 / 48` draft tokens accepted).
- **ServerBench Replay (`bench/serverbench_eval.py --power`, `T=0.25`):** `57.36 s` replay duration, `14,129` gross tokens (**`246.34 gross tok/s`**), `39.25 W` mean power, `2,208.32 J` consumed (`6.40 gross tok/J`), `p90 TTFT = 23.149 s`, `p90 TPOT = 97.0 ms` (0 qualified tokens against Cyber-Tiel TokenGate `6.0 s / 45 ms` SLA because Qwen4 lacks TokenGate token pruning on `8.6k` prompts, burst speculative steps emit `1..4` tokens per `~94 ms` step, and Session 3 turn 1 missed `json.loads`).

---

## 3. Changes Implemented and Verified

### 3.1 `src/models/qwen4exp.cpp` (`hc_mixed` feature extraction)
Changed DFlash feature tap selection on `qwen4exp` (`lines 512-538`) so DFlash2 consumes post-HC mixed layer states matching its training target. Verified `c8k_raw` jump `19.30 -> 32.11-32.91 tok/s` (`0.78-0.80` acceptance).

### 3.2 `ggml/src/ggml-cuda/mmvq.cu` (Multi-token `M=2..4` dense MMVQ & MoE occupancy)
Diagnosed via `ncu`: (a) dense `Q8_0` `tok=4` suffered `188.5M` vs `91.8M` L1TEX sectors from `j`-outer loop ordering and the dead `rpb=4` Turing branch; (b) `mul_mat_vec_q_moe` ran `blk=(32, 1)`, capping Volta occupancy at `46-49%` (32 blocks/SM limit) with `34-54%` `long_scoreboard` stalls.
- Swapped `mul_mat_vec_q` loop to `i` (rows) outer / `j` (`ncols_dst`) inner (`948-961`).
- Updated `calc_rows_per_block` (`703-714`) for `MMVQ_PARAMETERS_TURING`: `rpb=4, nwarps=4` for `ncols_dst=2..4` and `rpb=2, nwarps=2` for `5..8`, and extended `carveout_set` to `c_ncols_dst >= 2`. `Q8_0 [2048x248320]` at `tok=4` dropped `7.12 -> 6.10 ms` (`-14.3%`).
- Parameterized `mul_mat_vec_q_moe` with `c_nwarps` (`2` and `4` warps/block, `rpb=1`, `GGML_CUDA_MOE_NWARPS` env override, auto `effective_nw = (ncols_dst >= 5 && type != Q4_K) ? 4 : 2`, `__launch_bounds__(c_nwarps * 32, 32 / c_nwarps)`). Raised E2E `q4_n3` decode: `sb_t1` `23.55 -> 26.39`, `math_chat` `32.01 -> 35.19`, `c8k_raw` `27.57 -> 30.30 tok/s`.

### 3.3 `ggml/src/ggml-cuda/ggml-cuda.cu` (`F32` and `BF16` prefill Tensor Core routing)
Extended F16 Tensor Core promotion (`lines 2385-2392`) to `(compute_type == F32 && src0/src1 == F32) || compute_type == BF16` when `src1->ne[1] >= 64 && src0->ne[0] >= 512 && src0->ne[1] >= 128`.
- `opbench`: `F32 [2048x256]` `2.432 -> 0.578 ms` (`4.2x`), `F32 [2048x512]` `4.730 -> 0.844 ms` (`5.6x`).
- E2E prefill: lifted plain `c8k_raw` `379.75 -> 391.52 tok/s` and `sb_t1` `339.26 -> 360.01 tok/s`; `nsys` verified `0` remaining `volta_sgemm_32x32` calls on `BF16` QSA `indexer.q_proj.weight` (`[2048, 512]`, down from `40x 5.15 ms = 205.93 ms`).

### 3.4 `ggml/src/ggml-cuda/mmvf.cu` (`F32` `ne11 <= 4` on Volta)
Updated `ggml/src/ggml-cuda/mmvf.cu:1138` from `cc >= GGML_CUDA_CC_TURING` to `cc >= GGML_CUDA_CC_VOLTA` so `GGML_TYPE_F32` stays in `MMVF` up to `ne11 <= 4`. Eliminates the `37.4x` fallback to `cuBLAS` `volta_sgemm_64x32_sliced1x4_tn` (`1.96 ms/pass`) for all 40 MoE router projections (`blk.*.ffn_gate_inp.weight` `F32 [2048, 256]`) during `M=4` Verify. `opbench` `f32[2048x256] tok=4` improved `0.128 -> 0.113 ms` (`-11.7%`).

### 3.5 `ggml/src/ggml-cuda/mmq-volta-wmma.cuh` (`Q6_K` `sc_base` parity fix)
Fixed `2 * is_hi` -> `4 * is_hi` at line 337; `OPBENCH_FILL=1 OPBENCH_SUM=1` confirmed numerical parity (`8189.50 vs 8148.68`, `23494.49 vs 23330.45`). Kept `GGML_CUDA_VOLTA_WMMA_Q6K=0` default because non-pipelined WMMA (`26.78 ms`) remains slower than `mul_mat_q` (`25.11 ms`).

### 3.6 `common/speculative.cpp` & Trimmed Draft Vocab (`draft-vocab-qwen4-64k.json`)
- Auto-capped `result.n_ubatch` to `max(256, n_max + 1)` when `has_block_draft && params_spec.n_ubatch <= 0 && result.n_ubatch > 256` (`lines 3336-3345`), preventing ~2 GiB wasted draft logits allocation on `-ub 2048` runs.
- Built `/mnt/ssd/models/draft-vocab-qwen4-64k.json` (`65,536` IDs via `bench/build-draft-vocab.py`: 33 control/floor + 1,106 workload IDs + 64,397 lowest unused IDs). Slashes DFlash2 draft LM head from `7.14 ms` (`248,320` rows) to `~1.1-1.6 ms`. In 5-arm A/B (`NPRED=400`, `T=0.25`): `v64` (`38.11` math / `33.58` c8k) outperformed full vocab (`35.15` / `31.10`) and beat `v48` (`36.78` / `33.32`) on code/math while `v48` held a slight edge on `sb_t1` (`25.91` vs `25.05`).

### 3.7 `--backend-sampling` and `--cache-ram 0`
- **ABBA A/B of `--backend-sampling` (fixed `seed=1234`, `T=0.25`, `NPRED=400`):** Exact acceptance preserved (`c8k_raw 0.7031`, `math_chat 0.8462`) with full CUDA graph reuse (`reallocs = 0/0`). Pooled `step_ms` improved `101.75 -> 99.79 ms` (`30.64 -> 31.24 tok/s`, `-1.9%`) on `c8k_raw` and `97.52 -> 95.91 ms` (`36.32 -> 36.93 tok/s`) on `math_chat` against a `0.33%` A/A floor, skipping the `3.97 MB` (`4 * 248320 * 4`) raw logits D2H copy per step (`needs_raw_logits` returns `false`; GPU executes `+top-k -> +top-p -> +min-p -> +temp-ext -> +dist`).
- **`--cache-ram 0` OOM Fix:** With all 3 attachments + DFlash2 + `-c 16384 -ctk f16 -ctv f16 -ub 2048`, resident memory is `~23.0 GiB` model/KV/compute + `~6.3 GiB` runtime/host (`1,621 MiB` free). Default `--cache-ram 8192` saved sequential prompt checkpoints until `anon-rss` hit `28.8 GB` and triggered the Linux OOM killer (`dmesg` verified twice at 08:16 and 08:21). Passing `--cache-ram 0` disables cross-request RAM checkpoints while retaining in-slot LCP prefix reuse.

### 3.8 `ggml/src/ggml-cuda/mmvq.cu` (`Q8_0` `nwarps=2, rpb=4` at `M=2..4`)
Updated `calc_nwarps` (`line 636`) in `MMVQ_PARAMETERS_TURING` so `GGML_TYPE_Q8_0` uses `nwarps = 2` (with `rpb = 4`) for `ncols_dst = 2..4` instead of `4`. Cutting `tmp_shared` (`6 KB -> 2 KB`), halving barrier syncs, and doubling independent 2-warp blocks per SM (`4` K-iterations vs `2`) at identical `80` registers (`37.50%` theoretical warps) raised `opbench` `Q8_0` throughput across every `Qwen4` dense projection shape:
- `Q8_0 [2048x248320]`: `tok=4` `6.210 -> 5.412 ms` (`99.8 GB/s`, **`-12.9%`**; `ncu` `6.08 -> 5.39-5.42 ms`), `tok=2` `5.303 ms` (`101.9 GB/s`), `tok=3` `5.339 ms` (`101.2 GB/s`).
- `Q8_0 [2048x12288] tok=4`: `0.356 -> 0.336 ms` (`79.5 GB/s`, `-5.6%`); `Q8_0 [2048x8192] tok=4`: `0.268 -> 0.261 ms` (`68.2 GB/s`, `-2.6%`).
- E2E fixed `seed=1234`: `math_chat` `95.91 -> 92.21 ms/step` (`36.93 -> 38.71 tok/s`), `c8k_raw` `99.79 -> 96.15 ms/step` (`31.24 -> 32.85 tok/s`); unseeded `c8k_raw` `33.15 -> 34.14 tok/s`, `math_chat` `37.56 -> 39.32 tok/s`.

### 3.9 `ctx_dft` Graph/Scheduler Separation (`llama-context.*`) & Compact `vsub` `top_k` (`dflash2.cpp`)
`perf` and `--cuda-graph-trace=node` `nsys` (`task-2995`, `task-3027`) exposed `ggml_backend_sched_split_graph` (`3.77%` CPU), `ggml_gallocr_reserve_n_impl` (`3.03%`), and `1.5 + 2.7 + 2.3 ms` inter-stage CPU gaps between `Verify -> Inject -> Draft`: `gf_res_key` (`llama-context.cpp:3719`) hashed `Inject(4)` (`embd_row`, `n_outputs=0`) and `Draft(4)` (`token`, `n_outputs=0`) to the same key, overwriting each other's graph and scheduler every full-accept round even under `LLAMA_SCHED_PER_SIZE=1`. Meanwhile `dflash2` scattered `[65536, 4]` into `[248320, 4]` (`-INFINITY`) before `ggml_top_k`.
- Added `is_embd` bit (`embd || embd_row || embd_state`) to `gf_res_key` and auto-enabled `sched_per_size` for small `ctx_other` draft contexts (`hparams.n_layer() <= 12`).
- Added `compact_vsub` path in `build_lora_mm` (`llama-graph.cpp`), `build_logits` (`dflash.cpp`), and `build_dflash2_selector` (`dflash2.cpp`): when `--spec-draft-vocab` is active (`n_outputs == 0`, `!model.d2t`), runs `ggml_top_k` and unary gather on compact `[65536, 4]` logits directly (skipping `[248320, 4]` `ggml_fill` + `ggml_set_rows` and cutting `ggml_top_k` 3.8x) and remaps only the selected `top_k * n_tokens` indices via `vsub->ids`.
- E2E fixed `seed=1234` vs prior `nwarps=2`: exact acceptance preserved (`math_chat 0.8593`, `c8k_raw 0.7222`), `math_chat` dropped `92.21 -> 88.77 ms/step` (`38.71 -> 40.20 tok/s`, **cumulative `-7.14 ms/step`** vs `95.91 ms`) and `c8k_raw` dropped `96.15 -> 94.01 ms/step` (`32.85 -> 33.60 tok/s`, **cumulative `-5.78 ms/step`** vs `99.79 ms`), pushing 5-rep unseeded `c8k_raw` `T=0.25` to **`35.36 tok/s`** and `math_chat` to **`39.87 tok/s`**.

---

## 4. Rejected / Closed Experiments (Do Not Re-Test)

1. **`dflash2-Qwen4-35B-A3B-Q8_0.gguf` (412 MiB):** Tied or trailed `DFlash2-Q4_K_M` (`sb_t1 21.89 vs 23.55`, `math_chat 31.74 vs 32.01`, `prose_chat 19.66 vs 21.28`). Deleted from `/mnt/ssd/models/`.
2. **`n_max = 4` vs `n_max = 3` on DFlash2 (`T=0.25`):** `n_max=4` lost on balanced workloads (`sb_t1 23.23 vs 25.05`, `math_chat 37.74 vs 38.11`, `c8k_raw 32.69 vs 33.58`) due to lower per-step acceptance and extra verify row cost on prose/code.
3. **`vecdotq.cuh` `ds8.y * 0.25f`:** Introduced FP16 precision drift (`Q5_K -90.1 -> -61.2`). Reverted.
4. **`fattn-mma-f16.cuh:137` Volta `256, 256, 64` alternate configs:** Both `(256, 1, 64, 128, 128, 64, 1, false)` (`39.37-46.61 ms`) and `(128, 2, 32, 64, 64, 64, 1, false)` (`37.35-66.86 ms`) regressed vs original `(128, 2, 32, 128, 64, 128, 2, false)` (`30.32 ms`). Reverted cleanly.
5. **`MMVQ` Turing `rpb=4, nwarps=4` at `ncols=5..8`:** Register spilling regressed `Q8_0` (`7.0 -> 13.24 ms`) and `Q4_K` (`0.55 -> 3.25 ms`). Reverted.
6. **`MMVQ` Turing `rpb=8` for `Q8_0` at `ncols=2..4`:** `opbench` `Q8_0 [2048x248320]` regressed `tok=3` `5.708 -> 6.089 ms` and `tok=4` `6.226 -> 6.466 ms` (`+3.9%`) from register/shared-memory pressure (`tmp[4][8]`). Reverted.
7. **`GGML_CUDA_MOE_NWARPS=4` at `M=4`:** ABBA E2E check was flat inside noise (`c8k_raw 100.97 vs 100.89 ms/step`, `math_chat 96.00 vs 95.68 ms`). Auto `ncols_dst >= 5 && type != Q4_K` kept.
8. **`LLAMA_SCHED_PER_SIZE=1` for DFlash2:** ABBA E2E check ran `-1.3 ms/step` slower (`101.90-102.06 vs 100.67-100.99 ms/step`) while adding small-scheduler reallocs (`4-5`). Default `0` kept.
9. **`--spec-draft-n-ubatch 1024`:** `8k` prefill dropped (`355.14 vs 371.86 tok/s`) from larger draft compute buffers competing with Target `-ub 2048`. `--spec-draft-n-ubatch 512` gave `+0.4%` at 1.4k (`376.66 vs 375.02`) and tied at 8.6k (`382.31 vs 382.48`).
10. **`MMVQ` `Q8_0 M=2..4` `min8` (`calc_min_blocks_per_sm = 8`) & explicit `y`-preload (`mmvq.cu`):** Although a synthetic micro-probe predicted gains from capping registers at `64` and preloading `y`, real `mmvq.cu` `opbench` + `ncu` showed `min8 + preload` regressed `[2048x248320]` `6.07 -> 7.15 ms` (`64` regs), `min8` alone regressed `6.07 -> 7.53 ms` (starving register latency hiding across the 4 rows), and `min1 + preload` regressed `6.210 -> 6.617 ms` (`89` regs, `31.25%` occ) because `nvcc` already CSEs `y` at `80` regs. Closed by `nwarps=2` (`5.412 ms`).

---

## 5. How `1CatAI/1Cat-vLLM` Implements DFlash / DFlash2 and SM70 Qwen4 Optimizations

Analysis of `1CatAI/1Cat-vLLM` (`main` as of 2026-12-14) highlights how a V100 (`sm_70`) serving engine structures DFlash2 and Qwen4-Exp differently from `llama.cpp`:

1. **Two-Stage DFlash2 Candidate Selector (`vllm/v1/worker/gpu/spec_decode/dflash2/speculator.py`):**
   - Instead of computing a dense/subset vocab LM head inside `dflash` logits like `llama.cpp`, `DFlash2Speculator` splits drafting into `compute_candidates` (`top_k` unary logits) and `candidate_selector` (`B, draft_block, K, K` transitions), walked serially on GPU by `_selector_walk_kernel`.
   - Context K/V projection (`precompute_and_store_context_kv`) uses pre-captured `_context_compute_direct_graphs` wired to Target CUDA Graph output pointers (`set_target_cudagraph_buffers`), skipping draft queries on intermediate prefill chunks (`_is_context_only_prefill`).
2. **CUDA Graph Speculative Sampler & Sparse Rejection (`sampler_graph.py`, `sparse_rejection.py`):**
   - Captures sampler + verification + sparse top-20 / probe-64 target rejection inside predicated plain CUDA graphs (compatible with Volta, avoiding conditional node stalls), avoiding full-vocab host logits copies and CPU sorting/rejection. Only ambiguous boundary ties (`last >= cutoff` or `underflow`) fall back to full vocab.
3. **Suffix Lookup Extension (`dflash2/lookup.py`, `ngram_assist.py`):**
   - Extends a 7-token DFlash2 block to 15 speculative steps on code/structured outputs via a device Triton `_suffix_lookup_kernel` + async pinned controller (`q8`/`q16`), and skips draft forward passes when NJIT N-gram KMP hits.
4. **Qwen4 SM70 Optimizations (`vllm/models/qwen4_exp/nvidia/`):**
   - **QSA Block-Union (`ops/qsa_shared_key.py`):** Uses a 16K-word L2 bitmask (`maybe_shared_key_topk_union`) to deduplicate Top-512 KV block fetches across the `M=4..8` speculative verification tokens so shared KV blocks are read once instead of `M` times.
   - **Fused HC + Cache Eviction Hints (`sm70_fp16_hc.py`, `sm70_fp16_gemv.py`):** Fuses 4-stream HC combine + norm + down/SiLU + up/gate-mix and applies `__ldca` (`evict_last`) on activations and `__ldcs` (`evict_first`) on streaming weights; uses FP16/QPN8/NVFP4 on V100/B200 hardware (`TP4` NVLink `sm70_hcx.py` and Blackwell SM103 `low_latency_gemm.py` do not transfer to Xavier's single `Q4_K_M` iGPU).

---

## 6. Remaining Bottlenecks and Hardware Limits

From the steady-state `nsys` traces (`task-2568`, `task-2982`, and `--cuda-graph-trace=node` `task-2995`) on `c8k_raw` decode (`Verify M=4`):

1. **Memory-Bandwidth Wall on Target `Verify M=4` (`~85.6-86.4 ms` GPU burst in `task-2995`):**
   - **Dense `Q8_0` MMVQ:** Reduced from `36.14 ms/pass` (`40%`) to **`31.82 ms/pass`** via `nwarps=2` (`lm_head` `[2048x248320]` now runs at `99.8 GB/s` / `5.412 ms` vs `102.3 GB/s` / `5.282 ms` at `tok=1`).
   - **MoE `Q4_K`/`Q5_K`/`Q6_K` MMVQ:** **`~24.2-32.3 ms/pass` (`32-36%` of Verify GPU)**: each token routes to its own 8 of 256 experts (`~32` distinct `(expert, token)` vectors at `M=4`, `~2.94 GB/pass` active minus L2 reuse, already near DRAM saturation).
   - Together, **MMVQ alone consumes `~74%` of Verify GPU time**. Remaining Verify GPU work is `mul_mat_vec_f` (`2.98 ms/pass`), `gated_delta_net_cuda` (`2.83 ms/pass`), `flash_attn_tile` (`1.83 ms/pass`), `quantize_q8_1` (`1.60 ms/pass`), `top_k_rows_kernel` (`1.08 ms/pass`) + `lightning_indexer` (`0.65 ms/pass`), `k_get_rows_float` (`1.12 ms/pass`), and `dsv4-hc` (`0.88 ms/pass`).
2. **Inter-Stage Host & Draft `Q4_K` Headroom (`~6.8 ms` Draft GPU + residual host gap):**
   - Before Fix 3.9, `task-2995` recorded `gap1=1.5 ms + Inject(0.46 ms) + gap2=2.7 ms + Draft(7.16 ms) + gap3=2.3 ms` alongside `87 ms` Verify; separating `ctx_dft` `Inject` vs `Draft` schedulers and compact `vsub` `top_k` cut `~2.14-3.44 ms/step`, while `Draft`'s 5 `Q4_K` layers (`[2048x6144]` at `177 us` / `128` regs / `25%` occ) account for the remaining `~2-3 ms` draft MMVQ time.
3. **Why `50 tok/s` (`< 66 ms/step` at `3.3` accepted tokens) and `1000 tok/s` Prefill Exceed Xavier Hardware Limits for `Q4_K_M`:**
   - **Decode:** Xavier's LPDDR4x sequential GPU read ceiling is **`109.7 - 112 GB/s`**. Reading `3.18 GB` of active `Q4_K_M`/`Q8_0` weights per pass physically floors a 1-pass forward at `~34.6 tok/s`, and `M=4` MoE verification reads scattered expert slices plus `2.07 GB` of `Q8_0` dense/head weights (now near peak `99.8-101.9 GB/s` on `lm_head`). Having cleared **`35.36 tok/s`** on `c8k_raw` (`39.87 tok/s` `math_chat`, `88.8-94.0 ms/step`), reaching `50 tok/s` across general text would require shrinking `Q8_0` dense/head weights (55% of decode bytes) or GPU-side suffix-lookup extension (`q8 -> q16` as in `1Cat-vLLM` to lift `mean_len` from `3.3-3.6` toward `4.5+`).
   - **Prefill (`1000 tok/s` target vs `382-391 tok/s` measured):** During `8,593`-token prefill (`25.35 s` traced = `16.21 s` active GPU kernels = `530 tok/s` kernel ceiling), MoE FP16 WMMA (`4.87 s`), `cutlass` F16 TC GEMMs (`3.04 s`), Q6_K `mul_mat_q` (`1.43 s`), FlashAttention (`1.39 s`), and `gdn_single_volta` (`0.94 s`) already saturate Tensor Cores/LSU paths for `8,593` dense-prefix tokens, plus ~`1.0-1.6 s` DFlash2 context K/V projection (`34` chunks) and cold lazy `14.08 GB` PLE table paging. Without trained TokenGate sparsity (unavailable without an external GPU rig like `ml`, which is strictly off-limits), `~382-391 tok/s` is within 27% of the raw `530 tok/s` pure-GPU prefill throughput on Xavier.
