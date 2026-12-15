# Qwen4-35B-A3B DFlash2 Speculative Decoding, Volta SM72 Kernel Tuning, and 1Cat-vLLM Bottleneck Analysis (2026-12-15)

## 1. Goal and Deployed Artifact Set

Follow-up campaign on **Qwen4-35B-A3B (`qwen4exp`)** in `momonga-llama.cpp` on Jetson AGX Xavier (`sm_72` Volta, CUDA 11.4, `MAXN` clocks: CPU `2265.6 MHz`, GPU `1377 MHz`, EMC `2133 MHz`, `30,991 MiB` unified memory) with all three attachments active alongside the external DFlash2 drafter:

- Target model: `/mnt/ssd/models/recompute-20261205/gguf/Qwen4-35B-A3B-Uncensored-AD-Q4_K_M.gguf` (`qwen4exp`, 30 GDN + 10 QSA sparse attention layers, 256 experts / 8 active, `Q5_K`/`Q6_K` MoE on GDN layers, `Q4_K`/`Q5_K` MoE on QSA layers, `Q8_0` dense & `lm_head`, 14.08 GB lazy `Q5_0` `per_layer_token_embd.weight`)
- Adapter: `/mnt/ssd/models/Qwen4-35B-A3B-Uncensored-Repair-LoRA.gguf` (`output.weight.lora_a` `[2048, 8]`, `output.weight.lora_b` `[8, 248320]`, F16)
- Multimodal projector: `/mnt/ssd/models/mmproj-Qwen4-35B-A3B-F16.gguf` (858 MiB F16)
- Draft model: `/mnt/ssd/models/Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf` (230 MiB; `/mnt/ssd/models/dflash2-Qwen4-35B-A3B-Q8_0.gguf` deleted as unused after parity/speed A/B)
- Trimmed draft vocab: `/mnt/ssd/models/draft-vocab-qwen4-64k.json` (65,536 IDs of 248,320, built via `bench/build-draft-vocab.py`)

Target objectives: push `temp = 0.25` decode toward `35+ tok/s`, hold or raise `temp = 0.25` prefill/TTFT (`374.2 - 391.5 tok/s` plain), diagnose remaining bottlenecks, and document how `1CatAI/1Cat-vLLM` implements DFlash/DFlash2 and SM70 Qwen4 optimizations.

---

## 2. Headline Verified Results

All numbers below are from clean `MAXN` runs after stopping `llama-server`, `llama-embedding`, and `llama-rerank`, with `--parallel 1 --cache-ram 0 --load-mode none -c 16384 -fa on -ngl 99 -t 4 -tb 4 --poll 50 -ctk f16 -ctv f16 -ub 2048 -b 2048`.

### 2.1 Final DFlash2 Configuration (`n_max=3`, `draft-vocab-qwen4-64k.json`, `--backend-sampling`)

| Workload (`NPRED=400`, 5 reps `T=0.25` / 3 reps `T=0.0`) | Plain (`T=0.25`) | Initial DFlash2 (`v2`, `n=3`, `T=0.25`) | Final DFlash2 (`T=0.25`) | Final DFlash2 (`T=0.0` greedy) | Acceptance (`T=0.25` / `T=0.0`) |
|---|---:|---:|---:|---:|---|
| `math_chat` (coding + math) | 21.48 tok/s | 32.01 tok/s | **37.56 tok/s** (`[36.50..38.20]`) | **38.66 tok/s** (`[37.82..38.77]`) | `0.8593` (`mean_len=3.54`) / `0.9065` |
| `c8k_raw` (`prompt-8k.txt`, ~8.6k code/text) | 20.57 tok/s | 27.57 tok/s | **33.15 tok/s** (`[32.68..34.18]`, pre-`mmvf` `34.45` @ `0.841` acc) | **33.30 tok/s** (`[32.99..33.61]`) | `0.7772` (`mean_len=3.31`) / `0.7865` |
| `sb_t1` (`serverbench` session 1 turn 1, 1467 tok) | 20.88 tok/s | 23.55 tok/s | **25.71 tok/s** (`[24.25..27.90]`) | - | `0.5138` (`mean_len=2.53`) |
| `prose_chat` (Linux VM/TLB explanation) | 21.32 tok/s | 21.28 tok/s | **22.27 tok/s** (`[20.76..23.67]`) | **22.68 tok/s** (`[22.23..22.70]`) | `0.3852` (`mean_len=2.14`) / `0.3799` |
| `p2_raw` (`prompt2.txt`, raw prose) | 21.37 tok/s | 17.75 tok/s | **19.02 tok/s** (`[18.28..19.48]`) | - | `0.2857` (`mean_len=1.85`) |

- **Prefill (`cache_prompt=false`, `n_predict=1`, 3 reps):**
  - `sb_t1` (`1,467` tokens): **`375.81 tok/s`** (`3,903.5 ms` median; up from `330.59 tok/s` initial DFlash2 and faster than `360.01 tok/s` plain; `--spec-draft-n-ubatch 512` ABBA pooled `376.66` vs `375.02` at `256`).
  - `c8k_raw` (`8,593` tokens): **`382.47 tok/s`** (`22,467.1 ms` median, peak `385.66 tok/s`, vs `365.10 tok/s` initial DFlash2 and `391.52 tok/s` plain).
- **Perplexity Parity (`llama-perplexity`, `prompt-32k.txt`, `-c 256 -b 256 -ub 256 -ctk q8_0 -ctv q8_0 --chunks 8 -fa on --lora ...`):** `PPL = 2.1679 +/- 0.13497` (finite parity verified; `-b >= 1024` in `llama-perplexity` overflows unified RAM on the `1-2 GB` logits-all buffer).
- **Live Multimodal Vision (`mmproj-Qwen4-35B-A3B-F16.gguf` + 64x64 solid-red PNG, `T=0.25`):** Returned `"Red"` coherently at `26.90 tok/s` decode (`30 / 54` draft tokens accepted).
- **ServerBench Replay (`bench/serverbench_eval.py --power`, `T=0.25`):** `58.86 s` replay duration, `14,129` gross tokens (`240.05 gross tok/s`), `38.67 W` mean power, `2,239.22 J` consumed (`6.31 gross tok/J`), `p90 TTFT = 23.027 s`, `p90 TPOT = 104.3 ms` (0 qualified tokens against Cyber-Tiel TokenGate `6.0 s / 45 ms` SLA because Qwen4 lacks TokenGate token pruning on `8.6k` prompts and burst speculative steps emit `1..4` tokens per `~97 ms` step).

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

From the `nsys` trace (`task-2568`, `--backend-sampling` active) on `c8k_raw` decode (`Verify M=4`):

1. **Memory-Bandwidth Wall on Target `Verify M=4` (`90.2 ms` traced / `~80.6 ms` wall GPU):**
   - **Dense `Q8_0` MMVQ:** **`36.14 ms/pass` (`40%` of Verify GPU)**: `attn_qkv_gate` `[2048x12288]` (`9.50 ms`), `hc_up`/`attn_q` `[256x8192]`/`[2048x8192]` (`9.95 ms`), `output.weight` `lm_head` `[2048x248320]` (`6.18 ms` at `83.4-88.6 GB/s` vs `103-105 GB/s` at `M=1`), `attn_out`/`ssm_out`/`shexp` (`5.39 + 2.05 ms`), `hc_down_inject` (`2.79 ms`).
   - **MoE `Q4_K`/`Q5_K`/`Q6_K` MMVQ:** **`32.33 ms/pass` (`36%` of Verify GPU)**: `ffn_gate/up_exps` (`17.81 ms`, `74.9x`), `ffn_down_exps` (`14.52 ms`, `37.5x`). Each token routes to its own 8 of 256 experts (`~32` distinct `(expert, token)` vectors at `M=4`, reading `41-52 GB/s`).
   - Together, **MMVQ alone consumes `76%` (`68.47 ms`) of Verify GPU time**. Remaining Verify GPU work is QSA sparse attention + indexer (`~5.52 ms`), GDN (`3.84 ms`), norms/quantize/SiLU/topk (`~9.5 ms`), `dsv4-hc` (`0.89 ms`), and F32 router (moved to `MMVF` via `mmvf.cu:1138`).
2. **Inter-Stage CPU & Graph Launch Overhead (`~10-12 ms/step` remaining):**
   - Inter-burst timing (`task-2568`): `Verify_end -> Inject_start = 2.39 ms`, `Inject GPU = 0.47 ms`, `Inject_end -> Draft_start = 5.00 ms`, `Draft GPU = 7.41 ms` (`5.9-6.0 ms` un-instrumented), `Draft_end -> Verify_start = 4.26 ms`; plus `12,576` non-graph `cudaLaunchKernel` calls (`~349`/step) and `28` CUDA graph capture/destroy cycles across 36 steps because `ctx_dft` injects context features and drafts in two separate `llama_process` calls per step rather than a fused target-buffer context-store + query pipeline (as in `1Cat-vLLM`'s `DFlash2Speculator`).
3. **Why `50 tok/s` (`M=4` -> `< 66 ms/step` even at `3.3` accepted tokens) and `1000 tok/s` Prefill Exceed Xavier Hardware Limits for `Q4_K_M`:**
   - **Decode:** Xavier's LPDDR4x sequential GPU read ceiling is **`109.7 - 112 GB/s`**. Reading `3.18 GB` of active `Q4_K_M`/`Q8_0` weights per pass physically floors a 1-pass forward at `~34.6 tok/s`, and `M=4` MoE verification reads scattered expert slices (`42-52 GB/s`) plus `2.07 GB` of `Q8_0` dense/head weights (`67-89 GB/s`). Reaching `>= 35 tok/s` on mixed code already achieves `95-99 ms/step` (`37.5-38.7 tok/s` on math/code, peak `34.65` on `8k` raw); hitting `50 tok/s` across general text would require shrinking `Q8_0` dense/head weights (which are 55% of decode bytes) or fused GPU suffix-lookup extension (`q8 -> q16` to raise `mean_len` above `3.3-3.6` -> `~4.5+`) alongside fused zero-rebuild `ctx_dft` CUDA graphs.
   - **Prefill (`1000 tok/s` target vs `382-391 tok/s` measured):** During `8,593`-token prefill (`25.35 s` traced = `16.21 s` active GPU kernels = `530 tok/s` kernel ceiling), MoE FP16 WMMA (`4.87 s`), `cutlass` F16 TC GEMMs (`3.04 s`), Q6_K `mul_mat_q` (`1.43 s`), FlashAttention (`1.39 s`), and `gdn_single_volta` (`0.94 s`) already saturate Tensor Cores/LSU paths for `8,593` dense-prefix tokens, plus ~`1.0-1.6 s` DFlash2 context K/V projection (`34` chunks) and cold lazy `14.08 GB` PLE table paging. Without trained TokenGate sparsity (unavailable without an external GPU rig like `ml`, which is strictly off-limits), `~382-391 tok/s` is within 27% of the raw `530 tok/s` pure-GPU prefill throughput on Xavier.
