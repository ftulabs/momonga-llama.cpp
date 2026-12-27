# Momonga llama.cpp - Experimental Findings Index

This directory archives empirical findings, telemetry logs, profiling audits, and A/B benchmark
evaluations conducted on edge acceleration platforms (NVIDIA Jetson AGX Xavier, Volta sm_72).

Every finding here represents measured facts on real hardware, following the measurement discipline
defined in [AGENTS.md](../AGENTS.md) and synthesized in [OPTIMIZATION-GUIDE.md](../OPTIMIZATION-GUIDE.md).

---

## Architecture Directories

Findings are partitioned by model architecture and workload:

### 1. [`cyber-tiel-qwen35moe/`](cyber-tiel-qwen35moe/) (Goal Reached)
Complete engineering record (58 dated reports, October 14 - November 8, 2026) for the
**Cyber-Tiel-Coder-35B-A3B / Qwen3.5-35B-A3B** hybrid Recurrent-Attention MoE architecture.
- **Milestone Reached:**
  - **43.08 - 43.97 tok/s speculative decode** (and **47.5 - 48.4 tok/s** steady-state generation) at draft acceptance 0.968 - 0.975.
  - **2,025 - 2,070 tok/s long-context prefill** (TTFT 4.79 s at 9.6k, 11.15 s at 22.1k tokens) via decoupled TokenGate.
  - **262,144 context allocation (`-c 262144`)** with 4.4 GB free RAM headroom.
  - Multimodal vision projector integration (BF16 Ornith / Qwen-VL mmproj).
- **Index:** See [cyber-tiel-qwen35moe/README.md](cyber-tiel-qwen35moe/README.md) for the full catalog of 58 dated reports.

### 2. [`zerank-2/`](zerank-2/) (Active Production Reranker)
Complete engineering record for the **ZeroEntropy `zerank-2-reranker`** (4.0B dense Qwen3 causal cross-encoder).
- **Milestone Reached:**
  - **177.87 ms median document latency** (1,780 ms for 10-document batch).
  - **223.7 tokens/sec** end-to-end throughput across HTTP `/rerank`.
  - **100.0% Top-1 accuracy** on cross-domain multi-document ranking.
  - **Edge Economic Objective:** 28.73 W, 7.80 Tokens/Joule, 0.195 Docs/Joule (ServerBench).
  - Zero-copy view projection on target token 9454 (`"Yes"`), saving 160,000x LM head compute/buffer waste (~400 MB DRAM read and 640 MiB buffer per pass).
  - Unlocked Volta Tensor Core HMMA and GQA flash attention on sm_72 (cc 720).
- **Report:** [zerank-2/2026-11-10-zerank-2-causal-reranker-optimization.md](zerank-2/2026-11-10-zerank-2-causal-reranker-optimization.md).

### 3. [`k2-horizon/`](k2-horizon/) (Dense 4B/5B Volta Optimization Complete)
Engineering record for **K2-Horizon 4B Q4_K_M** (36-layer dense transformer, 5.06B params, grouped RMSNorm, 250k vocab):
- **Milestone Reached:**
  - **30.61 +/- 0.19 tok/s decode** (+34.8% vs 22.71 baseline; `29.60 tok/s` server `-t 2 -tb 2 -bs` median; `ffn_gate/up` at 97.7-98.9 GB/s, `Q6_K` `lm_head` cut `5.93 -> 5.55 ms` via `64`-reg `16` blocks/SM, `RMS_NORM+MUL+ADD` fusion, direct `src1` `q8_1` cache, PR `#29796` sync skip).
  - **771.66 +/- 4.19 tok/s prefill (`pp2048`)** (+44.8% vs 533.06 baseline; `729.59 +/- 8.24` `pp512` `-ub 1024`; `672.2 tok/s` server prefill) via 4-warp vectorized `dequantize_block_q4_K<half>`, Volta deep-K `cublasGemmEx ALGO4/5/6`, `src1` `f16` cache, `float4` contiguous GLU, and right-sized `rope.cu` `block_y`.
  - Native `f16` KV cache beats `q8_0` KV across all depths `0..16384` (**`17.55`** vs coalesced **`14.06 tok/s`** at 16k via PR `#30792`; exact `PPL = 2.5997 +/- 0.04012`).
  - **Report:** [k2-horizon/2026-11-18-k2-horizon-4b-optimization.md](k2-horizon/2026-11-18-k2-horizon-4b-optimization.md).

### 4. [`audio-cpp/`](audio-cpp/) (Edge TTS Optimization Complete)
Engineering record for upstream `audio.cpp` CUDA acceleration on Jetson AGX Xavier (`sm_72`, CUDA 11.4), covering **VieNeu-TTS v3 Turbo** (`vieneu_v3_turbo`) and **Qwen3-TTS 0.6B Base** (`qwen3_tts`):
- **Milestone Reached:**
  - **VieNeu-TTS v3 Turbo:** `1,235.49 -> 769.62 ms` warm greedy median (**`8.771x RT`**, peak `8.889x RT`, **1.605x** speedup, `SNR=44.9dB`, `corr=0.999984`, `dur_diff=0.0s`; `20.23 W` active, `0.433 audio-s/J`).
  - **Qwen3-TTS 0.6B Base:** `7,700.28 -> 4,112.07 ms` warm greedy median (**`2.101x RT`**, `W4b3` `4,084.70 ms` / `2.115x RT`, peak `2.126x RT`, **1.873x** speedup, `SNR=44.06dB`, `corr=0.99998`, `dur_diff=0.0s`; `30.03 W` active, `0.070 audio-s/J`).
  - Volta `[700, 750)` unlock, F16 speech decoders & KV + 256B alignment, `fattn-vec` Volta bypass, tiled `im2col`/`col2im-1d` + `ggml_col2im_1d_trim` + vectorized `snake`, 4-acc bit-exact `mul_mat_vec_q8_0_volta_1w`, fused greedy `CodePredictorGraph`, and Unsloth Studio live HTTP verification.
- **Report:** [audio-cpp/2026-11-27-xavier-audio-cpp-tts-optimization.md](audio-cpp/2026-11-27-xavier-audio-cpp-tts-optimization.md).

### 5. [qwen4-35b-a3b/](qwen4-35b-a3b/) (Qwen4-35B-A3B Hybrid GDN+QSA+DFlash2+Vision+LoRA Complete)
- **Baseline -> Final:** Decode `18.51 -> 40.90 tok/s` math/code (`40.38 T=0`, pooled `ABBA 42.62`), `34.91-36.88 tok/s` 8k code (`36.98 T=0`), `27.27-28.21 tok/s` ServerBench t1, `43.42 tok/s` out-of-64K Vietnamese (`2.95x` vs `14.70` static 64K) (`DFlash2-Q4_K_M`, `n_max=3`, `draft-vocab-qwen4-64k.json` + `1,024` dynamic tail, `--backend-sampling`, `--cache-ram 0`); Plain decode `21.73 tok/s` (`T=0`) / `21.25 tok/s` (`T=0.25`); Prefill `221 -> 366.0-387.9 tok/s` (DFlash2) / `391.5 tok/s` (plain); Live Vision F16 (`"Red"`, `29.43 tok/s`, `31/51` acc) & Repair LoRA verified; `PPL = 2.1655 +/- 0.13580`; ServerBench `247.59 gross tok/s`, `39.07 W`, `2,186.69 J` (`6.46 gross tok/J`).
- **Key Wins:** Auto CPU lazy-mmap (`per_layer_token_embd.weight`), BF16 `conv2d-dw`, Volta `sm_72` `kv_rows` QSA FlashAttention, small-K `mmvf` for `output.weight.lora_b`, `dsv4-hc` & `moe-weighted-reduction` `vec4`, 2D super-tiled `concat` shared-memory transpose, Volta FP16 WMMA MoE v3 (`Q4_K >= 24`, `Q5_K >= 32`), Volta FP16 `gdn_single_volta<32, 32>` (`1.74x`), `MUL_MAT_ID` `q8_1` cache, eager `cublas_handle()`, MoE unfusion + selective `volta_should_halve`, `-t 4 -tb 4 --poll 50 -ctk f16 -ctv f16`.
- **Key Wins (DFlash2 + SM72):** Added `qwen4exp.cpp` `hc_mixed` DFlash tap, `mmvq.cu` `i`-outer/`j`-inner & Turing `rpb=4` / `Q8_0 M=2..4 nwarps=2` (`99.8 GB/s`) / `Q4_K M=2..4 nwarps=1` (`-8.8..-19.7%` kernel) / MoE 2-row sub-warp (`c_rows_per_warp=2, nw=2`, `32.32 -> 29.00 ms/pass`, `-10.3%`), `BF16`/`F32` prefill F16 TC routing, `mmvf.cu` Volta `F32 ne11<=4` + `BF16` cast hoist + `F32=64`/`BF16=32` (`-19.1%`), `top_k_rows_kernel` block-shared rank precompute (`-73.0%`), `Q6_K sc_base` fix, auto `n_ubatch=256` cap, SWA draft prefill `Inject` skip, `ctx_dft` `is_embd` `gf_res_key` + auto `sched_per_size`, compact `vsub` `top_k` (`dflash2.cpp`) + `1,024`-slot dynamic prompt/LRU `vsub` tail, fused `ggml_internal_dflash2_conv` (`274 -> 184` Draft kernels), `--backend-sampling`, and `--cache-ram 0`.
- **Reports:** [qwen4-35b-a3b/README.md](qwen4-35b-a3b/README.md), [qwen4-35b-a3b/2026-12-14-qwen4-35b-a3b-optimization.md](qwen4-35b-a3b/2026-12-14-qwen4-35b-a3b-optimization.md), [qwen4-35b-a3b/2026-12-15-qwen4-dflash2-and-volta-optimization.md](qwen4-35b-a3b/2026-12-15-qwen4-dflash2-and-volta-optimization.md), [qwen4-35b-a3b/2026-12-15-dflash2-conv-swa-and-vsub-tail.md](qwen4-35b-a3b/2026-12-15-dflash2-conv-swa-and-vsub-tail.md), [qwen4-35b-a3b/2026-12-15-moe-subwarp-mmvf-and-topk-rows.md](qwen4-35b-a3b/2026-12-15-moe-subwarp-mmvf-and-topk-rows.md), [qwen4-35b-a3b/2026-12-20-huihui-qwen4-q8-k256-and-q4k-moe-nw4.md](qwen4-35b-a3b/2026-12-20-huihui-qwen4-q8-k256-and-q4k-moe-nw4.md), and [qwen4-35b-a3b/2026-12-25-huihui-qwen4-overnight-optimization.md](qwen4-35b-a3b/2026-12-25-huihui-qwen4-overnight-optimization.md) (Huihui `UD-Q4_K_M`, 13 local commits `9a6a77c1`..`90fe32bd`: `31.46 tok/s` seeded / `30.05` unseeded 6-prompt GK/CW decode, `506.46 tok/s` `p2k_raw` / `501.05 tok/s` `c8k_raw` bare-compute prefill, `PPL 7.1124 -> 7.0976`, ServerBench `299.22 gross tok/s`, `1,757.37 J`, `8.04 gross tok/J`).

### 6. [`lfm3-1.7b/`](lfm3-1.7b/) (Ampere + CPU Parity Checks & Production `x-67`)
- **Report:** [lfm3-1.7b/2026-12-27-ampere-cpu-parity.md](lfm3-1.7b/2026-12-27-ampere-cpu-parity.md) (`LFM3-1.7B-Uncensored-AD-Q4_K_M.gguf` RTX 3050 Laptop `sm_86` parity vs stock, pure CPU i5-11400H, and production `x-67` i7-13700 Raptor Lake benchmarks).

### 7. [`qwen3.5-4b/`](qwen3.5-4b/) (Production `x-67` CPU Benchmark & AVX-VNNI + DFlash2/MTP)
- **Reports:** [qwen3.5-4b/2026-12-27-x67-cpu-bench.md](qwen3.5-4b/2026-12-27-x67-cpu-bench.md) (`Qwen3.5-4B-Q4_K_M.gguf` baseline on production `x-67` i7-13700 Raptor Lake, AVX2 + AVX-VNNI, no AVX-512) and [qwen3.5-4b/2026-12-27-x67-avxvnni-dflash2-mtp.md](qwen3.5-4b/2026-12-27-x67-avxvnni-dflash2-mtp.md) (native AVX-VNNI `Q4_0`/`Q4_K`/`Q5_K`/`Q6_K` 8x8 repack kernels + DFlash2/MTP speculative decoding: `Q4_0` `pp2048` `108.04 -> 168.01 t/s` `+55.5%`, `Q4_K_M` `pp512` `201.46 -> 226.20 t/s` `+12.3%`, `Q4_0` + DFlash2 `d2t98k-Q4_0` `n_max=3` `25.06-26.08 t/s` avg / `31.09 t/s` `gk1` peak at `n_max=7`, `ttft 218.7-184.3 ms`).

### 8. Future Architectural Campaigns
Future model investigations (e.g., dense architectures like Qwen 2.5 / 3.8 27B, DeepSeek MoE, Gemma, or multimodal models) should create their own subfolder under `findings/<model-architecture>/` following the template and guidelines in [OPTIMIZATION-GUIDE.md](../OPTIMIZATION-GUIDE.md).

---

## Cross-Model References

- [references.md](references.md): Upstream and external repository comparisons, build recipes, and toolchain versions.
- [../OPTIMIZATION-GUIDE.md](../OPTIMIZATION-GUIDE.md): The unified cross-architecture optimization playbook.
- [../KNOWN-GOOD.md](../KNOWN-GOOD.md): The verified production configuration.
- [../FINDINGS.md](../FINDINGS.md): Executive summary and chronological index.
- [../AGENTS.md](../AGENTS.md): Operational rules, measurement discipline, and tool traps.
