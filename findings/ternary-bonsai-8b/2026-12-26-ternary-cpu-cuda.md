# Ternary-Bonsai-8B (`PQ2_0`) + `PTQ1_0` CPU & CUDA Report (2026-12-26)

Hardware:
- CPU: Intel Core i5-11400H (6C/12T, Tiger Lake, AVX-512F/BW/DQ/VL/VNNI/VBMI, 48 KiB L1d/core, 1.25 MiB L2/core, 12 MiB L3, ~15.6 GB/s measured 1 GiB DRAM read ceiling).
- GPU: NVIDIA GeForce RTX 3050 Laptop GPU (`sm_86`, 3,790 MiB VRAM), CUDA 13.5.
- Model: `Ternary-Bonsai-8B-PQ2_0.gguf` (`qwen3 8B`, 36 layers, 2.03 GiB, all 254 weight tensors `PQ2_0` type 142, 145 F32 norm tensors).

## 1. Weight Ternarity Check

Sampled up to 4,096 blocks per tensor across `output.weight`, `token_embd.weight`, and layers `blk.0.*`:
- Code `+2` (`q == 3`) count was `0` in every sampled tensor.
- The checkpoint is strictly ternary `{-1, 0, +1}`, enabling lossless Microsoft BitNet `TL2` canonical 3-trit encoding.

## 2. Implementation Summary

- Core `PQ2_0` type (`GGML_TYPE_PQ2_0 = 142`, `GGML_FTYPE_MOSTLY_PQ2_0 = 128`, `LLAMA_FTYPE_MOSTLY_PQ2_0 = 141`, `_LEGACY = 142`), `block_pq2_0` (group 128, 34 B/block), ref quant/dequant, validation, and generic CPU `vec_dot`.
- CUDA `PTQ1_0` and `PQ2_0` (self-contained, no Hopper TMA or Hadamard coupling): `quantize-types.cuh`, `dequantize.cuh`, `vecdotq.cuh` (`__byte_perm` + `dp4a`), `convert.cu`, `getrows.cu`, `mmvq.cu`, `ggml-cuda.cu`.
- x86 CPU SIMD (`arch/x86/quants.c`): AVX-512VBMI/VNNI (with AVX2 fallback) `ggml_vec_dot_pq2_0_q8_0` and AVX-512BW/VNNI `ggml_vec_dot_ptq1_0_q8_0`.
- x86 CPU `4x8` repack (`repack.h`, `repack.cpp`, `arch/x86/repack.cpp`): `block_pq2_0x4` (`4x8` interleave, 136 B) for `PQ2_0` and `PTQ1_0 -> PQ2_0`, plus AVX-512VBMI/VNNI `ggml_gemv_pq2_0_4x8_q8_0` (stack buffers for `nb <= 128`, L0 prefetch, 2x4-row unroll) and `ggml_gemm_pq2_0_4x8_q8_0` (`TR=8`, factored per-block `d0`).
- Microsoft BitNet `TL2` (`GGML_CPU_PQ2_TL2=1`, opt-in): `block_tl2_x4` (116 B vs 136 B, -14.7% DRAM traffic). 42 canonical 3-trit triplets + 2 tail weights per row, direct `__mmask16` sign negation, and signed `int8` LUTs scaled to `[-42, 42]` (every `+-a0+-a1+-a2` fits in `[-126, 126]`).
- Bug fix: removed an erroneous `_mm_shuffle_ps(r, r, _MM_SHUFFLE(3, 1, 2, 0))` in `__pq2_acc_pair_reduce_ps` that swapped rows 1 and 2 of every 4-row block.

## 3. Standalone Streaming Microbenchmark (1/4 model, 6 threads)

| Format | Working set | Time (ms) | Eff. BW (GB/s) | Est. full-model (tok/s) |
| --- | ---: | ---: | ---: | ---: |
| `PQ2_0x4` (2.125 bpw, 136 B) | 439.7 MiB | 27.26 | 16.92 | 9.17 |
| **`BitNet TL2 v2 int8` (1.8125 bpw, 116 B)** | **375.1 MiB** | **22.20** | **17.72** | **11.26 (+22.8%)** |
| `BitNet PTQ1-5t` (1.75 bpw, 112 B) | 362.1 MiB | 20.02 | 18.97 | 12.49 (decode-only probe) |
| `BitNet I2_S-x4` (2.125 bpw, 136 B) | 439.7 MiB | 29.91 | 15.41 | 8.36 |

## 4. End-to-End `llama-bench` Results (`Ternary-Bonsai-8B-PQ2_0.gguf`)

| Config | `pp128` (tok/s) | `pp512` (tok/s) | `tg` (tok/s) |
| --- | ---: | ---: | ---: |
| Pure CPU baseline (scalar C, `-t 6`) | ~1.7 (`llama-cli`) | n/a | 1.87 +/- 0.01 (`tg32`) |
| Pure CPU `PQ2_0x4` (`CUDA_VISIBLE_DEVICES=""`, `-t 6`) | **44.24 +/- 2.95** | 42.39 +/- 0.70 | 8.64 +/- 0.23 (`tg64`) |
| Pure CPU `BitNet TL2 v1` (`int16` split LUT, `-t 6`) | 9.20 +/- 0.34 | n/a | 7.33 +/- 0.15 (`tg64`) |
| Pure CPU `BitNet TL2 v2` (`GGML_CPU_PQ2_TL2=1`, `int8` LUT, `-t 6`) | 16.93 +/- 0.22 | n/a | **9.33 +/- 0.38 (`tg64`, +8.0%)** |
| CUDA (`-ngl 99`, RTX 3050 Laptop) | **520.89 +/- 5.25** | n/a | **80.28 +/- 0.10 (`tg64`)** |

## 5. Thread Sweep (Pure CPU `PQ2_0x4`)

| Threads | `pp128` (tok/s) | `tg32` (tok/s) |
| ---: | ---: | ---: |
| 4 | 35.49 +/- 0.42 | 10.14 +/- 0.08 |
| **6** | **46.51 +/- 0.54** | **10.23 +/- 0.15** |
| 8 | 43.12 +/- 0.07 | 10.02 +/- 0.20 |
| 10 | 42.05 +/- 0.12 | 10.00 +/- 0.04 |
| 12 | 43.96 +/- 0.44 | 8.51 +/- 0.11 |

## 6. Closed / Negative CPU Probes

- Replacing factored `blk01`/`blk23` with `d0v*dd` inside `ggml_gemm_pq2_0_4x8_q8_0_rows<8>`: regressed `pp128` from 46.57 to 37.40 tok/s (-20%). Reverted.
- Flipping `y0` / `x` loop order in `gemm`: 438.0 vs 447.3 GOP/s (neutral).
- `Q8_K` `int32` inner accumulation with `TR=4`: 647.8 vs 824.6 GOP/s (slower due to extra weight passes > 12 MiB L3).
- `BitNet I2_S-x4` (same 136 B as `PQ2_0x4`): 29.91 vs 27.26 ms (slower).
- `BitNet TL2 v1` (`int16` split LUT): spilled L1d at `K=12288` (`tg64` 7.33 vs 8.64 tok/s). Replaced with `TL2 v2` `int8` LUT.

## 7. Optimization Campaign: Prefill & Speculative Decode (2026-12-26)

### Hardware Ceilings & Weight Entropy

- `bw2.c` 1 GiB AVX-512 DRAM read peak: `18.69 GB/s` (2 threads), `16.06 GB/s` (6 threads).
- `peak_vnni.cpp` pure `vpdpbusd zmm` peak: `850.4 GOP/s` (1T), **`4,796.8 GOP/s`** (6T), `5,429.3 GOP/s` (12T).
- Full-checkpoint sampled ternary entropy (`124,000` blocks across `output.weight`, `token_embd.weight`, `blk.{0,10,20,35}`):
  - `q0(-1)=0.3135`, `q1(0)=0.3729`, `q2(+1)=0.3136`, `q3(+2)=0.0000`, Shannon entropy **`H=1.5800 bits/w`**.
  - Theoretical lossless minimum (with fp16 scale per 128 weights): `1.705 bpw` -> `1.74 GB/token`.
  - Raw autoregressive decode ceiling at `18.69 GB/s`: **`~10.7 tok/s`**. Breaking 20 tok/s on this CPU requires speculative decoding.

### Engine Changes Implemented

1. **Shared `q64p` per-128-weight `int8` activation quantization (`ggml_pq2_0_quant_act_q64p`)**:
   - Quantizes `src1` F32 directly into duplicated 64B vectors (`[nb][4][mb][64]`) once across all threads in `forward_mul_mat` (eliminating 24x redundant per-chunk conversions and Port-5 `vbroadcasti64x4` contention).
   - Profiling (`GGML_PQ2_PROF=1` before removal) on `pp128`: `quant=31.4 ms` (1.9%), `gemm=1,355 ms` (85.4%).
2. **L1-tiled `PQ2_0x4` GEMM (`ggml_pq2_0_gemm_q64p`)**:
   - Prefill (`mb >= 16`): unpacks `KC=16` blocks x 8 output rows (`RX=2`) into L1d once per tile, runs `y0-outer` `T=4` pure `vpdpbusd` across `k=0..3` with one FP32 scale/acc per 128 weights.
   - Speculative verify (`mb=2..8`): dedicated `ggml_pq2_0_gemm_q64p_exact<MB>` single-pass streaming kernels so `n_verify=5,6,7` never trigger a second DRAM pass for `tail_rows`.
3. **x86 AVX-512 `Q1_0_4x8` repack kernels (`ggml_gemv_q1_0_4x8_q8_0`, `ggml_gemm_q1_0_4x8_q8_0`)**:
   - Uses `_mm_shuffle_epi8` 4x4 byte transpose + `_mm512_maskz_set1_epi8(m, 2)` + `vpdpbusd` to accelerate 1-bit `Bonsai-1.7B-Q1_0` drafting.
   - `Bonsai-1.7B-Q1_0` (`231.13 MiB`): `pp128` `98.56 -> 220.68 +/- 5.83 tok/s` (+123.9%), `tg64` `62.41 -> 65.90 +/- 3.44 tok/s` (+5.6%).
4. **Fixed `TL2 v2` chunk stride bug & added `ggml_tl2_gemm_q64p`**:
   - Fixed `src0_row_off` in `forward_mul_mat_one_chunk` to use `sizeof(block_tl2_x4)` (116 B) instead of `nb01` (136 B); verified exact output (`" Paris. The capital of Italy is Rome. The capital of Germany is Berlin."`).
   - Added `tl2_unpack_to_w01_w23` + `ggml_tl2_gemm_q64p`, boosting `TL2` `pp128` from `16.93 -> 69.51 +/- 0.32 tok/s` (+310%), `tg64 = 10.24 +/- 0.09 tok/s`. Scalar unpack in `tl2_unpack_to_w01_w23` is slower than `PQ2_0x4` on `mb=4` verify (`6.37` vs `18.93 tok/s`), so `GGML_CPU_PQ2_TL2` remains opt-in (`0`).

### Final `llama-bench` Progression (Pure CPU `CUDA_VISIBLE_DEVICES=""`, `-t 6`, `r=3`)

| Stage | `pp128` (tok/s) | `pp512` (tok/s) | `tg64` (tok/s) |
| --- | ---: | ---: | ---: |
| Baseline (`PQ2_0x4` fp32/k) | 44.08 +/- 0.66 | 41.88 +/- 0.99 | 8.70 +/- 0.49 |
| + L2-fit `q64p` (24x redundant quant) | 66.39 +/- 2.88 | 65.19 +/- 1.58 | 10.23 +/- 0.11 |
| + Shared `q64p` in `forward_mul_mat` | 77.08 +/- 2.20 | 73.93 +/- 0.62 | 10.25 +/- 0.03 |
| **+ `l1_youter` `T=4 RX=2 KC=16` (final)** | **83.79 +/- 3.21 (+90.1%)** | **79.50 +/- 0.93 (+89.8%)** | **10.16 +/- 0.13 (+16.8%)** |

### Non-Coding Speculative Decode Suite (`llama-server`, `T=0.25`, `n_predict=256`, `cache_prompt=false`)

Target: `Ternary-Bonsai-8B-PQ2_0.gguf`. Draft: `Bonsai-1.7B-Q1_0.gguf` (`--spec-type draft-simple`).

| Config | `essay` (t/s, acc) | `travel` (t/s, acc) | `science` (t/s, acc) | `story` (t/s, acc) | Mean `tg` (t/s) | Mean `pp` (t/s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `plain_8b` | 9.52 (-) | 10.00 (-) | 9.89 (-) | 9.94 (-) | 9.84 | 61.7 |
| **`q1_0_n4` (full vocab)** | **15.27 (0.559)** | **18.93 (0.746)** | **18.15 (0.693)** | 13.44 (0.459) | **16.45 (+67.2%)** | 48.4 |
| `q1_0_n4_v64k` (`0..65535`) | 14.21 (0.484) | 18.83 (0.709) | 16.98 (0.616) | **13.80 (0.452)** | 15.96 | 49.5 |

### Remaining Gaps

- `output.weight` (`n_vocab = 151669`, not divisible by 4) stays in `CPU_Mapped` (157 MiB) and uses `ggml_vec_dot_pq2_0_q8_0` instead of `CPU_REPACK`.
- `PTQ1_0` kernels compile and are wired up on CPU and CUDA, but no local `PTQ1_0` GGUF was available for runtime verification.

## 8. `KC=32` `uint8`-Scaled Pure `int32` Prefill & `PTQ1_r4` Probe (2026-12-26)

### `GGML_CPU_PQ2_I32_GRP=1` (opt-in, folds `d0` into `uint8` weights `{0, m_l, 2*m_l}`)

- Sampled accuracy on real `Ternary-Bonsai-8B` weights (`KC=32`): `blk.0.ffn_gate.weight` rel RMSE `1.366%`, `blk.20.attn_output.weight` `1.406%`, `blk.10.ffn_down.weight` `2.855%` (coherent prose verified on `llama-server` T=0.25 essay prompt).
- Standalone `bench_pq2_i32.cpp` (`M=128, N=12288, K=4096`, 6T): `pure_i32_grp T=4 RX=2 KC=16` **2,083.5 GOP/s** (`150.0 t/s` est pp), `pure_i32_allk T=4 RX=2` **2,582.1 GOP/s** (`185.9 t/s` est pp).
- End-to-end `llama-bench` (`CUDA_VISIBLE_DEVICES=""`, `-t 6`, `r=3`):
  - `KC=16`: `pp128 = 83.38 +/- 6.25 t/s`, `pp512 = 82.04 +/- 0.16 t/s`, `tg64 = 10.26 +/- 0.12 t/s`.
  - **`KC=32` + vectorized `bsum`**: **`pp128 = 100.58 +/- 0.26 t/s` (+128.2% vs 44.08 baseline)**, **`pp512 = 97.47 +/- 0.82 t/s` (+132.7% vs 41.88)**, `tg64 = 10.26 +/- 0.17 t/s`.

### Draft Vocab & `PTQ1_r4` Probes (Closed)

- ASCII/English draft vocab (`draft_vocab_en32k.json`, `draft_vocab_en48k.json` from Qwen3 tokenizer, 94,510 pure ASCII tokens out of 151,669) with `GGML_CPU_PQ2_I32_GRP=1`, `n_max=4`, `T=0.25`, `n_predict=256`:
  - `q1_0_n4_i32` (full vocab): mean `15.53 t/s` (`science` peak **18.87 t/s**, `acc=0.742`).
  - `q1_0_n4_en32k`: mean `14.95 t/s` (hurt acceptance across all 4 prompts).
  - `q1_0_n4_en48k`: mean `15.05 t/s` (hurt acceptance across all 4 prompts).
  - Conclusion: keep full 151k vocab for `Bonsai-1.7B-Q1_0` drafting.
- `PTQ1_r4` 5-trits/byte (`112 B` vs `136 B`, `-17.6%` DRAM, 243-state roundtrip `errs=0`) standalone streaming (`1/4` model, 6T):
  - `mb=1` decode: **`22.17 ms` (`11.28 t/s`, +20.9% vs `PQ2_0x4` `26.78 ms` / `9.33 t/s`)**.
  - `mb=5` verify: `35.69 ms` (`19.63 t/s` est) vs `PQ2_0x4` **`27.15 ms` (`23.61 t/s` est)** — `10x` `ptq1_mul_u8` is compute-bound on `mb=5`.
### Speculative Decode Thread Sweep (`Bonsai-1.7B-Q1_0`, `n_max=4`, `T=0.25`, `n_predict=256`)

| Config | Mean `pp` (t/s) | Mean `tg` (t/s) | `essay` | `travel` | `science` | `story` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `t2_td2_tb6` | 48.7 | 13.46 | 12.20 | 15.36 | 15.10 | 11.18 |
| `t3_td2_tb6` | 50.7 | 13.45 | 12.39 | 15.61 | 14.66 | 11.14 |
| `t4_td2_tb6` | 50.0 | 13.65 | 12.70 | 15.59 | 15.04 | 11.27 |
| `t4_td4_tb6` | 47.9 | 15.89 | 14.79 | 18.39 | 17.31 | 13.08 |
| `t6_td2_tb6` | 46.4 | 13.41 | 12.55 | 15.82 | 14.39 | 10.90 |
| `t6_td4_tb6` | 50.2 | 15.85 | 14.81 | 18.20 | 17.35 | 13.03 |
| **`t6_td6_tb6` (best)** | **48.4** | **16.45** | **15.27** | **18.93** | **18.15** | **13.44** |

### Practical Ceiling Check

- `Bonsai-1.7B-Q1_0` (`242 MB`) measured `15.17 ms/tok` (`65.90 t/s`) vs `15.07 ms/tok` 6-thread DRAM ceiling (`16.06 GB/s`, `99.3%`). `PQ2_0x4` `mb=5` verify in isolation is `108.6 ms` (98.6% DRAM-bound). Crossing 20 t/s mean decode on all non-coding prompts requires either a smaller/faster parallel drafter (e.g. a Qwen3-8B DFlash drafter fine-tuned on Bonsai-8B) or higher DRAM bandwidth.
