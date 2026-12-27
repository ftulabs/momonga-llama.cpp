# Qwen3.5-4B x86 AVX-VNNI Repack and Speculative Decoding on `x-67` (2026-12-27)

## Hardware and Environment

- Host: `x-67` - Intel Core i7-13700 (Raptor Lake, 8P+8E = 16C/24T, 24 MiB L2, 30 MiB L3, `performance` governor)
- ISA: `avx2`, `avx_vnni`, `fma`, `f16c`, `bmi2` (no AVX-512, no CUDA)
- Core topology: CPUs `0-15` = 8 P-cores (2 HT siblings each: `0-1`, `2-3`, ..., `14-15`, max 5.1 GHz); CPUs `16-23` = 8 E-cores (1T each, max 4.1 GHz)
- Memory: 14 GiB RAM (0B swap); measured raw AVX2 streaming read bandwidth (512 MB buffer, OpenMP):
  - `nt=6` P-cores: **47.53 GB/s**
  - `nt=8` P-cores: **47.52 GB/s**
  - `nt=4` P-cores: 45.18 GB/s
  - `nt=16` (8P+8E): 42.85 GB/s
  - `nt=24`: 41.11 GB/s
- Build: `build-x67` (`-march=raptorlake -O3`, `GGML_CUDA=OFF`, `GGML_AVX2=ON`, `GGML_AVX_VNNI=ON`, `GGML_AVX512=OFF`, `GGML_FMA=ON`, `GGML_F16C=ON`, `GGML_BMI2=ON`, `GGML_OPENMP=ON`, `GGML_CPU_REPACK=ON`, `GGML_LLAMAFILE=ON`), base commit `42f4cb036`
- Workload: `temp=0.25`, `cache_prompt=false`, 6 prompts (3 general knowledge non-coding `gk1..gk3`, 3 creative writing `cw1..cw3`), `n_predict=160`, `seed=42`, pinned P-cores `taskset -c 0,2,4,6,8,10,12,14`, `OMP_WAIT_POLICY=ACTIVE`, `-t 8 -tb 8 -b 2048 -ub 512`

## Models Tested

| File | Size | Notes |
| --- | ---: | --- |
| `Qwen3.5-4B-Q4_K_M.gguf` | 2.54 GiB (2.73 GB) | 49.9% `Q4_K` (1,361 MB), 30.8% `Q6_K` (842 MB incl. 521.5 MB tied `token_embd`), 19.0% `Q5_K` (519 MB) |
| `Qwen3.5-4B-Q4_0.gguf` | 2.40 GiB (2.58 GB) | 1,811 MB `Q4_0`, 521.5 MB `Q6_K` `token_embd`, 173 MB `Q5_K`, 59 MB `Q4_1` |
| `Qwen3.5-4B-UD-IQ3_XXS.gguf` | 1.80 GiB (1.95 GB) | No x86 repack GEMM |
| `drafts/qwen3.5-4b-dflash2-Q4_K_M-d2t98k-Q4_0.gguf` | 580 MB | `oneiron-dev/Qwen3.5-4B-DFlash2-GGUF`, trimmed 98K `Q4_0` head |
| `drafts/qwen3.5-4b-dflash2-Q4_0-mix.gguf` | 501 MB | Full 248K vocab |
| `drafts/mtp-Qwen3.5-4B-Q4_0.gguf` | 417 MB | `ggml-org/Qwen3.5-4B-GGUF` native MTP |

## Physical Hardware Ceilings (`x-67`)

- **Plain decode RAM bandwidth ceiling** (at measured 47.52 GB/s read BW, zero non-matmul overhead):
  - `Q4_K_M` (2.73 GB): **17.41 t/s** max (achieved `14.20 t/s` = 81.6%)
  - `Q4_0` (2.58 GB): **18.42 t/s** max (achieved `15.22 t/s` = 82.6%; `q4_0` kernel at **44.04 GB/s** = 92.7% of raw BW)
- **DFlash2 decode RAM bandwidth ceiling** (`Q4_0` 2.58 GB + `d2t98k-Q4_0` 0.61 GB = 3.19 GB/step):
  - Zero-compute floor: **67.1 ms/step**
  - Reaching 40.0 t/s requires ~2.68 accepted tokens/step at zero compute overhead; measured `n_max=3` average was 2.31 tokens/step (~2.70 GK, ~1.95 CW).
- **Prefill compute ceiling (`1000 t/s` bare compute, no TokenGate):**
  - Body params excluding `token_embd` (`lm_head`): 3.55B params = **7.10 GOP/token**
  - 1000 t/s requires **7.10 TOP/s**. On i7-13700 (no AVX-512), theoretical `VPDPBUSD` peak is ~4.6-4.8 TOP/s on 8 P-cores and ~6.5-6.8 TOP/s across all 16 cores (8P+8E). Thus 1000 t/s bare compute exceeds the CPU's instruction ceiling.

## Changes Implemented

1. `ggml/src/ggml-cpu/arch/x86/repack.cpp`:
   - Added native AVX-VNNI `gemv_q4_K_8x8_q8_K_avxvnni` (prefetch `b+3`, `vpermq 0xD8`, direct `dpbusd`, no LUT/shuffle bloat): `Q4_K` decode `40.26 -> 42.29 GB/s` (+5.0%).
   - Optimized `gemm_q4_K_8x8_q8_K_avxvnni_tile<4/2/1>`: folded min accumulator into `acc_rows`, replaced `vpermd` with `vpermq 0xD8`, added `nrp=2` tile for `M=8` verify: `Q4_K` `pp512` `1,201 -> 1,137 ms` (+5.7%).
   - Added AVX-VNNI `gemv/gemm_q5_K_8x8_q8_K_avxvnni` (`nrp=4/2/1`): `Q5_K` `pp512` `577 -> 444 ms` (+30.0%).
   - Added AVX-VNNI `gemv/gemm_q6_K_8x8_q8_K_avxvnni` (`nrp=4/2/1`): `Q6_K` `pp512` `331 -> 290 ms` (+14.0%).
   - Added native unsigned AVX-VNNI `gemv/gemm_q4_0_8x8_q8_0_avxvnni` (`^ 0x88` + `dpbusd` - `8 * q8_sum32`, hoisted `q8s8`/`ad` per `y`-tile, `nrp=4/2/1`): `Q4_0` `pp512` `140.43 -> 184.24 t/s` (+31.2%), `pp2048` `108.04 -> 168.01 t/s` (+55.5%), `q4_0` decode at 44.04 GB/s.
2. `ggml/src/ggml-cpu/repack.cpp` & `arch-fallback.h`:
   - Enabled `q5_K_8x8_q8_K` and `q6_K_8x8_q8_K` (`ne[1] <= 65536`) for AVX2 + AVX-VNNI (non-AVX-512), skipping vocab/lm_head so `token_embd.weight` keeps faster non-repacked `vec_dot` during decode.
   - Added opt-in `GGML_CPU_REPACK_CHUNK_SCALE` (default `4`, upstream default).
3. `ggml/src/ggml-cpu/ggml-cpu.c`:
   - Added opt-in `GGML_CPU_OP_TIME` per-op/per-quant timer (off by default).

## Kernel Benchmark Progression (`llama-bench`, `-t 8` pinned P-cores)

| Build | Model | `pp512` (t/s) | `pp2048` (t/s) | `tg64` (t/s) | Notes |
| --- | --- | ---: | ---: | ---: | --- |
| `6b9382b1b` | `Q4_K_M` | 203.06 +/- 0.11 | 149.01 +/- 0.82 | 13.76 +/- 0.12 | Initial baseline |
| `v2` (`42f4cb036`) | `Q4_K_M` | 201.46 +/- 2.01 | - | 14.20 +/- 0.02 | Clean baseline |
| `v3` (`nrp=1` only) | `Q4_K_M` | 191.35 +/- 1.65 | 139.20 +/- 0.23 | 13.67 +/- 0.06 | Negative probe: 4-row tile lost weight reuse |
| `v4` (`nrp=4/2/1`) | `Q4_K_M` | **226.20 +/- 0.66** | **162.98 +/- 3.95** | 13.49 +/- 0.05 | +12.3% `pp512`, +9.4% `pp2048` |
| `v5` (`vpermq` + `b+3`) | `Q4_K_M` | 225.67 (OP_TIME) | 160.97 +/- 0.50 | 13.65 +/- 0.07 | 8P+8E `-t 16`: 170.92 t/s (vs 154.59 `v2`) |
| `v7` (skip vocab repack) | `Q4_K_M` | 223.38 +/- 1.24 | 160.74 +/- 0.37 | 13.93 +/- 0.06 | Recovered decode after skipping `token_embd` repack |
| `v5` (old `Q4_0` LUT) | `Q4_0` | 140.43 +/- 1.25 | 108.04 +/- 0.01 | 15.16 +/- 0.00 | Before native unsigned AVX-VNNI `Q4_0` |
| `v6` (unsigned `Q4_0`) | `Q4_0` | 183.18 +/- 3.07 | 134.26 +/- 0.08 | 14.97 +/- 0.09 | +30.4% `pp512`, +24.3% `pp2048` |
| `v7` (hoisted `q8s8`/`ad`) | `Q4_0` | **184.24 +/- 1.79** | **168.01 +/- 0.39** | **15.22 +/- 0.07** | **+55.5% `pp2048` vs old `Q4_0`**, +12.8% vs baseline `Q4_K_M` |
| `v5` | `UD-IQ3_XXS` | 128.90 +/- 0.16 | 123.73 +/- 0.16 | 16.37 +/- 0.05 | No x86 repack GEMM |

## Per-Op Breakdown (`GGML_CPU_OP_TIME=1`, `Q4_K_M`, `pp512` / `tg64`)

| Quant / Op | `v2` `pp512` (ms) | `v4` `pp512` (ms) | `v5` `pp512` (ms) | `v2` `tg64` (ms / GB/s) | `v3` `tg64` (ms / GB/s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `q4_K` (1,361 MB) | 1,201.34 | 1,139.54 | **1,136.71** | 33.80 / 40.26 | **32.19 / 42.29** |
| `q5_K` (519 MB) | 576.82 | 446.51 | **443.54** | **12.06 / 43.05** | 12.98 / 39.98 |
| `q6_K` (842 MB; 310 MB pp) | 330.98 | **290.35** | 290.36 | **19.08 / 44.12** | 21.38 / 39.38 |
| `GATED_DELTA_NET` (24x) | 157.66 | 157.39 | 156.37 | 1.25 | 1.20 |
| `FLASH_ATTN_EXT` (8x) | 53.26 | 49.96 | - | 0.13 | 0.12 |

## Speculative Decoding Results (`temp=0.25`, 6 GK/CW Prompts, `cache_prompt=false`)

Key discovery: `block_q8_Kx4` only activates the AVX-VNNI `gemm_*_8x8_q8_K` path for exact multiples of `M=4` (`n_max=3` -> `M=4`, `n_max=7` -> `M=8`). Non-multiples (`n_max=2, 4, 5`) spill leftover rows into `gemv`, adding ~40-50 ms/step.

| Build | Target | Method / Drafter | `n_max` | `AVG tg` (t/s) | GK avg | CW avg | `pp` (t/s) | `ttft` (ms) | Acceptance |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `v2` | `Q4_K_M` | Plain | - | 14.05 | 14.16 | 13.94 | 136.74 | 250.1 | - |
| `v4` | `Q4_K_M` | DFlash2 `d2t98k-Q4_0` | 2 (`M=3`) | 14.96 | 16.52 | 13.40 | 152.26 | 224.8 | 493/912 (54.1%) |
| `v4` | `Q4_K_M` | DFlash2 `d2t98k-Q4_0` | **3 (`M=4`)** | **21.77** | 24.64 | 18.90 | 147.55 | 231.0 | 514/1309 (39.3%) |
| `v4` | `Q4_K_M` | DFlash2 `d2t98k-Q4_0` | 4 (`M=5`) | 18.54 | 21.02 | 16.05 | 148.50 | 229.5 | 543/1616 (33.6%) |
| `v4` | `Q4_K_M` | DFlash2 `d2t98k-Q4_0` | 5 (`M=6`) | 16.68 | 20.50 | 12.85 | 144.17 | 236.0 | 560/1929 (29.0%) |
| `v4` | `Q4_K_M` | DFlash2 `d2t98k-Q4_0` | 7 (`M=8`) | 20.12 | 24.22 | 16.02 | 151.62 | 225.1 | 543/2824 (19.2%) |
| `v5` | `Q4_K_M` | DFlash2 `Q4_0-mix` (248K) | 3 (`M=4`) | 20.28 | 23.10 | 17.46 | 158.43 | 216.5 | 515/1308 (39.4%) |
| `v4` | `Q4_K_M` | MTP `Q4_0` | 1 (`M=2`) | 16.18 | 16.90 | 15.47 | 147.74 | 231.2 | 402/548 (73.4%) |
| `v4` | `Q4_K_M` | MTP `Q4_0` | 2 (`M=3`) | 15.20 | 16.62 | 13.78 | 150.31 | 227.4 | 504/891 (56.6%) |
| `v4` | `Q4_K_M` | MTP `Q4_0` | **3 (`M=4`)** | **19.87** | 22.00 | 17.74 | 146.86 | 232.2 | 526/1266 (41.5%) |
| `v4` | `Q4_K_M` | MTP `Q4_0` | 4 (`M=5`) | 16.82 | 19.38 | 14.25 | 143.85 | 236.8 | 552/1586 (34.8%) |
| `v5` | `UD-IQ3_XXS` | DFlash2 `d2t98k-Q4_0` | 3 (`M=4`) | 11.55 | 12.84 | 10.26 | 75.48 | 451.8 | 519/1294 (40.1%) |
| `v5` | `Q4_0` | DFlash2 `d2t98k-Q4_0` | 3 (`M=4`) | 24.25 | 27.52 | 20.98 | 105.45 | 323.6 | 537/1228 (43.7%) |
| `v6` | `Q4_0` | DFlash2 `d2t98k-Q4_0` | 3 (`M=4`) | 24.81 | 28.14 | 21.48 | 128.17 | 266.1 | 537/1228 (43.7%) |
| `v6` | `Q4_0` | DFlash2 `d2t98k-Q4_0` | 7 (`M=8`) | 23.55 | 28.78 | 18.32 | 129.82 | 262.9 | 573/2577 (22.2%) |
| **`v7`** | **`Q4_0`** | **DFlash2 `d2t98k-Q4_0`** | **3 (`M=4`)** | **25.06-26.08** | **28.45-29.65** | **21.67-22.51** | **155.84-185.00** | **184.3-218.7** | **537/1228 (43.7%)** |
| **`v7`** | **`Q4_0`** | **DFlash2 `d2t98k-Q4_0`** | **7 (`M=8`)** | 23.34 | **29.52** (`31.09` `gk1`) | 17.16 | 167.52 | 205.2 | 573/2577 (22.2%) |

## Coding Prompts (`v7` `Q4_0`, `temp=0.25`, `n_predict=200`, `cache_prompt=false`)

Prompts: `code1` (Python LRU cache with OrderedDict), `code2` (C++17 binary search returning `std::optional<size_t>`), `code3` (SQL CTE + window function top-3 per department).

| Arm | `code1` (t/s) | `code2` (t/s) | `code3` (t/s) | `AVG tg` (t/s) | `pp` (t/s) | `ttft` (ms) | Acceptance |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `q40_plain` | 15.36 | 15.41 | 15.41 | 15.39 | 187.78 | 220.4 | - |
| `q40_df2_n3` (`M=4`) | 36.88 | 31.53 | 36.63 | 35.01 (2.27x) | 179.02 | 232.8 | 412/552 (74.6%) |
| `q40_df2_n7` (`M=8`) | **40.82** | **32.52** | **43.16** | **38.83 (2.52x)** | 165.35 | 253.4 | 470/874 (53.8%) |

## 8 vs 16 P-Core Threads A/B (`llama-bench-v7`, `-r 3`, `b=2048`)

Comparing 8 physical P-cores (`taskset -c 0,2,4,6,8,10,12,14 -t 8`) vs 16 HT threads (`taskset -c 0-15 -t 16`), `OMP_WAIT_POLICY=ACTIVE`.

| Model | Pinning | Threads | `ub` | `pp512` (t/s) | `pp2048` (t/s) | `tg64` (t/s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `Q4_K_M` | `0,2,4,6,8,10,12,14` | 8 | 512 | **226.18 +/- 0.51** | 172.27 +/- 3.94 | **13.95 +/- 0.07** |
| `Q4_K_M` | `0-15` (HT) | 16 | 512 | 181.21 +/- 1.35 | 174.69 +/- 0.83 | 13.91 +/- 0.02 |
| `Q4_K_M` | `0-15` (HT) | 16 | 256 | 182.15 +/- 1.09 | **176.68 +/- 0.67** | 13.88 +/- 0.10 |
| `Q4_0` | `0,2,4,6,8,10,12,14` | 8 | 512 | 185.97 +/- 0.95 | 177.82 +/- 0.44 | **15.41 +/- 0.04** |
| `Q4_0` | `0-15` (HT) | 16 | 512 | 185.28 +/- 0.60 | 178.00 +/- 0.57 | 14.94 +/- 0.07 |
| `Q4_0` | `0-15` (HT) | 16 | 256 | **186.44 +/- 0.28** | **180.00 +/- 0.45** | 14.91 +/- 0.04 |

Result: 8 physical P-cores beat 16 HT threads by +24.8% on `Q4_K_M` `pp512` and +3.1% on `Q4_0` `tg64`, while `t16` is flat or +1-2.6% on `pp2048`.

## Concurrent `-np 4` Batching A/B (4-Category Suite, `v7`)

All 4 categories sent concurrently (`gk` 33 tok, `rag` 214 tok, `cw` 42 tok, `code` 43 tok; `pp_tot=332`, `n_predict=160`, `temp=0.25`, `seed=42`, `cache_prompt=false`, `-c 8192 --kv-unified --cont-batching --flash-attn on --cache-type-k q8_0 --cache-type-v q8_0 --cache-ram 0 -b 2048 -ub 512`, `OMP_WAIT_POLICY=ACTIVE`). 1 warmup + 1 measured burst per arm.

| Arm | `agg_e2e` (t/s) | `avg_tg` (t/s) | `avg_ttft` (ms) | `wall` (s) | `pred_tot` | Acceptance |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `Q4_K_M` `t8` plain | 39.23 | 10.47 | 1060.7 | 16.31 | 640 | - |
| `Q4_K_M` `t16` plain | 38.95 | 10.37 | 1024.8 | 16.43 | 640 | - |
| `Q4_K_M` `t8` MTP `n_max=3` | 41.61 | 13.69 | 1149.5 | 15.38 | 640 | 388/730 (53.2%) |
| `Q4_K_M` `t8` DFlash2 `d2t98k-Q4_0` `n_max=3` | **43.53** | **14.24** | 1497.5 | **14.70** | 640 | 385/741 (52.0%) |
| `Q4_0` `t8` plain | 39.58 | 10.97 | 1023.3 | 15.62 | 618 | - |
| `Q4_0` `t8` MTP `n_max=3` | 42.72 | 14.32 | 1054.4 | 14.47 | 618 | 373/717 (52.0%) |
| **`Q4_0` `t8` DFlash2 `d2t98k-Q4_0` `n_max=3`** | **44.88** | **14.60** | 1318.3 | **14.26** | 640 | **386/739 (52.2%)** |

Per-category `tg` (t/s) on best `-np 4` arms:
- `Q4_K_M` `t8` MTP `n_max=3`: `gk=11.04`, `rag=16.76` (74.7% acc), `cw=10.64`, `code=16.34` (73.0% acc)
- `Q4_K_M` `t8` DFlash2 `n_max=3`: `gk=11.96`, `rag=15.52` (68.8% acc), `cw=12.05`, `code=17.44` (75.9% acc)
- `Q4_0` `t8` MTP `n_max=3`: `gk=11.46`, `rag=18.14` (75.9% acc), `cw=11.31`, `code=16.39` (67.5% acc)
- `Q4_0` `t8` DFlash2 `n_max=3`: `gk=12.64`, `rag=17.32` (74.7% acc), `cw=12.71`, `code=15.75` (75.3% acc)

Notes:
- `-np 4` multiplies per-machine aggregate throughput by ~2.8x (plain) to ~3.2x (DFlash2 `Q4_0`, 44.88 t/s vs ~14.05 t/s plain `-np 1`) while keeping per-user decode at 14-15 t/s avg.
- DFlash2 beat MTP on aggregate `agg_e2e` throughput at `-np 4` (+4.6% on `Q4_K_M`, +5.1% on `Q4_0`), but incurred higher burst `avg_ttft` (+348 ms on `Q4_K_M`, +264 ms on `Q4_0`).
- `t8` (`0,2,4,6,8,10,12,14`) beat `t16` (`0-15`) slightly on `Q4_K_M` `-np 4` plain throughput (39.23 vs 38.95 t/s).
- On `Q4_0` plain and MTP arms, `gk` hit EOS early (`pred=138` vs `160`, so `pred_tot=618` vs `640`).

## Notes

- Going forward, standard benchmark suite covers 4 categories: general knowledge, RAG, creative writing, and coding.
- Use `--spec-draft-n-max 7` for coding/predictable structured text (`38.83 t/s` coding avg, `29.52 t/s` GK avg) and `--spec-draft-n-max 3` for creative writing / mixed chat (`25.06-26.08 t/s` GK+CW avg).
- Trimmed draft vocab (`d2t98k-Q4_0`) beats full-vocab `Q4_0-mix` by +7.3% at identical acceptance (39.3% vs 39.4%).
- `DFLASH2_DRAFT_TEMP` (`0.10/0.50/1.00`) showed identical `537/1228` acceptance counts across all values on `v7 Q4_0` (first cold-turbo run hit 26.08 t/s vs 25.07-25.08 warm).
- Hybrid `8P+8E` (`-t 16`) improved from 154.59 to 170.92 t/s with `v5`, but remained below 8 P-cores (226 t/s) across `GGML_CPU_REPACK_CHUNK_SCALE=4/16/32`.
- `qwen3.5-4b-dflash2-Q4_0_D2-d2t65k-Q4_0.gguf` was no longer available at the upstream HF URL.
- Production launch for best decode (`Q4_0` + DFlash2 `d2t98k-Q4_0`):
  `LD_LIBRARY_PATH=~/lfm3-bench OMP_WAIT_POLICY=ACTIVE taskset -c 0,2,4,6,8,10,12,14 ~/lfm3-bench/llama-server-v7 -m ~/lfm3-bench/Qwen3.5-4B-Q4_0.gguf -md ~/lfm3-bench/drafts/qwen3.5-4b-dflash2-Q4_K_M-d2t98k-Q4_0.gguf --spec-type draft-dflash2 --spec-draft-n-max 3 --spec-draft-p-min 0.0 -t 8 -tb 8 -td 8 -b 2048 -ub 512 --cache-ram 0`
