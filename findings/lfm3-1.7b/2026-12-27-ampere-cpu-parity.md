# LFM3-1.7B Ampere & CPU Parity Checks

Model: `LFM3-1.7B-Uncensored-AD-Q4_K_M.gguf` (`lfm3 1.7B Q4_K - Medium`, 1.05 GiB, 1.73B params, dense).
Hardware: RTX 3050 Laptop GPU (`sm_86`, 3,790 MiB VRAM, CUDA 13.5) and Intel Core i5-11400H (6C/12T, AVX-512).

## 2026-12-26 CUDA Parity Check (commit `3828a387`)

`llama-bench -p 512,2048 -n 256 -r 5 -ngl 99`:

| Build | `pp512` (tok/s) | `pp2048` (tok/s) | `tg256` (tok/s) |
| --- | ---: | ---: | ---: |
| Fork default (`3828a387`, `RPW=2`) | 5462.36 +/- 47.53 | 5451.82 +/- 5.29 | 142.92 +/- 0.05 |
| Fork (`RPW=1`, `NW=2`) | 5439.01 +/- 36.00 | 5440.55 +/- 10.01 | 142.83 +/- 0.03 |
| Stock (`525dba56`) | 5423.33 +/- 52.98 | 5464.69 +/- 8.98 | 143.01 +/- 0.03 |

Result: zero regression on dense `sm_86` (`lfm3 1.7B` is dense and does not exercise `mul_mat_vec_q_moe`).

## 2026-12-27 CUDA + Pure CPU Check (build `a70200789`)

| Backend | Flags | Test | BOINC on (t/s) | BOINC off (t/s) | Delta |
| --- | --- | --- | ---: | ---: | ---: |
| CUDA | `-ngl 99 -r 5` | `pp512` | 5427.70 +/- 59.63 | 5407.82 +/- 61.85 | -0.4% |
| CUDA | `-ngl 99 -r 5` | `pp2048` | 5460.67 +/- 4.95 | 5460.60 +/- 6.13 | 0.0% |
| CUDA | `-ngl 99 -r 5` | `tg256` | 142.29 +/- 0.31 | 142.39 +/- 0.15 | +0.1% |
| CPU | `CUDA_VISIBLE_DEVICES="" -ngl 0 -t 6 -r 3` | `pp128` | 266.27 +/- 33.17 | 280.46 +/- 8.60 | +5.3% |
| CPU | `CUDA_VISIBLE_DEVICES="" -ngl 0 -t 6 -r 3` | `pp512` | 271.15 +/- 6.00 | 282.64 +/- 3.48 | +4.2% |
| CPU | `CUDA_VISIBLE_DEVICES="" -ngl 0 -t 6 -r 3` | `tg64` | 17.17 +/- 0.41 | 17.64 +/- 0.64 | +2.7% |

Notes:
- CUDA performance stays within noise of `3828a387` and stock `525dba56`.
- Suspending BOINC reduced CPU `pp128` std dev ~4x and lifted CPU prefill/decode by 2.7%-5.3%.
- CPU decode is memory-bandwidth bound (~19.9 GB/s gross file size at 1.05 GiB * 17.64 t/s).

## 2026-12-27 Production `x-67` CPU Benchmark (build `6b9382b1b`)

Hardware: Intel Core i7-13700 (Raptor Lake, 8P+8E = 16C/24T, 30 MiB L3, `performance` governor, `avx2` + `avx_vnni` + `fma` + `f16c`, no AVX-512, no CUDA), 14 GiB RAM (`0B` swap).
Build: `build-x67` (`-march=raptorlake`, `BUILD_SHARED_LIBS=OFF`, `GGML_CUDA=OFF`, `GGML_NATIVE=OFF`, `GGML_AVX2=ON`, `GGML_AVX_VNNI=ON`, `GGML_AVX512=OFF`, `GGML_FMA=ON`, `GGML_F16C=ON`, `GGML_BMI2=ON`, `GGML_OPENMP=ON`).

Note: added missing AVX-512 `#if` guards in `ggml/src/ggml-cpu/arch/x86/repack.cpp` so non-AVX-512 x86 builds compile cleanly. Shipped `libgomp.so.1` alongside static binaries.

`llama-bench -m LFM3-1.7B-Uncensored-AD-Q4_K_M.gguf -p 128,512 -n 64 -r 3`:

| Config | `pp128` (t/s) | `pp512` (t/s) | `tg64` (t/s) |
| --- | ---: | ---: | ---: |
| `-t 8` pinned P-cores (`0,2,4,6,8,10,12,14`) | **527.55 +/- 4.20** | **501.71 +/- 6.59** | **35.93 +/- 0.52** |
| `-t 8` unpinned | 512.18 +/- 14.35 | 480.22 +/- 30.11 | 35.72 +/- 0.25 |
| `-t 16` pinned 8P+8E physical | 461.57 +/- 1.30 | 460.02 +/- 1.02 | 31.15 +/- 0.08 |
| `-t 24` all logical | 493.76 +/- 20.88 | 432.04 +/- 38.12 | 29.70 +/- 0.58 |

Notes:
- ~2x faster than the dev laptop i5-11400H pure CPU (`1.88x` `pp128`, `1.78x` `pp512`, `2.04x` `tg64`).
- Effective decode bandwidth ~40.5 GB/s gross file size (1.05 GiB * 35.93 t/s); prefill ~1,736 GOP/s (`pp512`).
- P-core pinning beats `-t 16` (+15.3% decode, +10.9% `pp512`), `-t 24` (+21.0% decode, +16.1% `pp512`), and reduces prefill jitter ~4.5x vs unpinned `-t 8`.
- Production launch: `LD_LIBRARY_PATH=~/lfm3-bench taskset -c 0,2,4,6,8,10,12,14 ~/lfm3-bench/llama-server ... -t 8 -tb 8`.

