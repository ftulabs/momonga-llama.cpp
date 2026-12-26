# AGENTS.md - single source of truth for momonga-llama.cpp

This is `ftulabs/momonga-llama.cpp`, a fork of [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp).
All active optimization rules, repo state, verified measurements, build recipes, hardware quirks,
and the roadmap live in this file. Raw dated experiment reports remain archived in `findings/`.
Do not recreate duplicated top-level docs (`KNOWN-GOOD.md`, `FINDINGS.md`, `TODO.md`, `HANDOFF.md`,
`OPTIMIZATION-GUIDE.md`, `JETSON-XAVIER.md`).

Upstream contribution rules in `ggml-org/llama.cpp` do not apply here. Follow the rules below.

---

## 1. Current State (updated 2026-12-26)

- **Branch / Remote:** `master` tracking `origin` (`ftulabs/momonga-llama.cpp`).
- **Upstream sync base:** Merged through `upstream/master` commit `525dba56` (`b13719`, 445 commits) in
  `d80b51aa`, with newly added upstream CI workflows stripped in `d8995d8e`.
- **Last code commit:** `3828a387` (`fix(cuda): guard Volta cuBLAS algos and tighten __CUDA_ARCH__ bounds`).
- **Focus shift:** Active development is moving to **`amd64` CPU + CUDA**. **No ARM CPU (`TL1`)
  support is planned.** Existing Jetson AGX Xavier (`sm_72`, CUDA 11.4) optimizations remain
  intact and guarded.
- **Volta guard audit (verified against `upstream/master`):**
  - Guarded to `sm_70`..`sm_72` (`cc >= GGML_CUDA_CC_VOLTA && cc < GGML_CUDA_CC_TURING` or `volta_mma_available(cc)`):
    - `ggml_cuda_should_use_volta_wmma_moe` (`ggml/src/ggml-cuda/mmq-volta-wmma.cuh`, compile-time `__CUDA_ARCH__` also tightened in `3828a387`)
    - `ggml_cuda_should_use_moe_grouped` / `_glu` (`ggml/src/ggml-cuda/mmvq-moe-grouped.cuh`)
    - `gdn_single_volta` (`ggml/src/ggml-cuda/gated-delta-net-mma.cu`, compile-time `__CUDA_ARCH__` also tightened in `3828a387`)
    - `ggml_cuda_dsv4_hc_gemm_f16` and wide FP16 cuBLAS algo overrides (`ggml/src/ggml-cuda/mm.cu`)
    - Dense `Q8_0` halving (`q8_k256_halve`) and `volta_should_halve()` (`ggml/src/ggml-cuda/mmvq.cu`)
  - **One remaining unguarded Volta-tuned path:** `mul_mat_vec_q_moe` in `ggml/src/ggml-cuda/mmvq.cu`
    always defaults to `rpw=2`, `nw=2/4` (`blockIdx.z` token mapping) for `Q4_K`/`Q5_K`/`Q6_K`.
    Tunable via env vars `GGML_CUDA_MOE_RPW`, `GGML_CUDA_MOE_NWARPS`, and per-type overrides
    (`GGML_CUDA_MOE_Q4K_RPW`, etc.). Has not yet been A/B tested on an MoE model on `amd64` GPUs.
- **Ternary support currently in repo (uncommitted working tree):**
  - `GGML_TYPE_PQ2_0 = 142` (group 128 2-bit) and `GGML_TYPE_PTQ1_0 = 143` (group 128 ternary) are
    wired end-to-end across core traits/loader, CUDA (`dequantize.cuh`, `vecdotq.cuh` `__byte_perm` +
    `dp4a`, `convert.cu`, `getrows.cu`, `mmvq.cu`, `ggml-cuda.cu`), and x86 CPU (`arch/x86/quants.c`
    AVX-512VBMI/VNNI + AVX2, `repack.cpp` / `arch/x86/repack.cpp` `block_pq2_0x4` and `PTQ1_0 -> PQ2_0`
    `4x8` repack, plus opt-in `GGML_CPU_PQ2_TL2=1` Microsoft BitNet `TL2` `int8` canonical 3-trit LUT
    packing at 116 B vs 136 B per 4x128 block).
  - Full measurements and negative probes: `findings/ternary-bonsai-8b/2026-12-26-ternary-cpu-cuda.md`.

---

## 2. Rules

1. **`origin` is this fork; `upstream` is `ggml-org/llama.cpp`.** Pushing to `origin` is expected.
   **Never push to `upstream` or open PRs against `ggml-org`.**
2. **Commit only after building and verifying** (or explicitly note patch-only in the commit
   message if unbuilt). Record measured numbers, config, and base commit in the commit message.
3. **Verify upstream merges/rebases** instead of assuming them. Keep `README.md`, `AGENTS.md`, and
   `findings/` on rebase (`git checkout --ours`). Strip any upstream `.github/workflows/` CI files
   brought in by merges.
4. **ASCII only** in code, comments, commits, and docs.
5. **Comments are 1-2 lines** explaining why, not what. Do not hard-wrap comments to a column.
6. **Keep this file current.** Whenever a code change, benchmark, or decision changes repo facts,
   update `AGENTS.md` in the same commit. Add detailed raw experiment logs under
   `findings/<model-architecture>/YYYY-MM-DD-<topic>.md` only when worth archiving.
7. **Experiment hooks stay off / upstream-default** unless verified (`GGML_CUDA_MOE_RPB`,
   `GGML_CUDA_MMID_MAX_BATCH`, `GGML_CUDA_SMALLK`, `GGML_CUDA_OP_TIME`, `GGML_CUDA_VOLTA_CUBLAS_ALGOS`,
   `GGML_CUDA_MOE_RPW`, `GGML_CUDA_MOE_NWARPS`, `GGML_CPU_PQ2_TL2`, `GGML_CPU_PQ2_I32_GRP`). Never benchmark tok/s with
   `GGML_CUDA_OP_TIME` set (disables CUDA graphs).
8. **No private tailnet IPs, passwords, or keys** in this repository.

---

## 3. Build and Run

### Native `amd64` + CUDA (primary going forward)

```sh
cmake -B build-native -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES=native \
  -DLLAMA_BUILD_TESTS=OFF
cmake --build build-native --target llama-bench llama-server -j$(nproc)
```

### Cross-compile for Jetson AGX Xavier (`sm_72`, CUDA 11.4) on `minh-builder`

Use `JOBS=12` (`-j12`) on `minh-builder` (i7-13700, 15 GiB RAM, Ubuntu 24.04) so parallel CUDA
template compiles do not OOM. Run one final on-device `./build-best.sh` build on Xavier to confirm
when a Xavier optimization is complete.

```sh
JOBS=12 ./build-best-amd64.sh
rsync -av build-volta-amd64/bin/ xavier:/home/triph/juicer/momonga-llama.cpp/build-volta/bin/
```

Prerequisites on `amd64` cross-build host: `cmake`, `ninja-build`, `gcc-10-aarch64-linux-gnu`,
`g++-10-aarch64-linux-gnu`, CUDA 11.4 toolkit (`nvcc` 11.4), and Xavier sysroot at
`/opt/xavier-sysroot` (including CUDA 11.4 `aarch64` libs + `stubs/`).

### On-device Jetson Xavier build and launchers (fallback)

```sh
./build-best.sh
./run-best.sh
./runbest/run-qwen4-35b-a3b.sh
./runbest/run-huihui-qwen4-35b-a3b.sh
```

---

## 4. Verified Measurements

### `amd64` Ampere Parity Check (2026-12-26, commit `3828a387`)

Hardware: RTX 3050 Laptop GPU (`sm_86`, 3,790 MiB VRAM), CUDA 13.5, `lfm3 1.7B Q4_K - Medium`
(dense 1.73B), `llama-bench -p 512,2048 -n 256 -r 5 -ngl 99`:

| Build | `pp512` (tok/s) | `pp2048` (tok/s) | `tg256` (tok/s) |
| --- | ---: | ---: | ---: |
| Fork default (`3828a387`, `RPW=2`) | 5462.36 +/- 47.53 | 5451.82 +/- 5.29 | 142.92 +/- 0.05 |
| Fork (`RPW=1`, `NW=2`) | 5439.01 +/- 36.00 | 5440.55 +/- 10.01 | 142.83 +/- 0.03 |
| Stock (`525dba56`) | 5423.33 +/- 52.98 | 5464.69 +/- 8.98 | 143.01 +/- 0.03 |

Result: zero regression on dense `sm_86` (within ~0.1% on `tg256` and inside error bars on prefill).
Note: `lfm3 1.7B` is dense and does not exercise `mul_mat_vec_q_moe` in `mmvq.cu`.

### Ternary-Bonsai-8B (`PQ2_0`, 2.03 GiB, `qwen3 8B`, 2026-12-26)

Hardware: i5-11400H (6C/12T, AVX-512VBMI/VNNI, 18.69 GB/s peak DRAM read in `bw2.c` at 2 threads,
16.06 GB/s at 6 threads; 4,796.8 GOP/s pure `vpdpbusd` zmm peak at 6 threads) and RTX 3050 Laptop
(`sm_86`, 3,790 MiB VRAM). Full report: `findings/ternary-bonsai-8b/2026-12-26-ternary-cpu-cuda.md`.

| Config | `pp128` (tok/s) | `pp512` (tok/s) | `tg` (tok/s) |
| --- | ---: | ---: | ---: |
| Pure CPU baseline (scalar C, `-t 6`) | ~1.7 (`llama-cli`) | n/a | 1.87 +/- 0.01 (`tg32`) |
| Pure CPU `PQ2_0x4` initial (`fp32/k`, `-t 6`) | 44.08 +/- 0.66 | 41.88 +/- 0.99 | 8.70 +/- 0.49 (`tg64`) |
| Pure CPU `PQ2_0x4` + shared `q64p` L1-tiled GEMM (`-t 6`) | **83.79 +/- 3.21** | **79.50 +/- 0.93** | **10.16 +/- 0.13 (`tg64`)** |
| Pure CPU `PQ2_0x4` + `KC=32` `uint8`-scaled `i32` (`GGML_CPU_PQ2_I32_GRP=1`, `-t 6`) | **100.58 +/- 0.26** | **97.47 +/- 0.82** | **10.26 +/- 0.17 (`tg64`)** |
| Pure CPU `BitNet TL2 v2` (`GGML_CPU_PQ2_TL2=1`, `vpdpbusd` unpack, `-t 6`) | 69.51 +/- 0.32 | n/a | 10.24 +/- 0.09 (`tg64`) |
| Pure CPU `Bonsai-1.7B-Q1_0` draft (`Q1_0_4x8` AVX-512, `-t 6`) | 220.68 +/- 5.83 | n/a | 65.90 +/- 3.44 (`tg64`) |
| CUDA (`-ngl 99`, RTX 3050 Laptop) | 520.89 +/- 5.25 | n/a | 80.28 +/- 0.10 (`tg64`) |

Non-coding `llama-server` speculative decode (`T=0.25`, `n_predict=256`, `cache_prompt=false`,
`Ternary-Bonsai-8B-PQ2_0` + `Bonsai-1.7B-Q1_0`, `--spec-type draft-simple --spec-draft-n-max 4`,
single-pass `q64p` verify for `mb=2..8`):

- `plain_8b`: mean **9.84 tok/s** (`pp=61.7 t/s`); `essay` 9.52, `travel` 10.00, `science` 9.89, `story` 9.94.
- `q1_0_n4` (full vocab): mean **16.45 tok/s** (**+67.2%**, `acc=717/1196=0.599`); `essay` 15.27 (0.559), `travel` **18.93** (0.746), `science` **18.15** (0.693), `story` 13.44 (0.459).
- `q1_0_n4_v64k` (`0..65535` draft vocab): mean 15.96 tok/s (worse acceptance on `science`/`essay`).

### Jetson AGX Xavier (`sm_72`, CUDA 11.4, 30,991 MiB UMA)

Pre-merge baselines measured on Xavier (`findings/` holds full reports). Warm multi-rep A/B has not
yet been re-run on post-merge `d80b51aa` / `3828a387` (only a cold 1-rep smoke test passed on
`d80b51aa`).

| Model / Profile | Decode (tok/s) | Prefill (tok/s) | Key Notes / Report |
| --- | ---: | ---: | --- |
| **Cyber-Tiel-Coder-35B-A3B** (MTP n=6, TokenGate FA, `-bs`, `draft-vocab-32k`) | 43.08 - 43.97 (steady `tg_3s`: 47.5 - 48.4) | 2,025 - 2,070 (TokenGate, 4.79 s TTFT at 9.6k) | `-c 262144` `q8_0` KV fits w/ 4.4 GB free; acc 0.968 - 0.975, mlen 5.53 - 5.75. `findings/cyber-tiel-qwen35moe/` |
| **Qwen4-35B-A3B** (`qwen4exp`, DFlash2, Vision, LoRA) | 40.65 - 42.6 math/code; 35.93 8k code; 43.42 dynamic tail | 366 - 394.92 | `Q4_K` MMVQ `nwarps=1` at M=2..4, fused `dflash2_conv`, 65536+1024 dynamic `vsub` tail. `findings/qwen4-35b-a3b/` |
| **Huihui-Qwen4-35B-A3B** (`UD-Q4_K_M`, DFlash2, Vision, no TokenGate) | 31.46 seeded / 30.05 unseeded (T=0.25, NPRED=400; `gk_bio` peak 37.95) | 506.46 (`p2k_raw`), 501.05 (`c8k_raw`), 526.09 (`pn=1713`) | Commit `90fe32bd`. `PPL 7.0976`, Vision OK, ServerBench 299.22 gross tok/s (8.04 tok/J). Decode is ~42.5% dense/head `Q8_0` reads (2.40 GB read every step). `findings/qwen4-35b-a3b/2026-12-25-huihui-qwen4-overnight-optimization.md` |
| **K2-Horizon 4B** | 30.6 | 771.7 | `findings/k2-horizon/` |
| **zerank-2** (causal reranker) | n/a | 177.9 ms/doc | `findings/zerank-2/` |

### Key Closed / Negative Results (do not re-test blindly)

- **Intermediate `-ub` 33-63 with MTP drafter:** `-ub 48` gains +11% prefill but collapses MTP acceptance 0.96657 -> 0.57955 and decode -49%. Keep `-b 32 -ub 32` for MTP (`findings/cyber-tiel-qwen35moe/2026-11-05-prefill-ubatch-intermediate.md`).
- **Logical batch `-b 2048 -ub 32` with MTP:** collapses acceptance 0.96657 -> 0.548 and decode -47.9%.
- **Naive `Q4_0` KV cache on Cyber-Tiel:** collapses acceptance 0.975 -> 0.637 and speed -46%. Use `q8_0`.
- **Requantized Cyber-Tiel without co-trained MTP:** acceptance drops to 0.64583 (plain decode 27.86 tok/s vs 23.35 with MTP).
- **Single-order `< 2%` benchmarks on Xavier:** thermal/clock drift is ~0.7-1.1%. Use `NPRED=400`, 5+ reps, both orders (ABBA), and report draft acceptance alongside tok/s.
- **Wide `-ub > 2048` prefill on Xavier:** compute buffer placement causes 32-72% variance across loads.
- **Volta `qwen4exp` closed probes:** `v4/v6/v7` WMMA probes, `DFLASH2_VITERBI`, `ALGO8` split-K=4 (+397.8 ms), `tile_idx` on `<4,8>` (-717 ms), `gdn_single_volta_v64` (occ=1, 9.25 vs 8.46 ms).

---

## 5. Roadmap: Ternary (`PrismML` + `bitnet.cpp`) for `amd64` + CUDA

Scope: **x86-64 CPU (`TL2` AVX2/AVX-512) + CUDA GPUs only.** No ARM CPU (`TL1`) support planned.

- **Do NOT merge `PrismML-Eng/llama.cpp` (`prism` branch):** it is 508 commits ahead and 1,832
  commits behind `ggml-org/llama.cpp` `master` (merge base `d854d98b`, 2026-10-25, pre-split
  `common.cuh` / `ggml-cuda.cu`). Port selectively into modular headers.
- **Phase 1 - CUDA `PTQ1_0`:** Done (self-contained `dequantize.cuh`, `vecdotq.cuh` `__byte_perm` +
  `dp4a`, `convert.cu`, `getrows.cu`, `mmvq.cu`, `ggml-cuda.cu`). Pending runtime test with a `PTQ1_0` GGUF.
- **Phase 2 - CUDA `PQ2_0` / `I2_S`:** `PQ2_0` done and verified (`80.28 tok/s` `tg64` on RTX 3050 Laptop).
  Add `I2_S` only if native Microsoft `bitnet.cpp` GGUFs are needed.
- **Phase 3 - x86 CPU `TL2`:** `PQ2_0` AVX-512VBMI/VNNI `4x8` repack + opt-in `GGML_CPU_PQ2_TL2=1`
  (`int8` canonical 3-trit LUT, 116 B vs 136 B) implemented and verified (`tg64` +8.0% vs `PQ2_0x4`).
  Next: speed up `TL2` prefill (`pp128` 16.93 vs 44.24 tok/s) before making `TL2` default.
- **Optional cleanup:** Guard `mul_mat_vec_q_moe`'s default `rpw=2` / `nw=2,4` in `mmvq.cu` behind
  `is_volta` if an MoE A/B on `amd64` shows stock's defaults win.

---

## 6. Hardware Quirks (Jetson AGX Xavier `sm_72`)

- CUDA **11.4 only**; `nvcc` rejects GCC >= 11 (use `g++-10.3.0` / `aarch64-linux-gnu-g++-10` and
  keep `-Xcompiler=-isystem,...` flags; never override `CMAKE_CUDA_FLAGS` bare).
- Keep `-DGGML_CUDA_NO_VMM=ON` and `-DGGML_CUDA_NO_PEER_COPY=ON`.
- Carmel ARMv8.2 CPU lacks `dotprod`, `i8mm`, `sve`.
- 30,991 MiB unified memory: stop competing `llama*.service` units before large runs; keep
  `--cache-ram 0` for DFlash2 and `--load-mode none` for lazy PLE mmap.
- Sequential LPDDR4x read ceiling: 109.7-112 GB/s. FP16 TC peak: 11.28 TFLOPS (ridge 102.5 FLOP/B);
  FP32 CUDA peak: ~1.41 TFLOPS (ridge 12.8 FLOP/B).
- Profiling requires `sudo` (`nsys` report name is `gpukernsum`; `ncu` has no `dram__` counters on
  `gv11b`, read DRAM traffic as `lts__d_sectors_fill_sysmem.sum * 32`).
- **Benchmarking discipline:** `NPRED=400`, ignore `one.sh` PP column (use `cache_prompt=false` for
  prefill/TTFT), evaluate draft acceptance alongside tok/s, and follow ServerBench rejection
  hierarchy (microbenchmarks can reject, only end-to-end scored runs accept).
