# AGENTS.md - guide for agents working in momonga-llama.cpp

This is `ftulabs/momonga-llama.cpp`, a fork of [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp).
This file covers rules, repo scope, build commands, methodology, and roadmap only.
All benchmark numbers and experiment logs live in [findings/](findings/).

Upstream contribution rules in `ggml-org/llama.cpp` do not apply here.

---

## 1. Scope and Current State

- **Branch / Remote:** `master` tracking `origin` (`ftulabs/momonga-llama.cpp`).
- **Upstream base:** Merged through `upstream/master` (`525dba56` / `b13719`), with upstream CI
  workflows removed.
- **Active target:** **`amd64` CPU + CUDA**. No ARM CPU (`TL1`) support is planned.
- **Volta (`sm_70`..`sm_72`) guards:**
  - Guarded by `cc` / `volta_mma_available(cc)` (and `__CUDA_ARCH__ < GGML_CUDA_CC_TURING`):
    `mmq-volta-wmma.cuh`, `mmvq-moe-grouped.cuh`, `gated-delta-net-mma.cu`, `mm.cu`
    (including `ggml_cuda_dsv4_hc_gemm_f16`), and dense `Q8_0` / `volta_should_halve` in `mmvq.cu`.
  - **One unguarded Volta-tuned path:** `mul_mat_vec_q_moe` in `ggml/src/ggml-cuda/mmvq.cu`
    (tunable via `GGML_CUDA_MOE_RPW`, `GGML_CUDA_MOE_NWARPS`, and per-type env overrides).
- **Ternary support currently present:** `GGML_TYPE_PTQ1_0 = 143` exists on CPU (from upstream
  in `ggml/include/ggml.h`, `ggml/src/ggml-cpu/quants.c`, `ggml/src/ggml-cpu/ops.cpp`), along with
  upstream `TQ1_0` / `TQ2_0`. Zero CUDA kernels exist yet for `PTQ1_0` or `PQ2_0`.

---

## 2. Rules

1. **`origin` is this fork; `upstream` is `ggml-org/llama.cpp`.** Push to `origin`. **Never push to
   `upstream` or open PRs against `ggml-org`.**
2. **Build and measure before claiming a speedup.** If committing an unbuilt patch, state that
   explicitly in the commit message.
3. **Keep fork files on upstream merge/rebase:** `git checkout --ours AGENTS.md README.md findings/`.
   Strip any `.github/workflows/` CI files added by upstream. Re-verify after any merge that touches
   `ggml/src/ggml-cuda/`, `common/speculative.cpp`, or `src/llama-context.cpp`.
4. **ASCII only** in code, comments, commits, and docs.
5. **Comments are 1-2 lines** explaining why, not what. Do not hard-wrap comments to a column.
6. **Keep docs single-source and current:** methodology/rules/state in `AGENTS.md`, numbers and
   results in `findings/<arch-or-model>/YYYY-MM-DD-<topic>.md`. Do not duplicate numbers here or
   recreate removed top-level docs (`KNOWN-GOOD.md`, `FINDINGS.md`, `TODO.md`, `HANDOFF.md`,
   `OPTIMIZATION-GUIDE.md`, `JETSON-XAVIER.md`).
7. **Experiment hooks default to off / upstream behavior.** Never measure tok/s with
   `GGML_CUDA_OP_TIME` set (it disables CUDA graphs).
8. **No private tailnet IPs, keys, or secrets** in this repo.

---

## 3. Methodology

- **Change one variable at a time**, state the hypothesis before running, and record both positive
  and negative results in `findings/`.
- **Avoid single-order noise:** use multi-rep medians, interleaved ABBA ordering for small deltas,
  and report draft acceptance alongside decode tok/s for speculative decoding.
- **Measure prefill with `cache_prompt=false`** (raw bare-compute prompt processing).
- **End-to-end acceptance:** microbenchmarks can reject a candidate; only end-to-end scored runs
  with correctness checks accept one.
- **Keep architecture tuning modular and guarded:** put new arch-specific kernels in dedicated
  headers with minimal dispatch hooks and explicit `cc` / `__CUDA_ARCH__` guards so non-target
  GPUs stay at stock speed.
- **Known pitfalls:**
  - Do not change `-b` / `-ub` away from tuned values when an MTP drafter is attached (breaks
    acceptance).
  - Do not use naive `Q4_0` KV cache on hybrid MTP models without verifying acceptance.
  - On Jetson AGX Xavier (`sm_72`, CUDA 11.4): `nvcc` requires GCC 10 (keep `-Xcompiler=-isystem,...`
    flags), `-DGGML_CUDA_NO_VMM=ON`, `-DGGML_CUDA_NO_PEER_COPY=ON`, Carmel lacks
    `dotprod`/`i8mm`/`sve`, use `--cache-ram 0` with DFlash2 and `--load-mode none` for lazy PLE
    mmap, and `ncu` uses `lts__d_sectors_fill_sysmem.sum * 32` (no `dram__` counters on `gv11b`).

---

## 4. Build Commands

### Native `amd64` + CUDA (primary)

```sh
cmake -B build-native -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES=native \
  -DLLAMA_BUILD_TESTS=OFF
cmake --build build-native --target llama-bench llama-server -j$(nproc)
```

### Cross-compile for Jetson AGX Xavier (`sm_72`, CUDA 11.4)

Use `JOBS=12` on the `amd64` cross-build host to stay within RAM limits. Confirm with one final
on-device `./build-best.sh` build when finishing a Xavier optimization.

```sh
JOBS=12 ./build-best-amd64.sh
./build-best.sh   # on-device fallback
```

---

## 5. Ternary Roadmap (`amd64` + CUDA)

Scope: x86-64 CPU (`TL2` AVX2/AVX-512) + CUDA GPUs only. No ARM `TL1`.

- **Do not merge `PrismML-Eng/llama.cpp` (`prism` branch)** directly: it diverged before
  upstream's `common.cuh` / `ggml-cuda.cu` splits. Port selectively into modular headers.
- **Phase 1 - CUDA `PTQ1_0`:** port `mmvq-ptq1_0.cuh` + minimal `mmvq.cu` / `convert.cu` dispatch
  (`GGML_TYPE_PTQ1_0` is already on CPU).
- **Phase 2 - CUDA `PQ2_0` / `I2_S`:** port `mmvq-pq2_0.cuh` and `mmq-pq2-j128.cuh`; add `I2_S`
  only if native `bitnet.cpp` GGUFs are required.
- **Phase 3 - x86 CPU `TL2`:** general-shape AVX2/AVX-512 LUT kernels (and `PTQ1_0 -> PQ2_0`
  repack) under `ggml/src/ggml-cpu/arch/x86/` (avoid per-model codegen).
- **Optional cleanup:** guard `mul_mat_vec_q_moe`'s defaults in `mmvq.cu` behind `is_volta` if an
  `amd64` MoE A/B favors stock defaults.

---

## 6. Where Numbers Live

- [findings/amd64/](findings/amd64/) - `amd64` CUDA parity checks and benchmarks.
- [findings/qwen4-35b-a3b/](findings/qwen4-35b-a3b/) - Qwen4-35B-A3B (`qwen4exp`) + DFlash2 reports.
- [findings/cyber-tiel-qwen35moe/](findings/cyber-tiel-qwen35moe/) - Cyber-Tiel / Qwen3.5-35B-A3B MTP + TokenGate reports.
- [findings/k2-horizon/](findings/k2-horizon/) - K2-Horizon 4B reports.
- [findings/zerank-2/](findings/zerank-2/) - zerank-2 reranker reports.
- [findings/audio-cpp/](findings/audio-cpp/) - audio.cpp reports.
