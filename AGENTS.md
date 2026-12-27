# AGENTS.md

Fork: `ftulabs/momonga-llama.cpp` (`origin`), based on `ggml-org/llama.cpp` (`upstream`).
Upstream contribution rules do not apply here.
Do not recreate duplicated top-level docs (`KNOWN-GOOD.md`, `FINDINGS.md`, `TODO.md`, `HANDOFF.md`, `OPTIMIZATION-GUIDE.md`, `JETSON-XAVIER.md`).

## Rules

1. **No numbers or results in `AGENTS.md`.** Archive all measurements, baselines, hardware specs, and negative probes under `findings/<model-architecture>/YYYY-MM-DD-<topic>.md`. Keep this file concise: brief instructions and workflow rules only.
2. **Remotes:** Push to `origin` only. Never push to `upstream` or open PRs against `ggml-org`.
3. **Verify before commit:** Build and verify before committing (or note patch-only if unbuilt). Record measured numbers, config, and base commit in the commit message.
4. **Rebases/merges:** Keep `README.md`, `AGENTS.md`, and `findings/` (`git checkout --ours`). Strip upstream `.github/workflows/`.
5. **Style:** ASCII only in code, comments, commits, and docs. Comments are 1-2 lines explaining why, not what; do not hard-wrap.
6. **Hooks off by default:** Keep experiment env vars off/upstream-default unless verified (`GGML_CUDA_MOE_RPB`, `GGML_CUDA_MMID_MAX_BATCH`, `GGML_CUDA_SMALLK`, `GGML_CUDA_OP_TIME`, `GGML_CUDA_VOLTA_CUBLAS_ALGOS`, `GGML_CUDA_MOE_RPW`, `GGML_CUDA_MOE_NWARPS`, `GGML_CPU_PQ2_TL2`, `GGML_CPU_PQ2_I32_GRP`). Never benchmark tok/s with `GGML_CUDA_OP_TIME` set.
7. **Secrets:** No private tailnet IPs, passwords, or keys in the repo.
8. **Scope:** Active focus is `amd64` CPU + CUDA. No ARM CPU (`TL1`) support. Do not merge `PrismML-Eng/llama.cpp` directly; port selectively.

## Build

Native `amd64` + CUDA:

```sh
cmake -B build-native -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES=native \
  -DLLAMA_BUILD_TESTS=OFF
cmake --build build-native --target llama-bench llama-server -j$(nproc)
```

Xavier cross-compile (`sm_72`, CUDA 11.4, requires `g++-10` cross-compiler and sysroot):

```sh
JOBS=12 ./build-best-amd64.sh
rsync -av build-volta-amd64/bin/ xavier:/home/triph/juicer/momonga-llama.cpp/build-volta/bin/
```

On-device Xavier fallback: `./build-best.sh`, `./run-best.sh`.

## Benchmarking Workflow

- Use `CUDA_VISIBLE_DEVICES=""` for pure CPU runs (otherwise CUDA op offload runs even with `-ngl 0`).
- Stop competing background jobs/services (e.g. BOINC, `llama*.service`) before benchmarking.
- Use multi-rep ABBA runs for A/B comparisons; evaluate draft acceptance alongside tok/s; use `cache_prompt=false` for prefill/TTFT.
- Microbenchmarks can reject ideas; only end-to-end runs accept them.

## Hardware Gotchas

- **Jetson AGX Xavier (`sm_72`):** CUDA 11.4 only; `nvcc` rejects GCC >= 11 (use `g++-10`). Keep `-DGGML_CUDA_NO_VMM=ON` and `-DGGML_CUDA_NO_PEER_COPY=ON`, and keep `-Xcompiler=-isystem,...` flags intact. Profiling requires `sudo`.
- **Logs:** Index and reports live in `findings/`.
