# AGENTS.md

Fork: `ftulabs/momonga-llama.cpp` (`origin`), based on `ggml-org/llama.cpp` (`upstream`).
Do not recreate duplicated top-level docs (`KNOWN-GOOD.md`, `FINDINGS.md`, `TODO.md`, `HANDOFF.md`, `OPTIMIZATION-GUIDE.md`, `JETSON-XAVIER.md`).

## Rules

1. **No numbers or results here.** Archive all measurements, baselines, hardware specs, and negative probes under `findings/<model-architecture>/YYYY-MM-DD-<topic>.md`.
2. **Remotes:** Push to `origin` only. Never push to `upstream` or open PRs against `ggml-org`.
3. **Verify before commit:** Build and verify before committing (or note patch-only). Record measured numbers, config, and base commit in the commit message.
4. **Rebases/merges:** Keep `README.md`, `AGENTS.md`, and `findings/` (`git checkout --ours`). Strip upstream `.github/workflows/`.
5. **Style:** ASCII only. Comments: 1-2 lines explaining why, not what; no hard-wrapping.
6. **Hooks off by default:** Keep experiment env vars off/upstream-default unless verified (`GGML_CUDA_*`, `GGML_CPU_PQ2_*`, `GGML_CPU_OP_TIME`, `GGML_CPU_REPACK_CHUNK_SCALE`). Never benchmark tok/s with `OP_TIME` set.
7. **Secrets:** No private tailnet IPs, passwords, or keys in the repo.
8. **Scope:** `amd64` CPU + CUDA only (no ARM `TL1`). Do not merge `PrismML-Eng/llama.cpp` directly; port selectively.

## Build

Native `amd64` + CUDA:
```sh
cmake -B build-native -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=native -DLLAMA_BUILD_TESTS=OFF
cmake --build build-native --target llama-bench llama-server -j$(nproc)
```

Xavier cross-compile (`sm_72`, CUDA 11.4, `g++-10` cross-compiler + sysroot):
```sh
JOBS=12 ./build-best-amd64.sh
rsync -av build-volta-amd64/bin/ xavier:/home/triph/juicer/momonga-llama.cpp/build-volta/bin/
```
On-device fallback: `./build-best.sh`, `./run-best.sh`.

## Benchmarking

- Standard suite covers 4 categories: **general knowledge**, **RAG**, **creative writing**, and **coding**.
- Use `CUDA_VISIBLE_DEVICES=""` for pure CPU runs; stop competing background jobs/services first.
- Use multi-rep ABBA runs for A/B comparisons; report draft acceptance alongside tok/s; use `cache_prompt=false` for prefill/TTFT.
- Microbenchmarks can reject ideas; only end-to-end runs accept them.

## Hardware Gotchas

- **Jetson AGX Xavier (`sm_72`):** CUDA 11.4 only; use `g++-10`; keep `-DGGML_CUDA_NO_VMM=ON`, `-DGGML_CUDA_NO_PEER_COPY=ON`, and `-Xcompiler=-isystem,...` flags. Profiling requires `sudo`.
