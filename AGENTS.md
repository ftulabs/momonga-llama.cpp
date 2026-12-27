# AGENTS.md

Fork `ftulabs/momonga-llama.cpp` (`origin`) of `ggml-org/llama.cpp` (`upstream`) for Jetson AGX Xavier (`sm_72` Volta) and `amd64` CPU/CUDA optimization.
Do not add duplicated top-level status/summary docs; keep rules here, configs in `runbest/`, and all measurements in `findings/`.

## Rules

1. **Single source of truth:** Put each piece of info in one place only. Archive **all** measured numbers, baselines, experiment results, and negative probes under `findings/<model-architecture>/YYYY-MM-DD-<topic>.md` **only** (never in `README.md`, `AGENTS.md`, `run-best.sh`, or `runbest/`).
2. **Run configs:** Comment each `runbest/` script with what it does, what it optimizes for, and why key flags are set; link to `findings/` instead of pasting numbers.
3. **Scope:** Support both Jetson AGX Xavier (`sm_72`) and `amd64` CPU/CUDA concurrently (no ARM `TL1`). Not every commit/test must regression-check both targets.
4. **Hooks off by default:** Keep experiment env vars off/upstream-default unless verified (`GGML_CUDA_*`, `GGML_CPU_PQ2_*`, `GGML_CPU_OP_TIME`, `GGML_CPU_REPACK_CHUNK_SCALE`). Never benchmark tok/s with `OP_TIME` set.
5. **Style:** ASCII only. For source code comments (`.c`/`.cpp`/`.cu`/`.h`), write 1-2 lines explaining why, not what; no hard-wrapping.
6. **Secrets:** No private tailnet IPs, passwords, or keys in the repo.
7. **Remotes & CI:** Push to `origin` only. Keep `README.md`, `AGENTS.md`, `findings/`, and `docs/momonga-*.md` on rebase/merge (`--ours`). No `.github/workflows/` CI files may persist.

## Build

Native `amd64` + CUDA:
```sh
cmake -B build-native -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=native -DLLAMA_BUILD_TESTS=OFF
cmake --build build-native --target llama-bench llama-server -j$(nproc)
```

Native `amd64` CPU AVX-VNNI (no CUDA, e.g. Raptor Lake):
```sh
cmake -B build-x67 -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_FLAGS="-march=raptorlake" -DGGML_CUDA=OFF -DGGML_AVX2=ON -DGGML_AVX_VNNI=ON -DGGML_AVX512=OFF -DGGML_OPENMP=ON -DGGML_CPU_REPACK=ON -DLLAMA_BUILD_TESTS=OFF
cmake --build build-x67 --target llama-bench llama-server -j$(nproc)
```

Jetson AGX Xavier (`sm_72`, CUDA 11.4): see [docs/momonga-xavier.md](docs/momonga-xavier.md).

## Domain Docs

- [docs/momonga-benchmarking.md](docs/momonga-benchmarking.md): 4-category suite, ABBA comparisons, prefill/TTFT rules, and `OP_TIME` trap.
- [docs/momonga-xavier.md](docs/momonga-xavier.md): Xavier cross-compile, on-device fallback, toolchain gotchas, and profiling.
- [docs/momonga-git-workflow.md](docs/momonga-git-workflow.md): Push policy, rebase/merge checklist, `.github/workflows/` stripping, and commit format.
