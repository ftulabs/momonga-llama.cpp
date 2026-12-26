# momonga-llama.cpp

A Jetson AGX Xavier (**Volta `sm_72`, CUDA 11.4, 30 GB unified memory**) fork of [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp).

---

## Highlights

- **Fast MoE & hybrid decoding on Volta (`sm_72`):** Fixes `sm_72` dispatch so `MUL_MAT_ID` stays on MMVQ across speculative batches, adds MoE 2-row sub-warps (`-10.3%` MoE pass), dense MMVQ 4 rows/block + 64 KB carveout, Volta `mmvf` FP32/BF16 tuning (`-19.1%`), block-shared `top_k_rows_kernel` (`-73.0%`), and native Volta CUB argsort for `--backend-sampling`.
- **Qwen4-35B-A3B (`qwen4exp`) + DFlash2 + Vision + Repair LoRA:** Runs `40.9 - 42.6 tok/s` math/code (`34.9 - 37.0 tok/s` 8k code, `43.4 tok/s` out-of-64K dynamic tail), `366 - 391 tok/s` prefill, live F16 vision + LoRA, and lazy CPU-mmap PLE (`--load-mode none`) via [run-qwen4-35b-a3b.sh](runbest/run-qwen4-35b-a3b.sh).
- **Cyber-Tiel / Qwen3.5-35B-A3B (MTP + TokenGate):** Runs `43.1 - 44.0 tok/s` decode (`47.5 - 48.4 tok/s` steady-state), `2,025 - 2,070 tok/s` long-context prefill (4.79 s TTFT at 9.6k), and `262,144` context (`q8_0` KV) with `4.4 GB` free RAM.
- **Dense, Reranker, & Tensor Core unlocks:** Volta `s884` Tensor Core WMMA for MoE prefill and Gated DeltaNet (`1.74x`), `30.6 tok/s` / `771.7 tok/s` prefill on K2-Horizon 4B, and `177.9 ms/doc` causal reranking on `zerank-2`.

---

## Build Instructions

### Option 1 (Preferred): Cross-compile on `minh-builder` (`amd64`, 24 threads, no GPU needed)

Primary builds run on the `minh-builder` Ubuntu 24.04 `x86_64` host (`~/llama-src`, `~/llama-build`, Intel Core i7-13700). Prerequisites on the build host: `cmake`, `ninja-build`, `gcc-10-aarch64-linux-gnu`, `g++-10-aarch64-linux-gnu` (or `g++-aarch64-linux-gnu` with the GCC compat wrapper), and CUDA 11.4 toolkit (`nvcc` 11.4).

1. Sync the Xavier sysroot once onto the `amd64` build host:

```sh
rsync -aR xavier:/lib xavier:/usr/lib xavier:/usr/include xavier:/usr/local/cuda-11.4/include xavier:/usr/local/cuda-11.4/lib64 /opt/xavier-sysroot
```

2. Build all targets and ship `bin/` back to the Xavier:

```sh
./build-best-amd64.sh
rsync -av build-volta-amd64/bin/ xavier:/home/triph/juicer/momonga-llama.cpp/build-volta/bin/
```

### Option 2: Build directly on Jetson AGX Xavier (fallback, slower)

```sh
./build-best.sh
```

[build-best.sh](build-best.sh) configures and builds `llama-server`, `llama-cli`, `llama-quantize`, and `llama-tokengate` in `build-volta/`. To build additional tools (`llama-bench`, `llama-mtmd-cli`, `llama-completion`, `llama-perplexity`):

```sh
cmake --build build-volta -j$(nproc) --target llama-server llama-bench llama-mtmd-cli llama-completion llama-perplexity
```

---

## Major Quirks (Read Before Building or Benchmarking)

- **CUDA 11.4 rejects GCC >= 11:** Always use `-DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-10.3.0` (or `aarch64-linux-gnu-g++-10` when cross-compiling) and keep the `-Xcompiler=-isystem,...` C++ include paths. Passing a bare `-DCMAKE_CUDA_FLAGS=-D...` overwrites those flags and breaks `.cu` builds.
- **No VMM / Peer Copy on Xavier iGPU:** Keep `-DGGML_CUDA_NO_VMM=ON` and `-DGGML_CUDA_NO_PEER_COPY=ON`.
- **Carmel ARMv8.2 CPU flags:** Target `-DGGML_NATIVE=OFF` with `-mcpu=generic+crc+lse+fp16+rdma+crypto+nodotprod+noi8mm+nosve` when cross-compiling; Carmel lacks `dotprod`, `i8mm`, and `sve`.
- **30,991 MiB Unified Memory (UMA):** Xavier shares RAM and VRAM. Keep `--cache-ram 0` for DFlash2, use `--load-mode none` for lazy PLE mmap, and stop/disable competing `llama*.service` units before large-model runs.
- **Single-order `< 2%` benchmarks lie:** Board thermal/clock drift is `~0.7-1.1%`. Use `NPRED=400`, 5+ reps, both orders (`ABBA`), and `sudo nsys`/`ncu` (`lts__d_sectors_fill_sysmem.sum * 32`, since `dram__` does not exist on `gv11b`).

---

## Run & Documentation

- **Production launchers:** [runbest/run-qwen4-35b-a3b.sh](runbest/run-qwen4-35b-a3b.sh), [run-best.sh](run-best.sh)
- **Docs:** [KNOWN-GOOD.md](KNOWN-GOOD.md) | [FINDINGS.md](FINDINGS.md) | [findings/](findings/) | [OPTIMIZATION-GUIDE.md](OPTIMIZATION-GUIDE.md) | [JETSON-XAVIER.md](JETSON-XAVIER.md) | [TODO.md](TODO.md) | [HANDOFF.md](HANDOFF.md) | [AGENTS.md](AGENTS.md)
- **Syncing upstream:** `origin` is this fork (`ftulabs/momonga-llama.cpp`); `upstream` is `ggml-org/llama.cpp`. Keep fork-owned docs on rebase (`git checkout --ours`).

## License

MIT, matching upstream llama.cpp. See [LICENSE](LICENSE).
