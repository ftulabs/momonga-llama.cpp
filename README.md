# momonga-llama.cpp

A fork of [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) carrying CUDA MoE/hybrid
optimizations (Volta `sm_72` guarded cleanly for `amd64` GPUs), x86-64 AVX-VNNI repack kernels,
speculative decoding (MTP, DFlash2), and TokenGate long-context prefill.

- Rules, build recipes, and benchmarking conventions: [AGENTS.md](AGENTS.md)
- All measurements, baselines, hardware specs, and experiment results: [findings/](findings/)
- Verified launch scripts: [runbest/](runbest/)

## Quick Build

Native `amd64` + CUDA:

```sh
cmake -B build-native -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES=native \
  -DLLAMA_BUILD_TESTS=OFF
cmake --build build-native --target llama-bench llama-server -j$(nproc)
```

Jetson AGX Xavier (`sm_72`, CUDA 11.4):

```sh
JOBS=12 ./build-best-amd64.sh   # cross-compile on amd64 host (15 GiB RAM cap)
./build-best.sh                 # on-device fallback
```

## License

MIT, matching upstream llama.cpp. See [LICENSE](LICENSE).
