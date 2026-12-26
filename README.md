# momonga-llama.cpp

A fork of [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) carrying CUDA MoE/hybrid
optimizations (Volta `sm_72` guarded cleanly for `amd64` GPUs), speculative decoding (MTP,
DFlash2), and TokenGate long-context prefill.

**All rules, current state, verified numbers, build recipes, hardware quirks, and the ternary
(`PrismML` / `bitnet.cpp`) roadmap live in [AGENTS.md](AGENTS.md).** Historical dated experiment
reports are archived in [findings/](findings/).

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
