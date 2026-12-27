# Jetson AGX Xavier (`sm_72`) Build & Gotchas

Toolchain notes and build commands for Jetson AGX Xavier (`aarch64`, Volta `sm_72`, CUDA 11.4). Archive measured numbers and baselines in `findings/`.

## Cross-Compile (preferred, on `amd64` host)

```sh
JOBS=12 ./build-best-amd64.sh
rsync -av build-volta-amd64/bin/ <host>:<repo>/build-volta/bin/
```

On-device fallback: `./build-best.sh`, `./run-best.sh`.

## Hardware & Toolchain Gotchas

- CUDA 11.4 only; use `g++-10` (cross-compiler `aarch64-linux-gnu-g++-10` + sysroot, or on-device `g++-10.3.0`).
- Keep `-DGGML_CUDA_NO_VMM=ON`, `-DGGML_CUDA_NO_PEER_COPY=ON`, and `-Xcompiler=-isystem,...` flags (configured in `build-best-amd64.sh` and `build-best.sh`).
- Profiling (`nsys`/`ncu`) on Xavier requires `sudo`.
