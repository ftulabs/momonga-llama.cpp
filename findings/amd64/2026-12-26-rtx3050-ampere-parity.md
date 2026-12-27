# RTX 3050 Laptop (`sm_86`) Ampere Parity Check (2026-12-26)

- **Commit:** `3828a387` (`fix(cuda): guard Volta cuBLAS algos and tighten __CUDA_ARCH__ bounds`)
- **Stock baseline:** `upstream/master` merge base `525dba56` (`b13719`)
- **Hardware:** NVIDIA GeForce RTX 3050 Laptop GPU (`sm_86`, 3,790 MiB VRAM), CUDA 13.5
- **Model:** `lfm3 1.7B Q4_K - Medium` (1.05 GiB, 1.73 B params, dense)
- **Command:** `llama-bench -m "$MODEL" -p 512,2048 -n 256 -r 5 -ngl 99`

## Results

| Build | `pp512` (tok/s) | `pp2048` (tok/s) | `tg256` (tok/s) |
| --- | ---: | ---: | ---: |
| Fork default (`3828a387`, `RPW=2`) | 5462.36 +/- 47.53 | 5451.82 +/- 5.29 | 142.92 +/- 0.05 |
| Fork (`GGML_CUDA_MOE_RPW=1 GGML_CUDA_MOE_NWARPS=2`) | 5439.01 +/- 36.00 | 5440.55 +/- 10.01 | 142.83 +/- 0.03 |
| Stock (`525dba56`) | 5423.33 +/- 52.98 | 5464.69 +/- 8.98 | 143.01 +/- 0.03 |

## Takeaway

- Zero regression on dense `sm_86`: `tg256` is within ~0.1% of stock and `pp512`/`pp2048` error bars overlap.
- Caveat: `lfm3 1.7B` is dense and does not exercise `mul_mat_vec_q_moe` in `ggml/src/ggml-cuda/mmvq.cu`. An MoE model is still needed to compare `RPW=1` vs `RPW=2` on non-Volta GPUs.
