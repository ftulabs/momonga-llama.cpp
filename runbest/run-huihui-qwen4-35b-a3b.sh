#!/bin/bash
# Turnkey launcher for Huihui-Qwen4-35B-A3B-abliterated (UD-Q4_K_M) + F16 Vision + DFlash2
# on Jetson AGX Xavier (sm_72), HEAD 90fe32bd (NO TokenGate).
# Defaults to DRAFT_NMAX=3, DRAFT_PMIN=0.15 with Volta grouped MoE GLU, PLE row cache, and
# LLAMA_SCHED_PER_SIZE=1:
#   - Decode (NPRED=400, T=0.25, 6 GK/CW prompts): 31.46 tok/s seeded (30.05 unseeded 3-rep,
#     gk_bio peak 37.95 tok/s, 73.0-74.4 ms/step)
#   - Bare-compute prefill: p2_raw 253.80, p2k_raw 506.46, c8k_raw 501.05 tok/s
#   - 4-chunk PPL 7.0976 +/- 0.28387 (-0.21% vs all-off 7.1124), Vision 'Red', 1/0 reallocs
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
MODEL="${MODEL:-/mnt/ssd/models/Huihui-Qwen4-35B-A3B-abliterated/unsloth/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf}" \
LORA="${LORA:-none}" \
DRAFT_NMAX="${DRAFT_NMAX:-3}" \
DRAFT_PMIN="${DRAFT_PMIN:-0.15}" \
GGML_CUDA_MOE_GROUPED="${GGML_CUDA_MOE_GROUPED:-1}" \
GGML_CUDA_MOE_GROUPED_GLU="${GGML_CUDA_MOE_GROUPED_GLU:-1}" \
LLAMA_QWEN4_PLE_FAST="${LLAMA_QWEN4_PLE_FAST:-1}" \
LLAMA_SCHED_PER_SIZE="${LLAMA_SCHED_PER_SIZE:-1}" \
exec "$SCRIPT_DIR/run-qwen4-35b-a3b.sh" "$@"
