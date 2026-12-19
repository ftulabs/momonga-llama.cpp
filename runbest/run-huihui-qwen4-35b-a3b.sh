#!/bin/bash
# Turnkey launcher for Huihui-Qwen4-35B-A3B-abliterated (UD-Q4_K_M) + F16 Vision + DFlash2
# on Jetson AGX Xavier (sm_72). Defaults to DRAFT_NMAX=2 for best general knowledge non-coding
# decode (29.33 tok/s mean of 4 GK medians, 33.26 tok/s gk_bio, 34.20-35.96 tok/s c8k_raw,
# 0/0 graph reallocs, prefill 208.4/379.0 tok/s). Set DRAFT_NMAX=3 for max math/code burst.
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
MODEL="${MODEL:-/mnt/ssd/models/Huihui-Qwen4-35B-A3B-abliterated/unsloth/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf}" \
LORA="${LORA:-none}" \
DRAFT_NMAX="${DRAFT_NMAX:-2}" \
exec "$SCRIPT_DIR/run-qwen4-35b-a3b.sh" "$@"
