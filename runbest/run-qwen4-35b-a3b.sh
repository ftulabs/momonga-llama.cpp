#!/bin/bash
# ==============================================================================
# Script Name: run-qwen4-35b-a3b.sh
# Description: Launch verified configuration for Qwen4-35B-A3B (qwen4exp) with
#              Repair LoRA and F16 Vision Projector on Jetson AGX Xavier (sm_72).
#
# Hardware: Jetson AGX Xavier (sm_72 Volta, 30 GB unified LPDDR4x memory)
# Architecture: qwen4exp (30 GDN + 10 QSA sparse attention + 1 NextN MTP blk.40,
#               256 experts / 8 active, 248,320 vocab, 14.08 GB lazy PLE table)
# Model:  /mnt/ssd/models/recompute-20261205/gguf/Qwen4-35B-A3B-Uncensored-AD-Q4_K_M.gguf
# LoRA:   /mnt/ssd/models/Qwen4-35B-A3B-Uncensored-Repair-LoRA.gguf
# MMProj: /mnt/ssd/models/mmproj-Qwen4-35B-A3B-F16.gguf
# Default Port: 8088
# Default Context: 16384
#
# Key Features & Optimizations:
#   - Auto CPU-mmap lazy-loading for per_layer_token_embd.weight on iGPU (--lazy-mode auto)
#   - QSA sparse FlashAttention enabled on Volta sm_72 (tile + mma_f16 use_kv_rows)
#   - BF16 direct depthwise conv enabled on CUDA0 for PLE layers
#   - Coalesced 1-thread-per-row small-K MMVF for output.weight.lora_b (K=8, N=248320)
#   - Volta MoE unfusion (Q4_K/Q5_K/Q6_K) + selective halve_iters MMVQ (+15% decode)
#   - 1-pass vec4 dsv4-hc.cu (108-112 GB/s) & float4 moe-weighted-reduction.cu
#   - 2D super-tiled shared-memory transpose concat_copy_slice_transpose_01
#   - Volta FP16 WMMA MoE v3 (Q4_K >= 24, Q5_K >= 32) + Volta FP16 GDN gdn_single_volta<32,32>
#   - MUL_MAT_ID q8_1 cache & eager cuBLAS init (eliminates 5.41s cold TTFT stall)
#   - Throughput (plain): 21.73 tok/s (T=0) / 21.25 tok/s (T=0.25) decode,
#     20.43 tok/s at 12.9k context, 374.2-391.3 tok/s prefill (2.4k -> 13.7k tokens)
#   - Optional coding MTP (MTP=1, auto q8_0 KV & ub=1024): 25.71 tok/s median / 27.20 peak
#     on code w/ draft-vocab-32k (n-max 2, p-min 0.50, acc 0.890), 21.04 tok/s prose
#
# Usage:
#   ./run-qwen4-35b-a3b.sh              # Default plain profile (16k ctx, port 8088)
#   ./run-qwen4-35b-a3b.sh 32768        # Override context length (consider KVK=q8_0 KVV=q8_0)
#   MTP=1 ./run-qwen4-35b-a3b.sh        # Enable MTP depth-2 speculative coding profile
#   PORT=8090 WARMUP=0 ./run-qwen4-35b-a3b.sh
# ==============================================================================
set -euo pipefail

if [ "${1:-}" = "-h" ] || [ "${1:-}" = "--help" ]; then
  sed -n "2,/^# ======/p" "$0" | sed -e "s/^# //" -e "s/^#$//"
  exit 0
fi

CTX=${1:-16384}
[ $# -gt 0 ] && shift

PORT=${PORT:-8088}
HOST=${HOST:-"0.0.0.0"}
WARMUP=${WARMUP:-1}
MTP=${MTP:-0}
if [ "$MTP" = "1" ]; then
  KVK=${KVK:-"q8_0"}
  KVV=${KVV:-"q8_0"}
  UB=${UB:-1024}
else
  KVK=${KVK:-"f16"}
  KVV=${KVV:-"f16"}
  UB=${UB:-2048}
fi
B=${B:-$UB}

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_DIR=$(cd "$SCRIPT_DIR/.." && pwd)
BIN="${BIN:-$REPO_DIR/build-volta/bin/llama-server}"
if [ ! -x "$BIN" ]; then
  BIN=/home/triph/juicer/momonga-llama.cpp/build-volta/bin/llama-server
fi

if [ ! -x "$BIN" ]; then
  echo "[run-qwen4-35b-a3b.sh] Error: llama-server executable not found at: $BIN" >&2
  exit 1
fi

MODEL=${MODEL:-"/mnt/ssd/models/recompute-20261205/gguf/Qwen4-35B-A3B-Uncensored-AD-Q4_K_M.gguf"}
if [ ! -f "$MODEL" ]; then
  echo "[run-qwen4-35b-a3b.sh] Error: Model file not found: $MODEL" >&2
  exit 1
fi

LORA_ARG=()
LORA=${LORA:-"/mnt/ssd/models/Qwen4-35B-A3B-Uncensored-Repair-LoRA.gguf"}
if [ "$LORA" != "none" ] && [ -n "$LORA" ] && [ -f "$LORA" ]; then
  LORA_ARG=(--lora "$LORA")
fi

MMPROJ_ARG=()
MMPROJ=${MMPROJ:-"/mnt/ssd/models/mmproj-Qwen4-35B-A3B-F16.gguf"}
if [ "$MMPROJ" != "none" ] && [ -n "$MMPROJ" ] && [ -f "$MMPROJ" ]; then
  MMPROJ_ARG=(--mmproj "$MMPROJ")
fi

SPEC_ARGS=(--spec-type none)
DRAFT_VOCAB=${DRAFT_VOCAB:-"/mnt/ssd/models/draft-vocab-32k.json"}
if [ "$MTP" = "1" ]; then
  SPEC_ARGS=(
    --spec-type draft-mtp
    --spec-draft-n-max "${DRAFT_NMAX:-2}"
    --spec-draft-n-min 0
    --spec-draft-p-min "${DRAFT_PMIN:-0.50}"
    --spec-draft-p-split 0.1
  )
  if [ "$DRAFT_VOCAB" != "none" ] && [ -n "$DRAFT_VOCAB" ] && [ -f "$DRAFT_VOCAB" ]; then
    SPEC_ARGS+=(--spec-draft-vocab "$DRAFT_VOCAB")
  fi
fi

echo "================================================================="
echo " Starting Qwen4 35B A3B (qwen4exp) Server"
echo " Binary:   $BIN"
echo " Model:    $MODEL"
echo " Port:     $PORT"
echo " Context:  $CTX (KV: $KVK / $KVV)"
echo " LoRA:     ${LORA:-none}"
echo " MMProj:   ${MMPROJ:-none}"
echo " MTP:      $MTP (${SPEC_ARGS[*]})"
echo "================================================================="

# Ensure CUDA graphs are enabled: presence of GGML_CUDA_DISABLE_GRAPHS disables them
env -u GGML_CUDA_DISABLE_GRAPHS "$BIN" \
  -m "$MODEL" \
  -c "$CTX" -fa on -ngl 99 -ncmoe 0 -t 4 -tb 4 \
  -ctk "$KVK" -ctv "$KVV" -ub "$UB" -b "$B" --poll 50 --parallel 1 \
  "${SPEC_ARGS[@]}" \
  "${LORA_ARG[@]}" "${MMPROJ_ARG[@]}" --load-mode none \
  --alias "Qwen4 35B A3B" \
  --port "$PORT" \
  --host "$HOST" "$@" &
SRV_PID=$!

cleanup() {
  if kill -0 "$SRV_PID" 2>/dev/null; then
    echo "[run-qwen4-35b-a3b.sh] Shutting down llama-server (PID $SRV_PID)..."
    kill -TERM "$SRV_PID" 2>/dev/null || true
    wait "$SRV_PID" 2>/dev/null || true
  fi
}
trap cleanup INT TERM EXIT

if [ "$WARMUP" -eq 1 ]; then
  echo "[run-qwen4-35b-a3b.sh] Waiting for server to become ready on http://${HOST}:${PORT}..."
  for _ in $(seq 1 120); do
    if ! kill -0 "$SRV_PID" 2>/dev/null; then
      echo "[run-qwen4-35b-a3b.sh] Error: server process exited unexpectedly during startup." >&2
      exit 1
    fi
    if curl -s "http://127.0.0.1:${PORT}/health" | grep -q 'ok'; then
      break
    fi
    sleep 1
  done

  echo "[run-qwen4-35b-a3b.sh] Server ready. Running startup graph warm-up..."
  curl -s "http://127.0.0.1:${PORT}/completion" \
    -H "Content-Type: application/json" \
    -d '{"prompt":"warmup","n_predict":1,"temperature":0.25}' > /dev/null 2>&1 || true
  echo "[run-qwen4-35b-a3b.sh] Warm-up complete. Server ready for user requests."
fi

wait "$SRV_PID"
