#!/bin/bash
# ==============================================================================
# Script Name: run-qwen4-35b-a3b.sh
# Description: Launch verified configuration for Qwen4-35B-A3B (qwen4exp) with
#              Repair LoRA, F16 Vision Projector, and DFlash2 on Jetson AGX Xavier (sm_72).
#
# Hardware: Jetson AGX Xavier (sm_72 Volta, 30 GB unified LPDDR4x memory)
# Architecture: qwen4exp (30 GDN + 10 QSA sparse attention + 1 NextN MTP blk.40,
#               256 experts / 8 active, 248,320 vocab, 14.08 GB lazy PLE table)
# Model:  /mnt/ssd/models/AtomicChat-Qwen4-35B-A3B-Uncensored/Qwen4-35B-A3B-Uncensored-AD-Q4_K_M.gguf
# Draft:  /mnt/ssd/models/Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf (DFLASH2=1 default)
# LoRA:   /mnt/ssd/models/AtomicChat-Qwen4-35B-A3B-Uncensored/Qwen4-35B-A3B-Uncensored-Repair-LoRA.gguf
# MMProj: /mnt/ssd/models/mmproj-Qwen4-35B-A3B-F16.gguf
# Vocab:  /mnt/ssd/models/draft-vocab-qwen4-64k.json
# Default Port: 8088
# Default Context: 16384
#
# Key Features & Optimizations:
#   - Auto CPU-mmap lazy-loading for per_layer_token_embd.weight on iGPU (--load-mode none)
#   - DFlash2 block-diffusion speculative decoding (DFLASH2=1 default when draft model exists):
#     hc_mixed tap, 64k+1024 dynamic draft vocab, fused dflash2_conv, SWA inject skip, --backend-sampling
#   - --cache-ram 0 disables multi-request RAM checkpoint accumulation (~29 GiB UMA safety)
#   - QSA sparse FlashAttention + BF16/F32 prefill Tensor Core routing + Volta F32/BF16 MMVF hoist & bs=64/32 + top_k_rows rank precompute
#   - Dense MMVQ i-outer/j-inner & Turing M=2..4 Q8_0 nwarps=2,Q4_K nwarps=1,rpb=4 + MoE 2-row sub-warp (c_rows_per_warp=2, nw=2) +
#     ctx_dft scheduler separation + compact vsub top_k in DFlash2
#   - Throughput (DFlash2, T=0.25, all 3 attachments): 40.90 tok/s math/code (40.38 T=0, ABBA 42.62),
#     34.91-36.88 tok/s 8k code (36.98 T=0), 27.27 tok/s ServerBench t1, prefill 366.0-386.4 tok/s
#   - Throughput (Plain, DFLASH2=0): 21.73 tok/s (T=0) / 21.25 tok/s (T=0.25),
#     374.2-391.5 tok/s prefill (2.4k -> 13.7k tokens)
#
# Usage:
#   ./run-qwen4-35b-a3b.sh              # Default DFlash2 profile (16k ctx, port 8088)
#   DFLASH2=0 ./run-qwen4-35b-a3b.sh    # Plain profile (no draft model)
#   MTP=1 ./run-qwen4-35b-a3b.sh        # Legacy MTP depth-2 coding profile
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
DRAFT_MODEL=${DRAFT_MODEL:-"/mnt/ssd/models/Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf"}
if [ -z "${DFLASH2+x}" ]; then
  if [ "$MTP" != "1" ] && [ -f "$DRAFT_MODEL" ]; then
    DFLASH2=1
  else
    DFLASH2=0
  fi
fi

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
CACHE_RAM=${CACHE_RAM:-0}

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

MODEL=${MODEL:-"/mnt/ssd/models/AtomicChat-Qwen4-35B-A3B-Uncensored/Qwen4-35B-A3B-Uncensored-AD-Q4_K_M.gguf"}
if [ ! -f "$MODEL" ]; then
  echo "[run-qwen4-35b-a3b.sh] Error: Model file not found: $MODEL" >&2
  exit 1
fi

LORA_ARG=()
LORA=${LORA:-"/mnt/ssd/models/AtomicChat-Qwen4-35B-A3B-Uncensored/Qwen4-35B-A3B-Uncensored-Repair-LoRA.gguf"}
if [ "$LORA" != "none" ] && [ -n "$LORA" ] && [ -f "$LORA" ]; then
  LORA_ARG=(--lora "$LORA")
fi

MMPROJ_ARG=()
MMPROJ=${MMPROJ:-"/mnt/ssd/models/mmproj-Qwen4-35B-A3B-F16.gguf"}
if [ "$MMPROJ" != "none" ] && [ -n "$MMPROJ" ] && [ -f "$MMPROJ" ]; then
  MMPROJ_ARG=(--mmproj "$MMPROJ")
fi

SPEC_ARGS=(--spec-type none)
if [ "$DFLASH2" = "1" ]; then
  DRAFT_VOCAB=${DRAFT_VOCAB:-"/mnt/ssd/models/draft-vocab-qwen4-64k.json"}
  SPEC_ARGS=(
    --spec-type draft-dflash2
    -md "$DRAFT_MODEL"
    --spec-draft-ngl 99
    --spec-draft-n-max "${DRAFT_NMAX:-3}"
    --spec-draft-n-min 0
    --spec-draft-p-min "${DRAFT_PMIN:-0.0}"
    --spec-draft-n-ubatch "${DRAFT_UB:-256}"
  )
  if [ "$DRAFT_VOCAB" != "none" ] && [ -n "$DRAFT_VOCAB" ] && [ -f "$DRAFT_VOCAB" ]; then
    SPEC_ARGS+=(--spec-draft-vocab "$DRAFT_VOCAB")
  fi
elif [ "$MTP" = "1" ]; then
  DRAFT_VOCAB=${DRAFT_VOCAB:-"/mnt/ssd/models/draft-vocab-32k.json"}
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
echo " Context:  $CTX (KV: $KVK / $KVV, cache-ram: $CACHE_RAM)"
echo " LoRA:     ${LORA:-none}"
echo " MMProj:   ${MMPROJ:-none}"
echo " Spec:     DFLASH2=$DFLASH2 MTP=$MTP (${SPEC_ARGS[*]})"
echo "================================================================="

# Ensure CUDA graphs are enabled: presence of GGML_CUDA_DISABLE_GRAPHS disables them
env -u GGML_CUDA_DISABLE_GRAPHS "$BIN" \
  -m "$MODEL" \
  -c "$CTX" -fa on -ngl 99 -ncmoe 0 -t 4 -tb 4 \
  -ctk "$KVK" -ctv "$KVV" -ub "$UB" -b "$B" --poll 50 --parallel 1 \
  --cache-ram "$CACHE_RAM" --backend-sampling \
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
