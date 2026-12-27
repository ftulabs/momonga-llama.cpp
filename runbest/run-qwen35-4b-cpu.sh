#!/bin/bash
# ==============================================================================
# Script Name: run-qwen35-4b-cpu.sh
# Description: Unified Qwen3.5-4B launcher for x86-64 AVX-VNNI CPUs (Raptor Lake class).
#
# Optimizes for:
#   - Both single-user latency and multi-user swarm throughput in one config.
#   - Uses native AVX-VNNI Q4_0/Q4_K/Q5_K/Q6_K 8x8 repack kernels and physical P-core pinning.
#   - Reserves 4 concurrent slots (-np 4) with unified q8_0 KV cache and continuous batching:
#       * 1 active user runs near full single-user speed (no core/kernel compromise).
#       * Under load, up to 4 users share the box; pair with least-loaded routing across
#         the fleet (1 user per desktop first, then stack additional users per box).
#   - Keeps multi-turn chats warm with 4 checkpoints per chat and a RAM prompt cache.
#   - See findings/qwen3.5-4b/2026-12-27-x67-avxvnni-dflash2-mtp.md for measurements.
#
# Usage:
#   ./runbest/run-qwen35-4b-cpu.sh                      # Default: Q4_0 + DFlash2 n_max=3, -np 4
#   N_PARALLEL=1 CACHE_RAM=0 ./runbest/run-qwen35-4b-cpu.sh   # Minimal RAM / cold benchmark mode
#   SPEC_MODE=mtp ./runbest/run-qwen35-4b-cpu.sh        # Lower burst TTFT when prefills collide
#   SPEC_MODE=none ./runbest/run-qwen35-4b-cpu.sh       # Plain batched decode (no draft RAM)
#   MODEL_VARIANT=q4_k_m ./runbest/run-qwen35-4b-cpu.sh # Prefer Q4_K_M over Q4_0
#   ./runbest/run-qwen35-4b-cpu.sh 16384                # Override shared unified KV context size
# ==============================================================================
set -euo pipefail

if [ "${1:-}" = "-h" ] || [ "${1:-}" = "--help" ]; then
  sed -n "2,/^# ======/p" "$0" | sed -e "s/^# //" -e "s/^#$//"
  exit 0
fi

CTX=${1:-32768}
[ $# -gt 0 ] && shift

# Paths and model selection.
BASE_DIR=${BASE_DIR:-"$HOME/lfm3-bench"}
BIN=${BIN:-"$BASE_DIR/llama-server-v7"}
MODEL_VARIANT=${MODEL_VARIANT:-"q4_0"}
HOST=${HOST:-"0.0.0.0"}
PORT=${PORT:-8080}

if [ -z "${MODEL_PATH:-}" ]; then
  if [ "$MODEL_VARIANT" = "q4_k_m" ]; then
    MODEL_PATH="$BASE_DIR/Qwen3.5-4B-Q4_K_M.gguf"
  else
    MODEL_PATH="$BASE_DIR/Qwen3.5-4B-Q4_0.gguf"
  fi
fi

# Speculative mode selection:
#   dflash2: highest decode and aggregate e2e throughput (default).
#   mtp:     lower burst TTFT when multiple prefills land simultaneously.
#   none:    lowest memory footprint; plain decode.
SPEC_MODE=${SPEC_MODE:-"dflash2"}
# Keep N_MAX=3 (M=4) so block_q8_Kx4 hits the AVX-VNNI GEMM path instead of gemv.
N_MAX=${N_MAX:-3}

# Pin threads to physical P-cores (skip HT siblings and E-cores).
# Avoids SMT cache contention and E-core drift; see findings/ for A/B results.
CPUS=${CPUS:-"0,2,4,6,8,10,12,14"}
THREADS=${THREADS:-8}

# Concurrency and multi-turn cache knobs.
N_PARALLEL=${N_PARALLEL:-4}
CTX_CHECKPOINTS=${CTX_CHECKPOINTS:-4}
CACHE_RAM=${CACHE_RAM:-1024}

for f in "$BIN" "$MODEL_PATH"; do
  [ -e "$f" ] || { echo "missing: $f" >&2; exit 1; }
done

DRAFT_ARGS=()
case "$SPEC_MODE" in
  dflash2)
    DRAFT_PATH=${DRAFT_PATH:-"$BASE_DIR/drafts/qwen3.5-4b-dflash2-Q4_K_M-d2t98k-Q4_0.gguf"}
    [ -e "$DRAFT_PATH" ] || { echo "missing draft: $DRAFT_PATH" >&2; exit 1; }
    DRAFT_ARGS=(
      -md "$DRAFT_PATH"
      --spec-type draft-dflash2
      --spec-draft-n-max "$N_MAX"
      --spec-draft-p-min 0.0
      -td "$THREADS"
    )
    ;;
  mtp)
    DRAFT_PATH=${DRAFT_PATH:-"$BASE_DIR/drafts/mtp-Qwen3.5-4B-Q4_0.gguf"}
    [ -e "$DRAFT_PATH" ] || { echo "missing draft: $DRAFT_PATH" >&2; exit 1; }
    DRAFT_ARGS=(
      -md "$DRAFT_PATH"
      --spec-type draft-mtp
      --spec-draft-n-max "$N_MAX"
      --spec-draft-p-min 0.0
      -td "$THREADS"
    )
    ;;
  none)
    ;;
  *)
    echo "unknown SPEC_MODE: $SPEC_MODE (expected dflash2, mtp, or none)" >&2
    exit 1
    ;;
esac

# Optional chat template override (set CHAT_TEMPLATE_FILE=/path/to/qwen35-4b-chat.jinja
# to avoid re-reading previous assistant turns on multi-turn follow-ups).
TEMPLATE_ARGS=()
if [ -n "${CHAT_TEMPLATE_FILE:-}" ]; then
  [ -e "$CHAT_TEMPLATE_FILE" ] || { echo "missing template: $CHAT_TEMPLATE_FILE" >&2; exit 1; }
  TEMPLATE_ARGS=(--jinja --chat-template-file "$CHAT_TEMPLATE_FILE")
fi

# LD_LIBRARY_PATH picks up bundled libgomp.so.1 if present alongside the binary.
# OMP_WAIT_POLICY=ACTIVE avoids kernel futex sleep overhead across OpenMP barriers.
export LD_LIBRARY_PATH="$BASE_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export OMP_WAIT_POLICY=ACTIVE

# --kv-unified shares one context pool across all slots.
# --cont-batching interleaves prefills and decodes without stalling other users.
# -ctk/-ctv q8_0 cuts KV cache RAM roughly in half vs f16.
# --ctx-checkpoints + --cache-ram keep returning chats warm without excessive RAM use.
exec taskset -c "$CPUS" "$BIN" \
  -m "$MODEL_PATH" \
  --host "$HOST" --port "$PORT" \
  -c "$CTX" \
  -np "$N_PARALLEL" \
  --kv-unified \
  --cont-batching \
  --flash-attn on \
  --cache-type-k q8_0 --cache-type-v q8_0 \
  --ctx-checkpoints "$CTX_CHECKPOINTS" \
  --cache-ram "$CACHE_RAM" \
  -t "$THREADS" -tb "$THREADS" \
  -b 2048 -ub 512 \
  "${TEMPLATE_ARGS[@]}" \
  "${DRAFT_ARGS[@]}" \
  "$@"
