#!/usr/bin/env bash
# Production launcher for Qwen4-35B-A3B (UD-Q4_K_M) on a 16 GB VRAM GPU + Multi-Core CPU
# Tested on: NVIDIA RTX A4000 16 GB + Dual Xeon E5-2680 v4 (54 GB RAM)
# Performance: 48.9–57.0 tok/s (up to 68.7 tok/s hot cache), 128K context, Vision enabled, 0 OOM

set -euo pipefail

# --- Configurable Paths & Settings (override via environment variables) ---
LLAMA_DIR="${LLAMA_DIR:-/opt/llama-cpp}"
LLAMA_BIN="${LLAMA_BIN:-${LLAMA_DIR}/llama-server}"
MODEL_PATH="${MODEL_PATH:?Set MODEL_PATH to your Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf}"
MMPROJ_PATH="${MMPROJ_PATH:-}"   # Optional: set to mmproj-F16.gguf to enable Vision on CPU

HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-11435}"
MODEL_ALIAS="${MODEL_ALIAS:-qwen4-35b-a3b}"

# GPU / MoE Tuning (16 GB VRAM defaults)
MOE_CACHE_MIB="${MOE_CACHE_MIB:-9000}"          # 9000 MiB safe for 128K + Vision; 5500 for 12GB; 16500 for 24GB
MOE_CACHE_CPU_SHARE="${MOE_CACHE_CPU_SHARE:-0.35}"
CTX_SIZE="${CTX_SIZE:-131072}"                  # 128K context
THREADS="${THREADS:-20}"                        # ~70% of physical cores on Dual-CPU
CACHE_RAM_MIB="${CACHE_RAM_MIB:-8192}"          # 8 GB RAM prompt cache for multi-agent KV reuse

export LD_LIBRARY_PATH="${LLAMA_DIR}:${LD_LIBRARY_PATH:-}"

ARGS=(
  -m "$MODEL_PATH"
  --alias "$MODEL_ALIAS"
  --host "$HOST"
  --port "$PORT"
  --jinja
  --numa distribute
  -ngl 99
  --cpu-moe
  --moe-cache-mib "$MOE_CACHE_MIB"
  --moe-cache-cpu-share "$MOE_CACHE_CPU_SHARE"
  -ot "per_layer_token_embd=CPU"
  --load-mode none
  --lazy-mode on
  -c "$CTX_SIZE"
  -np 1
  -b 2048
  -ub 1024
  -ctk q8_0
  -ctv q8_0
  -fa on
  -t "$THREADS"
  --cache-ram "$CACHE_RAM_MIB"
  --spec-type draft-mtp
  --spec-draft-n-max 3
)

# Optional Vision support with 0 MB extra VRAM (runs mmproj on CPU)
if [[ -n "$MMPROJ_PATH" ]]; then
  ARGS+=(--mmproj "$MMPROJ_PATH" --no-mmproj-offload)
fi

exec "$LLAMA_BIN" "${ARGS[@]}"
