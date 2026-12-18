#!/usr/bin/env bash
# Production launcher for Qwen4-35B-A3B (UD-Q4_K_M) using RustingStrata v1.8.6+ on a 16 GB VRAM GPU
# Verified on: NVIDIA RTX A4000 16 GB + Dual Xeon E5-2680 v4 (54 GB RAM)
# Parity results vs llama.cpp:
#   - Prefill: 1,393.5 tok/s (8K) / 976.4 tok/s (120K) — 1.79x–2.54x faster than llama.cpp
#   - Decode:  73.6–84.7 tok/s (peak 91.4 tok/s)       — +62% to +67% faster than llama.cpp
#   - VRAM:    ~15,615 / 16,376 MiB (0 OOM, Vision mmproj-F16 enabled, 94–97.7% GPU expert hit rate)

set -euo pipefail

STRATA_BIN="${STRATA_BIN:-/opt/rustingstrata/bin/rustingstrata}"
MODEL_PATH="${MODEL_PATH:?Set MODEL_PATH to your Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf}"
MMPROJ_PATH="${MMPROJ_PATH:-}"   # Optional: set to mmproj-F16.gguf for Vision support

HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-11435}"
MODEL_ALIAS="${MODEL_ALIAS:-qwen4-35b-a3b}"

CTX_SIZE="${CTX_SIZE:-131072}"
KV_TYPE="${KV_TYPE:-q8}"
MTP_DRAFT="${MTP_DRAFT:-3}"
THREADS="${THREADS:-20}"
CACHE_RAM_MIB="${CACHE_RAM_MIB:-8192}"
VRAM_MARGIN_MIB="${VRAM_MARGIN_MIB:-512}"

# Note for systemd / non-interactive Linux environments:
# If RustingStrata cannot find libnvrtc automatically, point STRATA_NVRTC to your libnvrtc.so, e.g.:
#   export STRATA_NVRTC="/usr/local/cuda/lib64/libnvrtc.so.12"
if [[ -n "${STRATA_NVRTC:-}" ]]; then
  export STRATA_NVRTC
fi

ARGS=(
  serve
  "$MODEL_PATH"
  --alias "$MODEL_ALIAS"
  --gpu
  --backend cuda
  --ctx "$CTX_SIZE"
  --kv "$KV_TYPE"
  --mtp "$MTP_DRAFT"
  --threads "$THREADS"
  --cache-ram "$CACHE_RAM_MIB"
  --vram-margin "$VRAM_MARGIN_MIB"
  --addr "${HOST}:${PORT}"
)

if [[ -n "$MMPROJ_PATH" ]]; then
  ARGS+=(--mmproj "$MMPROJ_PATH")
fi

exec "$STRATA_BIN" "${ARGS[@]}"
