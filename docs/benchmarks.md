# Measured Benchmarks (RTX A4000 16 GB + Dual Xeon E5-2680 v4)

All numbers below were measured live on the same machine:
- **GPU:** NVIDIA RTX A4000 16 GB GDDR6 ECC (448 GB/s)
- **CPU:** Dual Intel Xeon E5-2680 v4 (28 physical cores / 56 threads), `kernel.numa_balancing=0`
- **RAM:** 54 GB DDR4
- **Model:** `Qwen4-35B-A3B` (`UD-Q4_K_M`, 32.8 GB total, ~3B active parameters/token)

---

## 1. Initial Comparison: `qwen3:14b` (Ollama) vs `Qwen4-35B-A3B` (`llama.cpp` + MTP + MoE Cache)

### Baseline (`qwen3:14b` Q4_K_M, 9.3 GB, 100% on GPU via Ollama)
- `OLLAMA_FLASH_ATTENTION=1`, `OLLAMA_KV_CACHE_TYPE=q8_0`, `OLLAMA_CONTEXT_LENGTH=24576`, `OLLAMA_NUM_PARALLEL=2`
- Single slot: **29.5 – 33.0 tok/s**
- Two parallel slots: **~25 tok/s per slot (~50 tok/s aggregate)**
- VRAM: ~13.0 GB / 16 GB

### After Switching to `Qwen4-35B-A3B` (`UD-Q4_K_M`, 16K context, `q8_0` KV, MTP `n-max=3`, MoE Cache 9000 MiB)

| Workload | Decode Speed | Prompt Eval | MTP Acceptance |
|---|---:|---:|---:|
| React 19 + TypeScript (warm-up) | **59.0 tok/s** | 26.1 tok/s | **73.5%** |
| Express + Zod (hot MoE cache) | **68.7 tok/s** | 45.1 tok/s | **82.8%** |
| Romanian prose | **39.0 tok/s** | 58.7 tok/s | 25.5% |

- VRAM used: **13.18 GB / 16 GB** (~3 GB headroom)
- RAM used: **23.66 GB / 54 GB**

---

## 2. `--moe-cache-cpu-share` Sweep (128K Context + MTP + Vision)

Testing how much MoE compute to leave on CPU vs GPU cache (`--moe-cache-mib 9800`, `-t 20`, `numa_balancing=0`):

| `--moe-cache-cpu-share` | Cold Warmup | Warm Romanian | Warm Code (~700 tok) | Prefill (~700 tok) | Peak VRAM |
|---|---:|---:|---:|---:|---:|
| `0.70` (v1 baseline) | 31.1 tok/s | 42.9–49.5 tok/s | ~49.0 tok/s | ~350.0 tok/s | 15,365 MiB |
| `0.00` | **38.2 tok/s** | 45.6 tok/s | 51.3 tok/s | 397.4 tok/s | 15,323 MiB |
| **`0.35` (Winner)** | 36.5 tok/s | **46.7 tok/s** | **57.0 tok/s** | **422.1 tok/s** | **15,325 MiB** |

**Takeaway:** `0.35` delivered **+16% decode speed** and **+20% prefill speed** over `0.70` at the exact same VRAM footprint.

---

## 3. Long-Context Scaling Stress Test (11.4K → 121.9K Tokens, `Q8_0` KV + Sparse Flash Attention)

Tested with `Q8_0` KV cache (`-ctk q8_0 -ctv q8_0 -fa on`), Vision (`mmproj-F16`) loaded on CPU, MTP `n-max=3`:

| Effective Context | Decode Speed | Notes |
|---|---:|---|
| 11.4K tokens | **51.1 tok/s** | Baseline |
| 45.8K tokens | **51.3 tok/s** | 0% drop |
| 91.7K tokens | **51.8 tok/s** | 0% drop |
| **121.9K tokens** | **48.9 tok/s** | Only **-5.6%** drop vs 91.7K; **537.5 tok/s prefill**, **81.4% MTP**, **15,379 MiB VRAM peak**, **0 OOM** |

---

## 4. Multimodal Vision Overhead (`--mmproj mmproj-F16.gguf --no-mmproj-offload`)

- **Test:** 2 full-page screenshots (Desktop + Mobile UI inspection)
- **Total wall time:** **41.4 seconds**
- **Prefill:** **69.3 tok/s**
- **Decode:** **39.3 tok/s**
- **Measured VRAM increase:** **0 MB** (stays at ~15.37 GB peak, 0 OOM)

---

## 5. Sustained Multi-Agent Production Workload (26.8-Minute Build)

Real autonomous full-stack build (Backend + Frontend + QA Bug-Fixer loop):
- **Total tokens processed:** 136,065 tokens (76,583 prompt + 59,482 completion)
- **KV Cache Hit Rates:**
  - Backend Engineer: **99.7%**
  - Frontend Designer: **69.9%**
  - QA Bug-Fixer (3 passes): **90% – 93%**
- **Hardware stability (201 samples @ 5s):** VRAM peak **15,365 MiB** (612 MiB free), GPU utilization **98%**, **0 OOM**.
