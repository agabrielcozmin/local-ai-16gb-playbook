# Running Qwen4-35B-A3B (128K Context + Vision) at 73–91 tok/s on a Single 16 GB GPU

A real-world, benchmark-backed optimization playbook showing how to run a **35B Mixture-of-Experts (MoE) model (`Qwen4-35B-A3B`, 32.8 GB `UD-Q4_K_M`)** with **128K context**, **Vision (`mmproj-F16`)**, and **native MTP speculative decoding** on a single **16 GB VRAM GPU (NVIDIA RTX A4000)** paired with a Dual-CPU server — with **0 OOMs**.

> **v2 Update (`RustingStrata v1.8.6` Parity Benchmarks):** Following community feedback on `r/LocalLLM` (thanks to `u/Status_Bed_3394` & `u/Objective_Pepper_217`!), we ran strict SHA-256 prompt-parity benchmarks comparing our tuned `llama.cpp` baseline against **`RustingStrata v1.8.6`** on the exact same 16 GB RTX A4000. **Result: 1.79×–2.54× faster prefill (up to 1,393.5 tok/s) and +62–67% faster decode (73.6–84.7 tok/s, peak 91.4 tok/s)!**

> **Prefer Romanian?** Read the full Romanian guide in [README.ro.md](./README.ro.md).

---

## Quick Start for Beginners (1 Minute — No Technical Setup Needed)

Don't want to tune flags manually? Choose either option:

1. **Automatic Hardware Auto-Tuner (Windows & Linux, zero dependencies):**
   ```bash
   python auto_setup.py
   ```
   It automatically detects your **GPU VRAM, CPU cores, NUMA topology, and RAM**, picks the optimal MoE cache / context / KV settings for your exact machine, and generates a ready-to-run `start_local_ai.bat` (Windows) or `start_local_ai.sh` (Linux).
   After starting your server, verify your real speed with:
   ```bash
   python auto_setup.py --benchmark
   ```
2. **Interactive Web Configurator (zero install — opens in any browser):**
   👉 **[Open the Live Web Configurator](https://agabrielcozmin.github.io/local-ai-16gb-playbook/web/configurator.html)** (or open [`web/configurator.html`](./web/configurator.html) locally), pick your GPU/RAM/CPU from the dropdowns, and download your ready-to-run launcher with 1 click.

---

## The Jump: Ollama → `llama.cpp` → `RustingStrata v1.8.6`

We started with a simple question: *"Is 29.5 tok/s on Qwen3 14B good for local AI?"*
Here is the verified 3-stage progression on the **exact same 16 GB RTX A4000 + Dual Xeon server**:

| Metric | Stage 1: Ollama (`qwen3:14b`) | Stage 2: Tuned `llama.cpp` (`Qwen4-35B-A3B`) | Stage 3: **`RustingStrata v1.8.6`** (`Qwen4-35B-A3B`) |
|---|---|---|---|
| **Decode speed (code)** | 29.5 tok/s | 45.1–57.0 tok/s (hot peak 68.7) | **73.6–84.7 tok/s** (**peak 91.4 tok/s**) |
| **Prefill @ 8K** | ~45–82 tok/s | 547.7 tok/s (TTFT 14.9 s) | **1,393.5 tok/s** (TTFT **5.9 s** · **2.54×**) |
| **Prefill @ 32K** | — | 558.6 tok/s (TTFT 60.0 s) | **1,248.8 tok/s** (TTFT **26.8 s** · **2.24×**) |
| **Prefill @ 64K** | — | 555.0 tok/s (TTFT 121.7 s) | **1,111.9 tok/s** (TTFT **60.3 s** · **2.00×**) |
| **Prefill @ 120K** | — | 544.4 tok/s (TTFT 228.8 s) | **976.4 tok/s** (TTFT **127.0 s** · **1.79×**) |
| **Context & KV** | 16K–24K | 128K (`q8_0`, Sparse FA) | **128K (`q8`, MTP=3)** |
| **Multimodal (Vision)** | None | `mmproj-F16` on CPU (0 MB VRAM) | **`mmproj-F16` verified PASS** |
| **Peak VRAM** | ~13.0 GB / 16 GB | 15.37 GB / 16 GB (0 OOM) | **15.61 GB / 16 GB** (94–97.7% expert hit, 0 OOM) |

> **Full-stack real build impact:** A complete autonomous full-stack build + multi-page Visual QA (4/4 pages PASS, 0 Bug-Fixer cycles, 0 OOM) finished in **8.65 minutes** on `RustingStrata v1.8.6`.
> **Launcher script:** [`scripts/run-qwen4-strata-16gb.sh`](./scripts/run-qwen4-strata-16gb.sh) *(Note: under `systemd`, set `STRATA_NVRTC` to your `libnvrtc.so` path if needed. Also note that `--parallel > 1` automatically disables MTP in RustingStrata v1.8.6 — keep `slots=1` for peak single-stream MTP speed.)*

---

## Reference Hardware

- **GPU:** NVIDIA RTX A4000 (16 GB GDDR6 ECC, 448 GB/s memory bandwidth)
- **CPU:** Dual Intel Xeon E5-2680 v4 @ 2.40 GHz (28 physical cores / 56 threads)
- **RAM:** 54 GB DDR4
- **Storage:** NVMe SSD
- **Runtime:** `llama.cpp` (`llama-server` with CUDA 12.8, Sparse Flash Attention, MoE in-graph cache, native MTP)

*(Works great on any **16 GB GPU** such as RTX 4060 Ti 16GB, RTX 4070 Ti Super, RTX 4080, RTX A4000, or easily scales down/up to 12 GB / 24 GB GPUs — see the adaptation table below.)*

---

## The Production Launch Command

Full parameterized script: [`scripts/run-qwen4-16gb.sh`](./scripts/run-qwen4-16gb.sh)

```bash
llama-server \
  -m "$MODEL_PATH" \
  --alias qwen4-35b-a3b \
  --host 127.0.0.1 \
  --port 11435 \
  --jinja \
  --numa distribute \
  -ngl 99 \
  --cpu-moe \
  --moe-cache-mib 9000 \
  --moe-cache-cpu-share 0.35 \
  -ot "per_layer_token_embd=CPU" \
  --load-mode none \
  --lazy-mode on \
  -c 131072 \
  -np 1 \
  -b 2048 \
  -ub 1024 \
  -ctk q8_0 \
  -ctv q8_0 \
  -fa on \
  -t 20 \
  --cache-ram 8192 \
  --spec-type draft-mtp \
  --spec-draft-n-max 3 \
  --mmproj "$MMPROJ_PATH" \
  --no-mmproj-offload
```

---

## Why Each Flag Matters (The 7 Key Findings)

### 1. Dynamic In-Graph MoE Cache (`--cpu-moe --moe-cache-mib 9000 --moe-cache-cpu-share 0.35`)
A 32.8 GB MoE model cannot fit in 16 GB VRAM. Instead of naively offloading fixed layers, `--cpu-moe` keeps dense attention/shared weights on GPU while caching the hottest MoE experts inside a **9,000 MiB GPU cache**.
- **Crucial finding:** Tuning `--moe-cache-cpu-share` from `0.70` → `0.35` jumped warm decode speed from **~49 t/s to 57.0 t/s** and prefill from **~350 t/s to 422.1 t/s** at the exact same VRAM (~15.3 GB).

### 2. Native Multi-Token Prediction (`--spec-type draft-mtp --spec-draft-n-max 3`)
Qwen4 ships with native MTP heads. With `n-max=3`, acceptance on structured code (TypeScript, React, Express, Zod) reaches **73.5% – 82.8%**, effectively multiplying decode speed without needing a separate draft model in VRAM.

### 3. Keep Token Embeddings on CPU (`-ot "per_layer_token_embd=CPU" --load-mode none --lazy-mode on`)
Offloading `per_layer_token_embd` to CPU frees critical VRAM so you can hold a **128K `q8_0` KV cache** + **9 GB MoE expert cache** safely under 15.4 GB VRAM.

### 4. `Q8_0` KV Cache Beat or Matched `Q4_0` (`-ctk q8_0 -ctv q8_0 -fa on`)
With `llama.cpp`'s Sparse Flash Attention kernel, `q8_0` KV cache matched or outperformed `q4_0` at 8K–32K while preserving full quality all the way to **121.9K tokens** (537.5 t/s prefill, 48.9 t/s decode, 0 OOM).

### 5. Zero-VRAM-Overhead Vision (`--mmproj "$MMPROJ_PATH" --no-mmproj-offload`)
Running `mmproj-F16.gguf` on CPU adds **0 MB VRAM** to peak usage. Processing 2 full-page screenshots (desktop + mobile) takes ~41.4s total (69.3 t/s prefill, 39.3 t/s decode) with zero OOM risk — ideal for automated Visual QA.

### 6. Dual-CPU NUMA Discipline (`--numa distribute -t 20` + `numa_balancing=0`)
On dual-socket Xeon machines, Linux automatic NUMA balancing causes massive cross-socket latency spikes during hybrid MoE inference.
- Disable auto-balancing: `sudo sysctl -w kernel.numa_balancing=0`
- Use physical cores minus headroom (`-t 20` on 28 physical cores outperformed `-t 24` and `-t 28`).

### 7. Large RAM Prompt Cache (`--cache-ram 8192`) + Prefix Versioning
For multi-agent coding workflows, keeping an 8 GB RAM prompt cache and structuring agent prompts with a byte-for-byte identical **Shared Prefix** yields **90% – 99.7% KV cache hit rates** across Backend, Frontend, and QA sub-agents.
- Read the full architecture guide: [`docs/multi-agent-kv-caching.md`](./docs/multi-agent-kv-caching.md).

---

## Adapting to Other GPUs (12 GB – 24 GB VRAM)

| GPU VRAM | Suggested `--moe-cache-mib` | Suggested `-c` (Context) | KV Cache (`-ctk/-ctv`) | Notes |
|---|---|---|---|---|
| **12 GB** (RTX 3060 / 4070) | `5500` – `6000` | `65536` (64K) | `q8_0` (or `q4_0` for 128K) | Keep `--no-mmproj-offload` |
| **16 GB** (RTX A4000 / 4060 Ti / 4070 Ti Super) | `9000` (safe w/ 128K+Vision) or `9800` (max speed) | `131072` (128K) | `q8_0` | **Verified production profile** |
| **24 GB** (RTX 3090 / 4090 / A5000) | `16000` – `17500` | `131072` (128K) | `q8_0` | Can also offload `mmproj` to GPU |

---

## Repository Contents

- [`README.ro.md`](./README.ro.md) — Complete guide in Romanian
- [`scripts/run-qwen4-16gb.sh`](./scripts/run-qwen4-16gb.sh) — Parameterized production launch script
- [`scripts/llama-server.service`](./scripts/llama-server.service) — Clean `systemd` unit template
- [`docs/benchmarks.md`](./docs/benchmarks.md) — Full measured benchmark tables (context scaling 11K→122K, CPU share sweep, MTP, Vision)
- [`docs/multi-agent-kv-caching.md`](./docs/multi-agent-kv-caching.md) — How to achieve 90–99% KV cache hit rates in local multi-agent pipelines

---

## Inspiration, Credits & Exact References

This playbook was built through hands-on live benchmarking, standing on the shoulders of specific PRs, discussions, and open-source projects that made every major speed jump possible:

- **[llama.cpp (`ggml-org/llama.cpp`)](https://github.com/ggml-org/llama.cpp)** *(benchmarked on build `b13385`+, CUDA 12.8)*:
  - **[PR #33682](https://github.com/ggml-org/llama.cpp/pull/33682)** — Sparse Flash Attention kernel (the reason `Q8_0` KV cache matched or outperformed `Q4_0` all the way to 122K context without quality loss).
  - **[PR #33963](https://github.com/ggml-org/llama.cpp/pull/33963)**, **PR #33695**, and **[Discussion #33910](https://github.com/ggml-org/llama.cpp/discussions/33910)** — in-graph MoE GPU/CPU caching (`--cpu-moe`, `--moe-cache-mib`, `--moe-cache-cpu-share`), MTP speculative decoding, and Qwen4 performance discussions.
- **Community Acceleration & Benchmark Projects:**
  - **[daragoncosme-rgb/qwen4-llamacpp-accel](https://github.com/daragoncosme-rgb/qwen4-llamacpp-accel)** — Qwen4 `llama.cpp` acceleration techniques & tuning ideas.
  - **[ibockowsky/qwen4-llama-bench](https://github.com/ibockowsky/qwen4-llama-bench)** — Qwen4 `llama.cpp` benchmarking methodology and reference runs.
- **[Unsloth (`unsloth/Qwen4-35B-A3B-GGUF`)](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF)** & **[Unsloth MTP Guide](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/blob/main/MTP/README.md)** — dynamic `UD-Q4_K_M` GGUF quantizations, `mmproj-F16.gguf` Vision projector, and MTP / DFlash2 documentation.
- **Qwen Team** — the `Qwen4-35B-A3B` MoE architecture (~3B active parameters/token + native MTP heads) that unlocked 50–68 tok/s coding performance on a single 16 GB GPU.
- **[Ollama](https://ollama.com/)** — the starting point (`qwen3:14b` @ 29.5 tok/s) where multi-slot parallelism and KV prefix reuse were first validated before moving to `llama.cpp` for fine-grained MoE control.
- **The "Builder + Strict Auditor" AI Workflow** — every optimization in this repo was validated by pairing a server-side coding agent (running live benchmarks) with a strict AI reviewer/architect (ChatGPT) that demanded real measurements and rejected any flag that didn't prove a real speed or stability gain.
- **[r/LocalLLM](https://www.reddit.com/r/LocalLLM/) (`u/Status_Bed_3394` & `u/Objective_Pepper_217`)** — who challenged our `llama.cpp` numbers and pushed us to benchmark **RustingStrata v1.8.6**, unlocking **1.79×–2.54× faster prefill** and **73–91 tok/s decode** on the same 16 GB RTX A4000!
- **[r/LocalLLaMA](https://www.reddit.com/r/LocalLLaMA/)** — community insights that inspired testing `kernel.numa_balancing=0`, `-ot per_layer_token_embd=CPU`, and sweeping `--moe-cache-cpu-share`.

---

## License

[MIT](./LICENSE) — Use, adapt, and share freely.
