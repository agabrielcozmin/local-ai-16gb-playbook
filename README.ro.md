# Cum să rulezi Qwen4-35B-A3B (128K Context + Vision) la 50–68 tok/s pe un singur GPU de 16 GB VRAM

Ghid practic, bazat 100% pe benchmark-uri reale, care arată cum poți rula un **model MoE de 35B parametri (`Qwen4-35B-A3B`, 32.8 GB `UD-Q4_K_M`)** cu **context 128K**, **Vision (`mmproj-F16`)** și **speculative decoding nativ (MTP)** la **49–68 tokeni/secundă** pe o singură placă video de **16 GB VRAM (NVIDIA RTX A4000)** + server Dual-CPU — stabil, cu **0 erori OOM**.

> **English version:** [README.md](./README.md)

---

## Pornire Rapidă pentru Începători (1 minut — fără cunoștințe tehnice)

Nu trebuie să știi ce înseamnă niciun flag. Ai 2 variante plug-and-play:

1. **Auto-Tuner automat pe PC-ul tău (Windows & Linux, 0 librării de instalat):**
   ```bash
   python auto_setup.py
   ```
   Detectează automat **placa video (VRAM), procesorul (nuclee + NUMA) și RAM-ul**, calculează profilul optim pentru PC-ul tău și îți generează direct `start_local_ai.bat` (Windows) sau `start_local_ai.sh` (Linux).
   După ce pornești serverul, îți poți măsura viteza reală cu:
   ```bash
   python auto_setup.py --benchmark
   ```
2. **Configurator vizual în browser (fără instalare):**
   👉 **[Deschide Configuratorul Live în Browser](https://agabrielcozmin.github.io/local-ai-16gb-playbook/web/configurator.html)** (sau deschide [`web/configurator.html`](./web/configurator.html) local), alege placa video + RAM-ul din listă și descarcă scriptul gata făcut cu 1 click.

---

## De unde am pornit vs. Unde am ajuns (pe același hardware)

Totul a pornit de la întrebarea: *„29,5 t/s pe Qwen3 14B e o viteză bună pentru AI local?”*
După benchmark-uri sistematice și păstrarea strictă a optimizărilor care au produs câștig real măsurat, diferența pe **exact același server** este:

| Indicator | Punct de plecare (Ollama) | Profil optimizat (`llama.cpp` CUDA) | Salt real |
|---|---|---|---|
| **Model** | `qwen3:14b` (`Q4_K_M`, 9.3 GB) | `Qwen4-35B-A3B` (`UD-Q4_K_M`, 32.8 GB, 3B activi) | Model MoE 35B vs 14B dens |
| **Viteză generare (cod)** | 29,5 t/s | **48,9–57,0 t/s** (până la **68,7 t/s** hot cache) | **1,9× – 2,3× mai rapid** |
| **Context maxim** | 16K – 24K | **128K (131.072)**, validat live la **122K** | **~5× context** |
| **Prefill context lung** | ~45–82 t/s | **537,5 t/s** la 122K (Sparse FA + Q8_0 KV) | **~6× – 11× mai rapid** |
| **Scădere la context lung** | Scade brusc după 24K | Doar **-5,6%** între 91,7K (51,8 t/s) și 121,9K (48,9 t/s) | Aproape plat |
| **Multimodal (Vision)** | Lipsă | **`mmproj-F16` pe CPU (`--no-mmproj-offload`)**, **0 MB VRAM extra** | Analiză screenshot-uri local |
| **Speculative decoding** | Lipsă | **MTP nativ** (`--spec-type draft-mtp --spec-draft-n-max 3`) | **73–83% acceptare** pe cod |
| **VRAM maxim consumat** | ~13,0 GB / 16 GB | **15,37 GB / 16 GB** (stabil, 0 OOM) | Fără crash-uri |

---

## Hardware de referință

- **GPU:** NVIDIA RTX A4000 (16 GB GDDR6 ECC, 448 GB/s bandwidth)
- **CPU:** Dual Intel Xeon E5-2680 v4 @ 2.40 GHz (28 nuclee fizice / 56 threads)
- **RAM:** 54 GB DDR4
- **Stocare:** NVMe SSD
- **Engine:** `llama.cpp` (`llama-server` compilat cu CUDA 12.8, Sparse Flash Attention, MoE in-graph cache, MTP nativ)

---

## Comanda de producție (profil stabil)

Scriptul complet parametrizat se află în [`scripts/run-qwen4-16gb.sh`](./scripts/run-qwen4-16gb.sh):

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

## Cele 7 descoperiri cheie (de ce merge atât de repede)

1. **Cache dinamic MoE pe GPU + `--moe-cache-cpu-share 0.35`:**
   - Un model de 32.8 GB nu încape în 16 GB VRAM. `--cpu-moe` + `--moe-cache-mib 9000` ține straturile dense și experții fierbinți pe GPU.
   - La benchmark-ul live, reducerea `--moe-cache-cpu-share` de la `0.70` la **`0.35`** a urcat viteza de generare de la **~49 t/s la 57,0 t/s** și prefill-ul de la ~350 t/s la **422,1 t/s**, la exact același VRAM (~15,3 GB).
2. **MTP Speculative Decoding nativ (`--spec-type draft-mtp --spec-draft-n-max 3`):**
   - Pe cod structurat (TypeScript, React, Express, Zod), rata de acceptare MTP ajunge la **73,5% – 82,8%**, dublând practic viteza efectivă fără să consume VRAM cu un al doilea model draft.
3. **Embeddings pe CPU (`-ot "per_layer_token_embd=CPU" --load-mode none --lazy-mode on`):**
   - Eliberează VRAM critic ca să poți ține simultan **128K KV cache `q8_0`** + **9 GB cache MoE** sub 15,4 GB VRAM.
4. **KV Cache `q8_0` egalează sau bate `q4_0` (`-ctk q8_0 -ctv q8_0 -fa on`):**
   - Datorită kernel-ului Sparse Flash Attention din `llama.cpp`, `q8_0` a egalat sau depășit `q4_0` ca viteză, păstrând precizia intactă până la **122K tokeni** (537,5 t/s prefill, 48,9 t/s decode).
5. **Vision fără niciun MB de VRAM în plus (`--no-mmproj-offload`):**
   - Rulând `mmproj-F16.gguf` pe CPU, analiza a 2 screenshot-uri complete (desktop + mobile) durează ~41,4 s cu **0 MB creștere de VRAM**.
6. **Tuning NUMA pe Dual-CPU (`--numa distribute -t 20` + `kernel.numa_balancing=0`):**
   - Dezactivarea NUMA auto-balancing în Linux (`sudo sysctl -w kernel.numa_balancing=0`) elimină blocajele între procesoare. Folosirea a 20 din 28 nuclee fizice (`-t 20`) a dat rezultate mai bune decât 24 sau 28.
7. **Prompt Cache în RAM (`--cache-ram 8192`) + Prefix comun între agenți:**
   - În fluxuri multi-agent (Backend + Frontend + QA), un prefix comun identic byte-for-byte (cu hash SHA-256 `prefixVersion`) a produs **90% – 99,7% KV cache hit rate**. Vezi ghidul detaliat în [`docs/multi-agent-kv-caching.md`](./docs/multi-agent-kv-caching.md).

---

## Adaptare rapidă pentru alte plăci video

| VRAM GPU | `--moe-cache-mib` recomandat | Context `-c` | KV Cache | Observații |
|---|---|---|---|---|
| **12 GB** (RTX 3060 / 4070) | `5500` – `6000` | `65536` (64K) | `q8_0` (sau `q4_0` pt 128K) | Păstrează `--no-mmproj-offload` |
| **16 GB** (RTX A4000 / 4060 Ti / 4070 Ti Super) | `9000` (stabil 128K+Vision) / `9800` (vârf) | `131072` (128K) | `q8_0` | **Profil validat în producție** |
| **24 GB** (RTX 3090 / 4090 / A5000) | `16000` – `17500` | `131072` (128K) | `q8_0` | Poți lăsa și `mmproj` pe GPU |

---

## Fișiere incluse

- [`scripts/run-qwen4-16gb.sh`](./scripts/run-qwen4-16gb.sh) — Scriptul de pornire parametrizat
- [`scripts/llama-server.service`](./scripts/llama-server.service) — Template `systemd` pentru Linux
- [`docs/benchmarks.md`](./docs/benchmarks.md) — Toate tabelele de benchmark măsurate live
- [`docs/multi-agent-kv-caching.md`](./docs/multi-agent-kv-caching.md) — Arhitectura de KV Cache Reuse pentru agenți locali

---

## Inspirație, Credite & Referințe Exacte

Acest proiect a fost construit prin benchmark-uri live pas cu pas, inspirat și ajutat direct de următoarele PR-uri, repo-uri și proiecte open-source:

- **[llama.cpp (`ggml-org/llama.cpp`)](https://github.com/ggml-org/llama.cpp)** *(testat pe build `b13385`+, CUDA 12.8)*:
  - **[PR #33682](https://github.com/ggml-org/llama.cpp/pull/33682)** — kernel-ul Sparse Flash Attention (motivul pentru care `Q8_0` KV cache a egalat sau bătut `Q4_0` până la 122K context fără pierdere de calitate).
  - **[PR #33963](https://github.com/ggml-org/llama.cpp/pull/33963)**, **PR #33695** și **[Discussion #33910](https://github.com/ggml-org/llama.cpp/discussions/33910)** — cache-ul dinamic MoE GPU/CPU (`--cpu-moe`, `--moe-cache-mib`, `--moe-cache-cpu-share`), speculative decoding MTP și discuțiile de tuning pentru Qwen4.
- **Proiecte din comunitate pentru accelerare & benchmark Qwen4:**
  - **[daragoncosme-rgb/qwen4-llamacpp-accel](https://github.com/daragoncosme-rgb/qwen4-llamacpp-accel)** — tehnici și idei de accelerare Qwen4 pe `llama.cpp`.
  - **[ibockowsky/qwen4-llama-bench](https://github.com/ibockowsky/qwen4-llama-bench)** — metodologie de benchmark și teste de referință pentru Qwen4 pe `llama.cpp`.
- **[Unsloth (`unsloth/Qwen4-35B-A3B-GGUF`)](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF)** & **[Ghidul Unsloth MTP](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/blob/main/MTP/README.md)** — quantizările dinamice `UD-Q4_K_M`, proiectorul Vision `mmproj-F16.gguf` și documentația MTP / DFlash2.
- **Echipa Qwen** — arhitectura MoE `Qwen4-35B-A3B` (~3B parametri activi/token + capete MTP native), care a deblocat 50–68 tok/s pe cod pe o singură placă de 16 GB VRAM.
- **[Ollama](https://ollama.com/)** — punctul de plecare (`qwen3:14b` @ 29,5 tok/s), unde am validat prima dată paralelizarea și reutilizarea KV cache-ului înainte de a trece la `llama.cpp` pentru control fin pe MoE.
- **Metodologia „AI Executant + AI Auditor”** — fiecare optimizare din acest repo a fost validată lucrând în tandem între un agent AI pe server (care rula benchmark-urile live) și un AI în rol de arhitect/auditor strict (ChatGPT), care a cerut mereu măsurători reale și a eliminat orice flag fără câștig demonstrat.
- **[r/LocalLLaMA](https://www.reddit.com/r/LocalLLaMA/)** — discuțiile din comunitate care au inspirat testarea `kernel.numa_balancing=0`, `-ot per_layer_token_embd=CPU` și sweep-ul pe `--moe-cache-cpu-share`.
