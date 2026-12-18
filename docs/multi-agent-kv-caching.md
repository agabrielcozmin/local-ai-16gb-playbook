# Achieving 90–99% KV Cache Hit Rates in Local Multi-Agent Workflows

Raw decode speed (tok/s) is only half the battle when running local coding agents. If every agent turn re-evaluates a 12K–25K prompt from scratch, your local GPU spends most of its time in prefill.

Here are the architectural patterns that pushed our local multi-agent builder to **90–99.7% KV cache reuse**.

---

## 1. Byte-for-Byte Identical Shared Prefix (`SharedPrefix` + `prefixVersion`)

`llama.cpp`'s prompt cache (`--cache-ram 8192`) matches prefixes **strictly byte-for-byte**. Even a single changing timestamp, random ID, or reordered file path at the top of the prompt invalidates the entire KV cache.

**Rule:** Split every agent prompt into two strict layers:
1. **Layer 1 — Frozen Shared Prefix (identical across all agents in the same wave):**
   - System rules & stack invariants
   - Project `fileTree` snapshot
   - Key files snapshot
   - `SharedContract` (API routes & TypeScript types)
   - Validated error-prevention lessons (capped, e.g., max 5 lessons / ≤600 tokens)
2. **Layer 2 — Dynamic Agent Suffix (varies per agent/turn):**
   - Agent role (`Backend Engineer`, `Frontend Designer`, `QA Bug-Fixer`)
   - Specific task / error report

Compute a deterministic **SHA-256 `prefixVersion`** over the exact serialized Layer 1 string:
- Build the snapshot **once per autonomous wave**, never independently inside each sub-agent.
- Verify in unit tests that `Backend` and `Frontend` inside the same wave receive the **exact same `prefixVersion`**.
- Rebuild the snapshot only at the boundary of the next wave (keeping the same `orchestrationId`, bumping `waveId` and `prefixVersion`).

---

## 2. Persistent Requirements Ledger (`REQUIREMENTS.json`) + Completion Gate

Local 30B–35B models struggle to hold 20–35 feature requirements in one pass without summarizing sections into `"coming soon"` placeholders.

**Solution:**
1. Extract all user requirements into a persistent `REQUIREMENTS.json` ledger on disk (with continuation handling when `finishReason === 'length'` and deduplication by stable IDs).
2. Run autonomous **waves** of 2–3 requirements at a time.
3. After each wave passes TypeScript + Playwright QA, re-read `REQUIREMENTS.json` from disk and audit what is actually implemented.
4. **Hard guardrails in `write_file`:**
   - **Anti-placeholder:** Reject writes introducing `"coming soon"`, `"to be implemented"`, `"TODO: implement"` into UI components.
   - **Anti-shrink:** Reject overwriting large existing files (>6 KB) if the new version drops >45% of lines (prevents models from accidentally wiping previously completed tabs/modules).

---

## 3. Deterministic + Vision QA (Preventing False `PASS`)

Never trust either LLM Vision alone (can hallucinate) or geometric DOM checks alone (misses unreplaced starter templates):
- **Functional QA (Playwright):** Check `tsc`, runtime console errors, HTTP 5xx/404, API contract JSON responses (catching Vite SPA `text/html` fallbacks), and **visible boilerplate detection** in rendered DOM text.
- **Visual QA (Local `mmproj` Vision):** Inspect Desktop + Mobile screenshots, cross-confirming findings against DOM measurements. Never downgrade an unconfirmed `CRITICAL` finding to `PASS` — mark it `REVIEW_REQUIRED` (`ok: false`).

---

## 4. Disciplined Error Learning Loop (Without Polluting Prompts)

Instead of dumping raw errors into prompts:
1. Separate **Error Observations** (normalized, deduplicated raw events) from **Error Lessons** (`CANDIDATE` → `VALIDATED` → `STALE` / `REJECTED`).
2. Promote a general rule to `VALIDATED` only after clean remediation across **≥2 distinct builds** with **0 regressions** (never promote infrastructure timeouts or flaky network errors).
3. Track a **Stack Fingerprint** from actually installed dependency versions (`node_modules/<pkg>/package.json`) so framework major upgrades automatically transition old lessons to `STALE`.
4. Inject at most **5 validated lessons (≤600 tokens)** into Layer 1 of the Shared Prefix — keeping `lessonSetHash` coupled to `prefixVersion`.
