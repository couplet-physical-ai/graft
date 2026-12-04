<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/couplet-physical-ai/graft/main/assets/graft-lockup-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/couplet-physical-ai/graft/main/assets/graft-lockup-light.svg" />
    <img alt="graft" src="https://raw.githubusercontent.com/couplet-physical-ai/graft/main/assets/graft-lockup-dark.svg" width="280" />
  </picture>
</p>

<h3 align="center">Compile any codebase into a 3.5 MB neural specialist in milliseconds.</h3>

<p align="center">
  Zero backprop · Physically chopped mid-layer decoders · Sub-4 ms GPU inference · 91% fewer frontier prompt tokens
</p>

<p align="center">
  <a href="#quickstart">Quickstart</a> ·
  <a href="#how-it-works">How It Works</a> ·
  <a href="#benchmarks">Benchmarks</a> ·
  <a href="#4-repo-real-code-refactor-case-study">4-Repo Case Study</a> ·
  <a href="#cli-reference">CLI Reference</a> ·
  <a href="LICENSE">MIT License</a>
</p>

---

Every AI coding agent wakes up with amnesia — re-reading the same codebases, schemas, and guardrails over and over through massive frontier prompts.

**Graft** compiles a repository, API contract, or policy corpus directly into a **3.5 MB `.safetensors` specialist adapter** in **milliseconds** using closed-form **FlashLoRA-Ridge** — with **zero gradient descent** and **zero training epochs**. All specialists share one physically chopped mid-layer trunk (`Qwen3-0.6B L14/28`, `Qwen3-4B L18/36`, or `Qwen3.5-9B L20/32`, `lm_head` deleted) and hot-swap in **0.30 ms** over PCIe, letting a single GPU serve thousands of specialists at **883 queries/sec**.

Keep frontier models for the hard 20%. Let 3.5 MB compiled repo brains handle the rest.

---

## Quickstart

Install locally (runs out-of-the-box on any CPU laptop via pure-NumPy mode, or add `[cuda]` for full PyTorch + CUDA Graph mid-layer execution):

```bash
pip install graft-ml               # CPU + CLI (lightweight core: numpy + safetensors)
pip install "graft-ml[server]"     # + FastAPI multi-adapter hot-swap server
pip install "graft-ml[cuda]"       # + PyTorch / Transformers / CUDA mid-layer trunk
```

Compile any repository into a 3.5 MB specialist and query it in 3 commands:

```bash
# 1. Inspect files, SLOC, and estimated prompt tokens
graft scan .

# 2. Compile your codebase into a 3.5 MB .safetensors specialist (0 gradient steps)
graft compile . --out ./repo.graft.safetensors

#    Or compile one or more labeled task specialists (e.g. PR guardrails, routers, auditors) on CUDA:
graft compile ./services --examples ./specialists.json --out ./adapters/ --device cuda

# 3. Query the compiled specialist with zero codebase context in the prompt
graft query ./repo.graft.safetensors "Where is the FlashLoRA-Ridge compiler implemented?"
```

Serve a whole directory of specialists on one shared trunk with sub-millisecond hot-swapping:

```bash
graft serve ./adapters/ --port 8787
```

Reproduce the compile speed, latency, memory footprint, and wrong-adapter causal-swap proof locally:

```bash
graft bench
```

---

## How It Works

```text
  Codebase / Policy Corpus  ──▶  Mid-Layer Chopped Trunk (L14/28, lm_head deleted)
                                        │
                                        ▼
                            Thin SVD + Closed-Form Dual Ridge
                            (0 backprop · ~145 ms · 3.54 MB)
                                        │
                                        ▼
                         repo.graft.safetensors (3.54 MB)
                                        │
         ┌──────────────────────────────┼──────────────────────────────┐
         ▼                              ▼                              ▼
   graft query                   graft serve                    Frontier Agent
   3.77 ms p50 (L4)       883 QPS · 0.30 ms hot-swap        -91% prompt tokens
   0 context tokens       1M models = 3.38 TB NVMe          4.7× lower API spend
```

1. **Physical Mid-Layer Chop (`graft.chop`):** Semantic representations saturate near the middle of modern causal decoders (`L14/28` on `Qwen3-0.6B`, `L18/36` on `Qwen3-4B`, `L20/32` on `Qwen3.5-9B`). Graft physically discards the upper layers and deletes `lm_head`, cutting trunk VRAM to **716.8 MB** (3.2% of a single 24 GB L4 GPU) and unlocking **3.77 ms** CUDA Graph inference.
2. **Zero-Backprop FlashLoRA-Ridge (`graft.compiler`):** Given a scanned codebase or labeled support set, Graft extracts the top-*r* task subspace via thin SVD to synthesize per-layer residual + MLP rank-*r* LoRA factors, re-encodes with those adapters active, and solves `(Z Zᵀ + λI) α = Y` in one closed-form linear solve. No optimizer, no epochs, no catastrophic forgetting.
3. **Multi-Adapter Hot-Swap Runtime (`graft.runtime`):** Every specialist is a standalone **~3.54 MB `.safetensors`** file. One GPU holds ~35,000 active specialists in VRAM, streams cold adapters from NVMe in **0.284 ms**, DMAs pinned host adapters in **295.6 µs**, and executes heterogeneous batches where every item runs a *different* specialist at **+0.3% overhead**.

---

## Benchmarks

### 10-System Live NVIDIA L4 GPU vs. Live Claude Opus 5.5 Study

Measured on an AWS `g6.2xlarge` (1× NVIDIA L4 24 GB, `$0.9776/hr` on-demand) across **10 distinct engineering & enterprise specialist systems** (PR Guardrail, API Auditor, Incident Router, Cloud IAM Guard, SQL Guard, CI Root-Cause, Support Policy, Contract Checker, UI Action Grounder, Hardware BOM) evaluated on **240 unseen held-out queries**, compared head-to-head against **80 live untruncated Claude Opus 5.5 API calls** (`$4/1M` input, `$20/1M` output):

| Metric | Graft 3.5 MB (`Qwen3-0.6B L14`) | Graft 3.8 MB (`Qwen3-4B L18`) | Live Claude Opus 5.5 (Full Prompt) | Advantage |
|---|---:|---:|---:|---|
| **Adapter Size on Disk** | **3.54 MB** (`.safetensors`) | **3.84 MB** (`.safetensors`) | N/A (962 tok re-sent every call) | **0 policy tokens at query** |
| **Compile Time (0 gradient steps)** | **145.3 ms** (p50) | **639.1 ms** | N/A | **Instant compilation** |
| **Held-Out Accuracy (240 unseen / 80 matched)** | **91.25%** / `92.50%` | **94.58%** / **`96.25%`** | **`98.75%`** (79/80) | **Within 2.5 pts at 104×–543× speed** |
| **Zero-Shot Chopped Base Floor** | `13.33%` | `19.17%` | — | **`+77.9` / `+75.4` pts from weights** |
| **Wrong-Adapter Causal Swap Control** | **`12.08%`** (**`-79.2 pt`**) | **`13.75%`** (**`-80.8 pt`**) | — | **Causal proof weights hold knowledge** |
| **Inference Latency (p50)** | **`3.77 ms`** (CUDA Graph) | **`19.76 ms`** (CUDA Graph) | **`2,046.1 ms`** | **`543×` faster (0.6B) · `104×` (4B)** |
| **Cost / 1,000 Queries (B=1 / B=16)** | **`$0.00102`** / **`$0.00031`** | **`$0.00537`** / — | **`$6.681`** | **`6,537×`–`21,761×` cheaper** |

**1,000-Adapter Live L4 Scaling Receipts:**
- **Shared Chopped Trunk VRAM:** `716.8 MB` (`Qwen3-0.6B L14`, 375.8M active params)
- **Per-Specialist Disk Footprint:** `3.539 MB` → **1,000,000 specialists = `3.375 TB`** (one 4 TB NVMe SSD)
- **NVMe → DDR Cold Read:** `0.284 ms` p50 · **Pinned DDR → HBM DMA:** `295.6 µs` p50 (active residual `57.1 µs`)
- **Heterogeneous Multi-Adapter Batching (B=16 distinct specialists in one pass):** **`883 QPS`** at `+0.06 ms` (`+0.3%`) overhead

---

## 4-Repo Real-Code Refactor Case Study

We ran an identical production cross-repo refactor (pure ASGI request tracing, `Server-Timing`, non-clobbering security headers, `RequestIdFilter`, and tests) across **4 real Python production services** (**24,271 total Python SLOC**, **691 existing passing pytest tests**) in isolated sandboxes — comparing **Arm A (Claude Opus 5.5 only)** vs. **Arm B (6 compiled 3.54 MB Graft specialists + surgical Opus 5.5)**:

| Metric | Arm A — Frontier Only (Opus 5.5) | Arm B — 6 Graft Specialists + Surgical Opus | Measured Delta |
|---|---:|---:|---:|
| **Codebase Scale** | 4 repos · 24,271 Python SLOC | 4 repos · 24,271 Python SLOC | Identical sandboxes |
| **Compile Time (All 6 Specialists)** | — | **1.24 s** (`51 ms / kSLOC`, 21.2 MB total) | 0 gradient steps |
| **Agent / AI Time (excl. pytest)** | 386.86 s (6m 27s) | **108.63 s** (1m 49s, incl. 1.24 s compile) | **`3.56×` faster** (-71.9%) |
| **End-to-End Wall Time (incl. pytest)** | 465.63 s (7m 46s) | **185.89 s** (3m 06s) | **`2.50×` faster** (-60.1%) |
| **Frontier Prompt (Input) Tokens** | 117,647 tok | **10,622 tok** | **`-91.0%` fewer tokens** |
| **Total Frontier Tokens (In + Out)** | 162,655 tok | **23,089 tok** | **`-85.8%` fewer tokens** |
| **Total Cost (Active L4 GPU + Opus)** | $1.3707 | **$0.2923** | **`4.69×` cheaper** (-78.7%) |
| **Existing Real Pytest Suite** | 691 / 691 (100%) | **691 / 691 (100%)** | Zero regressions |
| **Independent 40-Check Live ASGI Probe** | 40 / 40 (100%) | **40 / 40 (100%)** | Tie (100% pass) |
| **Blind Staff-Engineer Review** | 8.7 / 10 | **8.9 / 10** | **+0.2 overall** |

*Honest caveats:* Live runtime accuracy across the 29 specialist calls was 25/29 (86.2%) — 4 low-confidence (`0.27–0.58`) raw-code-snippet classifications missed and were safely absorbed by the surgical frontier step. Confidence-gated fallback (`conf < 0.65`) or upgrading noisy code-snippet specialists to `qwen3-4b` (`L18/36`) closes that gap.

---

## CLI Reference

| Command | Description |
|---|---|
| `graft scan [repo]` | Count files, exact SLOC, languages, prompt-token equivalent, and estimated adapter size. |
| `graft compile [repo] --out adapter.graft.safetensors` | Scan & compile a repository (or `--examples specialists.json` bundle) into 3.5 MB `.safetensors` specialist(s) + `.manifest.json` with exact `compile_ms` and `ms / kSLOC`. |
| `graft query <adapter.safetensors> "<question or diff>"` | Run instant structured inference against a compiled specialist (returns verdict, confidence, latency ms, and tokens saved). |
| `graft serve <adapters_dir> --port 8787` | Start the FastAPI multi-adapter hot-swap HTTP server (`/query`, `/query/batch`, `/swap`, `/adapters`, `/health`). |
| `graft bench` | Reproduce compile speed, warm query latency, hot-swap cache timing, and causal wrong-adapter accuracy collapse locally. |

All commands support `--json` for clean machine consumption and `--device {numpy,auto,cpu,cuda}` plus `--backbone {qwen3-0.6b,qwen3-4b,qwen3.5-9b}`.

---

## Python API

```python
from graft import AdapterRuntime, compile_repo

# Compile any local repository into a 3.5 MB .safetensors specialist
result = compile_repo(".", "./myrepo.graft.safetensors", backbone="qwen3-0.6b")
print(f"{result.total_sloc:,} SLOC -> {result.file_mb:.2f} MB in {result.compile_ms:.1f} ms")

# Load & query with sub-millisecond hot-swapping
rt = AdapterRuntime(backbone="qwen3-0.6b")
rt.load_adapter(result.adapter_path, adapter_id="myrepo")
ans = rt.query("Where is the closed-form Ridge solver implemented?", adapter_id="myrepo")
print(ans.verdict, ans.confidence, f"{ans.latency_ms:.2f} ms")
```

---

## Development

```bash
uv venv --python 3.12
uv pip install --python .venv/bin/python -e ".[dev]"
.venv/bin/pytest -q
```

---

## License

MIT © 2026 Exowatt AI Lab / Couplet Physical AI. See [LICENSE](LICENSE).
