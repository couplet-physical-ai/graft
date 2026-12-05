<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/couplet-physical-ai/graft/main/assets/graft-lockup-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/couplet-physical-ai/graft/main/assets/graft-lockup-light.svg" />
    <img alt="graft" src="https://raw.githubusercontent.com/couplet-physical-ai/graft/main/assets/graft-lockup-dark.svg" width="280" />
  </picture>
</p>

<h3 align="center">Compile any codebase into a compact neural specialist in seconds.</h3>

<p align="center">
  Zero-backprop hybrid default · Shared frozen backbone · CUDA Graph inference · Optional `--train` LoRA & `--rerank` · 91% fewer frontier prompt tokens
</p>

<p align="center">
  <a href="#quickstart">Quickstart</a> ·
  <a href="#how-it-works">How It Works</a> ·
  <a href="#results">Results</a> ·
  <a href="#4-repo-real-code-refactor-case-study">4-Repo Case Study</a> ·
  <a href="#cli-reference">CLI Reference</a> ·
  <a href="docs/ARCHITECTURE.md">Architecture</a> ·
  <a href="LICENSE">MIT License</a>
</p>

---

Every AI coding agent wakes up with amnesia — re-reading the same codebases, schemas, and guardrails over and over through massive frontier prompts.

**Graft** compiles a repository, API contract, or policy corpus directly into a self-contained **`.safetensors` specialist adapter** — with **zero gradient descent** by default — using a shared frozen `Qwen3-Embedding-0.6B` trunk, ZCA whitening, quantized dense kNN, an embedded code-aware BM25 lexical index, closed-form Ridge regression, and Menon prior debiasing. Small repos compile to **~3.6 MB** in milliseconds-to-seconds; a 1.1M-SLOC monorepo like PostgreSQL compiles to **~83 MB** in **93 s** on a single GPU and answers queries in **13.3 ms p50** (CUDA Graph). For higher recall on massive repos, optional `--train` (dual-pool LoRA fine-tuning) and `--rerank` (cross-encoder reranker) tiers are built right into the CLI.

All specialists share one resident trunk and hot-swap in sub-millisecond time. Keep frontier models for the hard 20%; let local compiled repo specialists handle the rest.

---

## Quickstart

Install locally (pure-NumPy core runs on any CPU; add `[cuda]` for PyTorch + Transformers + CUDA Graph acceleration, or `[train]` for optional `--train` / `--rerank` LoRA tiers):

```bash
pip install graft-ml               # CPU + CLI (lightweight core: numpy + safetensors)
pip install "graft-ml[server]"     # + FastAPI multi-adapter hot-swap server
pip install "graft-ml[cuda]"       # + PyTorch / Transformers / CUDA Graph + MPS support
pip install "graft-ml[train]"      # + PEFT for optional `--train` LoRA & `--rerank` tiers
```

Compile any repository into a self-contained `.safetensors` specialist and query it in 3 commands:

```bash
# 1. Inspect files, SLOC, and estimated prompt tokens
graft scan .

# 2. Compile your codebase into a .safetensors specialist (default: zero-backprop hybrid)
graft compile . --out ./repo.graft.safetensors

#    Optional: compile a labeled specialist bundle or run Tier-2 LoRA fine-tuning
graft compile ./repo --train --out ./repo_lora.graft.safetensors
graft compile ./services --examples ./specialists.json --out ./adapters/ --device cuda

# 3. Query a single prompt or a JSON batch with zero codebase context in the prompt
graft query ./repo.graft.safetensors "Where is the FlashLoRA-Ridge compiler implemented?"
graft query ./repo.graft.safetensors --batch ./queries.json --top-k 5 --json
```

Serve a whole directory of specialists on one shared trunk with sub-millisecond hot-swapping:

```bash
graft serve ./adapters/ --port 8787
```

Reproduce compile speed, latency, memory footprint, and the wrong-adapter causal-swap proof locally:

```bash
graft bench
```

---

## How It Works

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the full design and component breakdown.

```text
  Codebase / Policy Corpus  ──▶  Shared Frozen Trunk (default: Qwen3-Embedding-0.6B)
  (auto-grouped subsystems       Hardware: CUDA Graph (CUDA) | MPS (Apple) | CPU
   on large monorepos)                            │
                   ┌──────────────────────────────┼──────────────────────────────┐
                   ▼                              ▼                              ▼
         ZCA-Whitened kNN               Code-Aware BM25               Primal / Dual Ridge
         (int8 quantized,               (ident split, prefixes,       (closed-form solve,
          top-50 cosine)                 char 3-5g, sqrt-TF)           zero epochs)
                   └──────────────────────────────┼──────────────────────────────┘
                                                  ▼
                             Hybrid Fusion (0.65 kNN + 0.30 BM25 + 0.05 Ridge)
                                     + Menon Prior Debiasing (tau=0.50)
                                                  │
                              repo.graft.safetensors (single file)
                                                  │
                    ┌─────────────────────────────┼─────────────────────────────┐
                    ▼                             ▼                             ▼
              graft query                    graft serve               Optional Tier 2
        13.3 ms p50 (L40S CG)          Multi-adapter hot-swap        `--train` (LoRA r32)
        3.77 ms p50 (L14 chop)         0.30 ms swap · 883 QPS        `--rerank` (CE 0.6B)
```

1. **Automatic Subsystem Scanning (`graft.scanner`):** Walks the repository, extracts functions (including multiline C definitions), classes, structs, routes, error messages, and docstrings/block comments. Repos up to 64 files classify per file; larger monorepos (PostgreSQL, CPython) automatically group into balanced directory subsystems so 100% of the repo is covered without truncating to 32 files.
2. **Zero-Backprop Hybrid Compilation (`graft.compiler`, `graft.lexical`):** Encodes all extracted views once through `Qwen3-Embedding-0.6B` (no gradient steps), fits regularized ZCA whitening, solves closed-form Ridge regression, quantizes the whitened support vectors to `int8` (`knn.embeddings_i8` + `knn.scales`), and embeds a pure-NumPy CSR code-aware BM25 index inside the same `.safetensors` file. Legacy `0.1.0` adapters (`qwen3-0.6b` L14/28 chopped trunk, 3.5 MB) remain 100% loadable.
3. **Optional LoRA & Reranker Tiers (`graft.trainer`):** Passing `--train` runs dual-pool LoRA-r32 contrastive fine-tuning with Menon logit adjustment and hierarchical file + subsystem supervision; adding `--rerank` trains a `Qwen3-Reranker-0.6B` LoRA cross-encoder over hard negatives.
4. **Hardware Acceleration (`graft.chop`, `graft.runtime`):** Auto-selects CUDA (with CUDA Graph capture enabled by default for batch=1 queries; `--no-cuda-graph` to disable), MPS on Apple Silicon, or CPU otherwise.

---

## Results

Every number below is explicitly labelled **[CLI]** (measured by invoking the actual `graft compile` and `graft query` subprocesses in `v0.1.1`) or **[Research]** (multi-model / ensemble research pipeline on the same frozen zero-leakage splits; see [`bench/locator/README.md`](bench/locator/README.md) to reproduce).

### Large-Monorepo Code Localization (Zero-Leakage PostgreSQL REL_18_6 & CPython v3.13.3)

All held-out DEV and TEST function names, error messages, and comments are redacted from every source file and training item prior to compilation (verified 0 leaks). TEST splits (`pg_test29.json`, 300 queries across 29 PostgreSQL subsystems; `cpy_test.json`, 300 queries across 45 CPython subsystems) are strictly frozen and never tuned on.

| System | Tag | Dataset | Top-1 | Top-5 | MRR | Compile (L40S) | Artifact Size |
|---|---|---|---:|---:|---:|---:|---:|
| Stock `graft 0.1.0` (`qwen3-0.6b` L14, 32-file cap) | **[CLI]** | PostgreSQL TEST29 | 4.6% | 21.0% | — | ~2 s | 3.5 MB |
| `Qwen3-0.6B` L14 Ridge baseline (29-class) | **[Research]** | PostgreSQL TEST29 | 27.33% | 55.67% | 0.402 | ~15 s | 3.5 MB |
| **`graft compile <repo>` (v0.1.1 default, 0 backprop)** | **[CLI]** | PostgreSQL TEST29 | **66.33%** | **88.00%** | **0.7581** | **93.5 s** | 82.7 MB |
| **`graft compile --examples` (v0.1.1 default, 29-class)** | **[CLI]** | PostgreSQL TEST29 | **70.67%** | **87.67%** | **0.7816** | **97.0 s** | 86.5 MB |
| **`graft compile <repo> --train` (v0.1.1 LoRA r32)** | **[CLI]** | PostgreSQL TEST29 | **68.00%** | **89.33%** | **0.7709** | **438.7 s** | 88.3 MB |
| **`graft compile --examples --train` (v0.1.1 LoRA r32)** | **[CLI]** | PostgreSQL TEST29 | **67.33%** | **91.67%** | **0.7717** | **482.3 s** | 87.9 MB |
| **`graft compile --examples` (v0.1.1 default, 0 backprop)** | **[CLI]** | CPython TEST45 (untouched) | **66.00%** | **83.67%** | **0.7349** | **95.9 s** | 59.6 MB |
| `graft compile <repo>` (v0.1.1 default, auto subsystems mapped to 45 classes) | **[CLI]** | CPython TEST45 (untouched) | 46.67% | 67.67% | — | — | — |
| Tier 2A: 0.6B LoRA ensemble (dual-pool + Menon LA) | **[Research]** | PostgreSQL TEST29 | 76.00% | 89.67% | 0.8229 | ~12 min | ~48 MB |
| Tier 2B: Tier 2A + 0.6B cross-encoder reranker | **[Research]** | PostgreSQL TEST29 | 77.67% | 92.00% | 0.8407 | ~22 min | ~92 MB |
| Tier 3: 7-LoRA bi-encoder ensemble (0.6B/4B/8B) | **[Research]** | PostgreSQL TEST29 | 78.33% | 91.33% | 0.8466 | ~2.5 h | ~620 MB |
| Tier 4: Tier 3 + 0.6B/4B listwise cross-encoder reranker | **[Research]** | PostgreSQL TEST29 | **78.00%** | **95.00%** | **0.8513** | ~3.5 h | ~740 MB |
| Tier 4 on Realistic Natural-Language Queries (indexed code) | **[Research]** | PostgreSQL NL (300 q) | **80.33%** | **96.67%** | **0.8732** | — | — |

*Notes:*
- **Why `--examples` scores +4.3 pp higher than raw `<repo>` on PostgreSQL TEST29 (70.67% vs 66.33%)**: raw `graft compile <repo>` automatically discovers 39 balanced directory subsystems (e.g. splitting `src/backend/access` or grouping small dirs differently) and maps back to the benchmark's 29-class schema at eval time, whereas `--examples` compiles directly onto the exact 29-class benchmark taxonomy. On untouched CPython v3.13.3, the exact same `v0.1.1` default `--examples` CLI reaches **66.00% top-1 / 83.67% top-5** with zero task-specific tuning (+5.0 pp over Round 1's 61.0% research hybrid!).
- **Honest `--rerank` CLI note**: the lightweight 1-epoch CLI `--rerank` flag (4k sampled pairs, 13 min wall, 126.9 MB total) currently scores 65.67% top-1 / 89.00% top-5 on TEST29 — underperforming standalone `--train` (68.00% / 89.33%) because generic 4-snippet evidence is noisy compared to the full multi-snippet research cross-encoder (Tier 2B/Tier 4). Use default Tier 1 for fast zero-training compilation, or `--train` when you want higher top-5 recall (+1.3–4.0 pp).
- **Confidence escalation**: On PostgreSQL TEST29, escalating the least-confident 22% of queries to a frontier model yields **90% accuracy at 78% local coverage**.

### Hardware Latency & CPU Compile Receipts **[CLI]**

| Workload | Hardware | Compile Wall | Query b=1 p50 | Query b=1 p95 | Artifact Size |
|---|---|---:|---:|---:|---:|
| Small repo (8 files, 80 views) | 16-core ARM64 CPU | 36.6 s (`17.0 s` compile) | 498.1 ms | 592.2 ms | 3.66 MB |
| Medium C subsystem (65 files, 41.5k SLOC, 1,849 views) | 16-core ARM64 CPU | 226.1 s (`216.4 s` compile) | 498.1 ms | 592.2 ms | 8.43 MB |
| Full PostgreSQL (3,284 files, 1.1M SLOC, 71.6k views) | 1× NVIDIA L40S 48 GB | 93.5 s | **13.35 ms** (CUDA Graph) | **13.58 ms** | 82.72 MB |
| Full PostgreSQL (`--no-cuda-graph` eager baseline) | 1× NVIDIA L40S 48 GB | 93.5 s | 40.58 ms (eager) | 45.79 ms | 82.72 MB |
| Legacy `0.1.0` `qwen3-0.6b` L14/28 chopped trunk | 1× NVIDIA L4 24 GB | 0.145 s | **3.77 ms** (CUDA Graph) | — | 3.54 MB |

CUDA Graph capture gives a **3.04×** latency speedup on `Qwen3-Embedding-0.6B` (`40.58 ms → 13.35 ms` p50 on L40S) and **4.21×** on chopped `Qwen3-0.6B L14` (`13.70 ms → 3.25 ms` on L4).

### 10-System Live NVIDIA L4 GPU vs. Live Claude Opus 5.5 Study **[Research]**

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
| `graft compile [repo] -o adapter.graft.safetensors` | Compile a repository (or `--examples specialists.json`) into a self-contained `.safetensors` specialist + `.manifest.json` using the default zero-backprop hybrid recipe (whitened int8 kNN + code-aware BM25 + Ridge + Menon prior debiasing). |
| `graft compile [repo] --train [--rerank]` | Optional Tier-2 LoRA contrastive fine-tuning (`--epochs 3` default) and optional cross-encoder reranker (`--rerank`). Requires `graft-ml[train]`. |
| `graft query <adapter.safetensors> "<query>"` | Run single-query or `--batch queries.json` inference against a compiled specialist (CUDA Graph on by default on CUDA; `--no-cuda-graph` to disable). |
| `graft serve <adapters_dir> --port 8787` | Start the FastAPI multi-adapter hot-swap HTTP server (`/query`, `/query/batch`, `/swap`, `/adapters`, `/health`). |
| `graft bench` | Reproduce compile speed, warm query latency, hot-swap cache timing, and causal wrong-adapter accuracy collapse locally. |

Key `graft compile` flags: `--backbone {qwen3-embedding-0.6b,qwen3-embedding-4b,qwen3-embedding-8b,qwen3-0.6b,qwen3-4b,qwen3.5-9b}`, `--device {auto,cuda,mps,cpu,numpy}`, `--group-by {auto,file,subsystem}`, `--max-classes 64`, `--max-views-per-class 8192`, `--prior-tau 0.50`, `--knn-max-items 80000`, `--no-whitening`, `--no-knn`, `--no-lexical`, `--train`, `--epochs`, `--rerank`, `--json`.

---

## Python API

```python
from graft import AdapterRuntime, compile_repo

# Compile a repository into a self-contained .safetensors specialist (zero backprop)
manifest = compile_repo(".", out_path="./repo.graft.safetensors", device="auto")
print(f"Compiled {manifest['files_scanned']} files in {manifest['compile_ms']:.1f} ms ({manifest['file_mb']:.2f} MB)")

# Load and query with CUDA Graph acceleration (or MPS / CPU)
rt = AdapterRuntime(device="auto")
rt.load_adapter("./repo.graft.safetensors", adapter_id="repo")
result = rt.query("Where is authentication middleware implemented?", top_k=5)
print(result.predicted_label, f"conf={result.confidence:.3f}", f"latency={result.latency_ms:.2f}ms")
```

## License

MIT © 2026 Exowatt AI Lab / Couplet Physical AI. See [LICENSE](LICENSE).
