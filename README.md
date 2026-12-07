<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/couplet-physical-ai/graft/main/assets/graft-lockup-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/couplet-physical-ai/graft/main/assets/graft-lockup-light.svg" />
    <img alt="graft" src="https://raw.githubusercontent.com/couplet-physical-ai/graft/main/assets/graft-lockup-dark.svg" width="280" />
  </picture>
</p>

<h3 align="center">Compile a codebase into a small local model that tells your agent where things are.</h3>

<p align="center">
  <a href="#quickstart">Quickstart</a> ·
  <a href="#what-it-is">What it is</a> ·
  <a href="#results">Results</a> ·
  <a href="#how-it-works">How it works</a> ·
  <a href="#limits">Limits</a> ·
  <a href="#reproduce">Reproduce</a> ·
  <a href="docs/ARCHITECTURE.md">Architecture</a>
</p>

---

## Quickstart

```bash
pip install "graft-ml[cuda]"          # or plain `pip install graft-ml` for the CPU / numpy tier
graft compile .                       # -> ./<repo>.graft.safetensors, one line: tier, size, time
graft query <repo>.graft.safetensors "Where is the write-ahead log flushed to disk?"
```

Real output on PostgreSQL (one-shot CLI call, so the time includes warm-up; warm queries take ~15 ms on a GPU):

```text
graft query postgres_t1 · 602.1 ms  ESCALATE (conf 0.32 < 0.50)
  1. src/backend/postmaster                    0.319
  2. src/backend/access                        0.289
  3. src/backend/other                         0.114
```

The answer (`src/backend/access/transam/xlog.c`) is second, and Graft says it is not sure, so an agent would
escalate this one.

Add `--rerank` to rerank the top 10 with the general code-locator reranker (downloaded once, SHA-256
checked), or build a repo-specific reranker with `graft compile . --train` (one GPU, about 20 minutes on a
1M-line repo). `graft doctor` tells you which of these your machine can run.

## What it is

Coding agents spend a lot of their context window finding where things live. Graft compiles a repository
into one `.safetensors` file that answers "which module is this function / error message / comment / question
about?" locally, in milliseconds, with a calibrated confidence and an `ESCALATE` flag for the cases it is unsure
about. Your agent asks Graft first and only spends frontier tokens on what Graft escalates.

- **Tier 1, `graft compile <repo>`**: no training. A frozen `Qwen3-Embedding-0.6B` encoder plus three lexical
  indexes, fused and debiased. Runs on CUDA, Apple MPS, or CPU (a pure-numpy mode needs no torch at all).
- **Tier 2, `graft query --rerank`**: a general listwise reranker (Qwen2.5-Coder 3B LoRA, 7B optional) reads
  the top-10 candidate modules with retrieved code and picks one. Trained on 11 open-source repos, none of
  them used in any evaluation below.
- **Tier 3, `graft compile --train`**: fine-tunes that reranker on self-supervised queries mined from your own
  repo, with every mined string removed from the index it trains against.

Adapters are self-contained: the index, the evidence snippets and the manifest travel in one file (plus a
`.reranker/` LoRA directory for `--train`). Many adapters can share one resident encoder (`graft serve`).

## Results

All numbers are **[CLI]**: produced by running `graft compile` and `graft query` as subprocesses, exactly as a
user would, on **frozen test sets** that were built before any tuning and never used for a choice. Every query
string (function name, error message or comment) is deleted from the repository before compiling, so Graft
never sees the answer (0 leaks, audited). DEV decisions used only DEV splits (PostgreSQL 600 queries; CPython,
Prometheus and Tokio 300 each, disjoint from their test sets) and held-out splits of the training repos. Full log: [`bench/locator/RESULTS.md`](bench/locator/RESULTS.md).

Two scores are reported for raw-repo compiles:

- **frozen labels** (the like-for-like number): Graft's modules are mapped onto the benchmark's fixed label set
  (PostgreSQL's 29 subsystems, CPython's 45, Prometheus's 30, Tokio's 38). If Graft groups more coarsely than
  the label set, some labels cannot be hit; the best possible score is given as the *ceiling*.
- **native**: the right answer is the Graft module (auto-discovered directory group) containing the query's
  source file. Finer modules make this a harder task, so native scores are not comparable across groupings.

### Top-1 / Top-5 per repo and tier (300 frozen test queries each; 100 function, 100 error, 100 comment)

| Repo (language, size), frozen labels | 0.1.1 CLI default | **Tier 1** `compile` | **Tier 2** `--rerank` 3B | **Tier 3** `compile --train` |
|---|---:|---:|---:|---:|
| PostgreSQL REL_18_6 (C, 1.1M SLOC), 29 labels | 66.33 / 88.00 | 71.00 / 89.67 ¹ | not run on TEST ¹ | 75.67 / 92.33 ¹ |
| CPython v3.13.3 (Python + C, 1.4M SLOC), 45 labels | 50.67 / 73.33 † | **63.67 / 89.00** | 68.00 / 91.00 | **70.33 / 91.33** |
| Prometheus v3.2.1 (Go, 805 files), 30 labels | 50.00 / 81.00 | **71.00 / 90.67** | 71.33 / 91.33 | **73.00 / 92.00** |
| Tokio 1.44.1 (Rust, 728 files), 38 labels | 35.33 / 54.33 | **65.33 / 83.33** | 63.00 / 84.67 ↓ | 64.00 / 84.00 ↓ |

Native Top-1 (Tier 1 / `--rerank` / `--train`): CPython 62.00 / 66.67 / 68.33 (96 modules), Prometheus
69.67 / 69.67 / 71.33 (71), Tokio 64.67 / 62.33 / 63.00 (58). Ceilings are 100, 100 and 98.67%.
↓ marks a loss against Tier 1.

¹ PostgreSQL TEST29 had been evaluated 8 times and is closed. Those three numbers were measured with the first
0.1.2 cut, which grouped PostgreSQL into 35 modules; the shipped default groups it into 78 and was **not**
re-run on TEST29. On PostgreSQL **DEV** (600 queries) the shipped default scores Tier 1 69.00, `--rerank` 69.00,
`--train` 70.67 (0.1.1: 66.83; first 0.1.2 cut: 70.17 / 70.83 / 73.33).
† 0.1.1 re-run on this harness. An earlier round measured 46.67 / 67.67 for the same configuration; the gap was
not chased (different run environment).

How the grouping was chosen: a first 0.1.2 cut used a coarser adaptive partition (<= 64, e.g. 46 modules on
CPython). It covered every file but capped CPython's frozen-label score at 66% and scored 44.00 there, below 0.1.1.
The shipped partition (natural depth-2 directories, refined top-down, up to 96 modules, every file covered) was
picked on separate DEV splits of all four repos by frozen-label Top-1; then each configuration ran once on TEST.

Where 0.1.2 loses or does not help:

- **Tokio: `--rerank` (-2.33) and `--train` (-1.33) are below Tier 1 on TEST**, although both helped on Tokio DEV
  (+9.00 / +7.33). Reranker gains on 300-query sets transfer noisily; on CPython and Prometheus both helped.
- **PostgreSQL prefers coarser modules.** On PG DEV the shipped grouping is 1.17 points below the first 0.1.2 cut
  at Tier 1 and 2.66 below with `--train`, because its 29 labels are coarse. It is still 2.17 above 0.1.1.
- The per-repo fine-tune is kept only if it beats the general reranker on held-out self-supervised queries; that
  check passed everywhere, including Tokio where the test set disagreed. Self-supervised queries are an imperfect
  stand-in for real ones.
- The 7B reranker (`--reranker-model 7b`) was not better than 3B on the first-cut runs (better on Tokio, worse on
  CPython and Prometheus) at twice the memory; it was not re-run with the new grouping. 3B is the default.
- Round 2's research stack reached 82.67% on PostgreSQL TEST29 with a reranker trained on PostgreSQL items and a
  29-class `--examples` taxonomy. The 90% Top-1 target is **not met**.

### Escalation

The `ESCALATE` flag fires below a confidence threshold calibrated on DEV (0.50: about 90% accepted Top-1 on
PostgreSQL DEV) or, for `--train` adapters, on held-out self-supervised queries. On PostgreSQL TEST29 the
accepted queries were 91.5% correct at 54.7% coverage (Tier 1) and 92.1% at 59.3% (Tier 3) (first-cut grouping). On the new repos
accepted queries were 89-94% correct at 41-64% coverage against frozen labels (Tier 1 CPython 89.4% at 41.0%,
Prometheus 93.6% at 51.7%, Tokio 91.8% at 40.7%).

### Speed and footprint (PostgreSQL adapter, 1.1M SLOC)

Measured on the first 0.1.2 cut (35 modules, 101 MB). With the shipped grouping (78 modules) the Tier-1 adapter
is 110 MB; latency was not re-measured.

| Tier | Hardware | p50 / p95 per query | Peak memory | Artifact |
|---|---|---:|---:|---:|
| Tier 1 (CUDA Graph) | 1× L40S | 14.9 / 15.2 ms | 1.1 GB VRAM | 101 MB |
| Tier 1, torch CPU fp32 | 16-core ARM (Neoverse-V2) | 445 ms | — | 101 MB |
| Tier 1, `--device numpy` (no torch, lower accuracy²) | 16-core ARM | 6.4 / 64 ms | — | 101 MB |
| `--rerank` 3B bf16 (default) | 1× L40S | 53.5 / 54.8 ms | 7.1 GB VRAM | +222 MB download |
| `--rerank` 3B `--quant 4bit` | 1× L40S | 134 ms | 3.4 GB VRAM | |
| `--rerank` 7B bf16 | 1× L40S | 86.1 / 87.3 ms | 15.5 GB VRAM | +299 MB download |
| `--rerank` 7B `--quant 4bit` | 1× L40S | 117 ms | 6.8 GB VRAM | |
| `--rerank` 7B `--tta-perms 3` | 1× L40S | 173 ms | 15.7 GB VRAM | |
| `--rerank` 3B fp32 | 16-core ARM CPU | 13.0 s | — | — |

² `--device numpy` replaces the neural encoder with a hashed projection: PostgreSQL DEV 65.83% vs 70.17% Top-1.

`graft compile` wall time on one L40S: PostgreSQL 120 s (101 MB), CPython 100 s (80 MB), Prometheus 29 s
(26 MB), Tokio 22 s (21 MB). `graft compile --train` wall time: 19.1 / 17.2 / 13.4 / 10.8 min with 8.1 GB peak
VRAM (3B base), plus a 229 MB `.reranker/` directory next to the adapter. On CPU, `--device numpy` compiles
PostgreSQL in 73 s.

**Mac (estimate, not measured):** Tier 1 on MPS should be in the tens of milliseconds per query. The 3B reranker
needs about 7 GB of unified memory in bf16; from prefill FLOPs we expect roughly 0.5-2 s per reranked query
depending on the chip. MPS support exists in the code but has not been run on Apple hardware for this release.

## How it works

```text
repo ──scan──▶ files, symbols, error strings, comments, imports, 14-line windows
      ──group─▶ directory-tree partition (≤96 modules, every file covered)
      ──index─▶ ┌ full-source window BM25 + identifier prefix siblings   (.52)
                ├ whitened int8 kNN over Qwen3-Embedding-0.6B views       (.45)
                ├ metadata BM25 (identifier-aware)                        (.18)
                └ closed-form ridge + prototypes                          (.04)
      ──fuse──▶ weighted sum, class-prior debias (tau 0.40) ─▶ top-3 + confidence + ESCALATE
--rerank ─────▶ top-10 candidates + evidence ─▶ Qwen2.5-Coder LoRA picks A-J ─▶ 0.5/0.5 blend
--train  ─────▶ mine your repo's own strings, delete them from a mirror, fine-tune the reranker,
                keep it only if it wins on held-out self-supervised queries
```

Details, tensor names and file format: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Limits

- Graft localizes to modules (directory groups, or files for repos up to 64 files). It does not return line
  numbers or write code.
- Benchmark queries are verbatim function names, error strings and comments. Paraphrased natural-language
  questions were only measured in earlier research rounds.
- Auto-discovered modules may not match how your team names subsystems. Use `--examples` with your own labels.
- `--rerank` wants a GPU (or a recent Mac); on CPU it takes seconds per query. `--train` needs CUDA.
- The general reranker saw 11 repos in 5 languages. Expect less on languages it never saw.

## Reproduce

```bash
pip install -e ".[cuda,train]"
# clone the four eval repos at the pinned tags, then build frozen sets + redacted copies (0-leak audit):
python bench/locator/scripts/build_multilang_eval.py --repos-dir repos
# run any tier through the CLI:
python bench/locator/scripts/eval_cli.py --work-dir bench/locator/work --data-dir bench/locator/data \
  --out-dir out --repos pg_dev cpython prometheus tokio --rerank --out-json out/rerank.json
```

See [`bench/locator/README.md`](bench/locator/README.md) for every command, the label-map ceilings, the latency
script and the escalation calibration.

## CLI reference

| Command | What it does |
|---|---|
| `graft compile [repo]` | Tier 1 adapter. `--device {auto,cuda,mps,cpu,numpy}`, `--max-classes 96`, `--no-fullsource`, `--examples spec.json` |
| `graft compile [repo] --train` | Tier 1 + per-repo reranker (`--reranker-model 3b/7b`, `--train-queries 4500`). Legacy encoder fine-tune: `--train-encoder` |
| `graft query <adapter> "<q>"` | Top-3 + confidence + ESCALATE. `--rerank`, `--reranker-model`, `--quant 4bit`, `--tta-perms 3`, `--batch file`, `--json` |
| `graft doctor` | Environment, GPU / MPS, cache, recommended tier |
| `graft serve <dir>` | HTTP server, many adapters on one encoder |
| `graft scan [repo]` / `graft bench` | Repo stats / local speed and swap benchmark |

Environment: `GRAFT_CACHE_DIR` (default `~/.cache/graft`), `GRAFT_RERANKER_MODEL`, `GRAFT_RERANKER_PATH` (local
adapter dir or `.tar.gz`), `GRAFT_RERANKER_URL`.

## Python API

```python
from graft import AdapterRuntime, compile_repo

res = compile_repo(".", "repo.graft.safetensors", device="auto")
print(res.num_classes, f"{res.file_mb:.1f} MB", f"{res.total_ms / 1000:.1f} s")

rt = AdapterRuntime(device="auto")
rt.load_adapter(res.adapter_path, adapter_id="repo")
r = rt.query("Where is the request timeout configured?", adapter_id="repo", rerank=False)
print(r.verdict, round(r.confidence, 3), "escalate" if r.escalate else "")
```

## License

MIT © 2026 Exowatt AI Lab / Couplet Physical AI. The reranker LoRA weights are MIT; the Qwen base models keep
their own licenses. See [LICENSE](LICENSE).
