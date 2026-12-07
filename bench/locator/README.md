# Graft Locator Benchmark (`bench/locator/`)

Reproducible zero-leakage code localization benchmarks on four held-out repos:

| Repo | Tag / commit | Language | Frozen test | Labels |
|---|---|---|---|---|
| PostgreSQL | `REL_18_6` | C | `pg_test29.json` (300) + `pg_dev.json` (600 DEV) | 29 subsystems |
| CPython | `v3.13.3` (`6280bb5`) | Python + C | `cpy_test.json` (300) | 45 subsystems |
| Prometheus | `v3.2.1` (`804c49d`) | Go | `prom_test.json` (300, sha256 `e6ff8cd5…`) | 30 subsystems |
| Tokio | `tokio-1.44.1` (`d413c9c`) | Rust | `tokio_test.json` (300, sha256 `2fa37609…`) | 38 subsystems |

Prometheus and Tokio were added in 0.1.2: built up front, before any tuning, and never used for a decision.
The general reranker was trained on 11 other repos (cargo, django, etcd, git, hugo, openssl, react, redis,
ruff, scikit-learn, vite).

## Integrity Guarantees

1. **Zero Leakage**: Every held-out DEV and TEST function name, error message string, and source comment is redacted from every source file before scanning, indexing, or compiling (`build_datasets.py` verifies `leaks == 0`).
2. **Frozen Splits**:
   - `data/pg_dev.json`: 600 PostgreSQL development queries (200 functions, 200 error messages, 200 comments) for tuning.
   - `data/pg_test29.json`: 300 frozen PostgreSQL 29-subsystem test queries (never tuned on).
   - `data/pg_test218.json`: 300 frozen PostgreSQL 218-directory test queries.
   - `data/pg_realistic_nl.json`: 300 natural-language localization queries over indexed code.
   - `data/cpy_test.json`: 300 untouched CPython v3.13.3 generalization test queries (45 coarse subsystems).
3. **CLI vs Research Labels**: `RESULTS.json` explicitly separates actual CLI subprocess measurements (`graft compile` / `graft query`) from multi-model research runs.

## Exact Reproduction Commands

### 1. Install Graft and shallow-clone the exact public tags

```bash
pip install -e ".[cuda,train]"

mkdir -p repos
git clone --depth 1 --branch REL_18_6 https://github.com/postgres/postgres.git repos/postgres
git clone --depth 1 --branch v3.13.3 https://github.com/python/cpython.git repos/cpython
```

### 2a. (0.1.2) Build the Prometheus / Tokio frozen sets and redacted copies of all four repos

```bash
git clone --depth 1 --branch v3.2.1 https://github.com/prometheus/prometheus.git repos/prometheus
git clone --depth 1 --branch tokio-1.44.1 https://github.com/tokio-rs/tokio.git repos/tokio
python bench/locator/scripts/build_multilang_eval.py --repos-dir repos \
  --data-dir bench/locator/data --work-dir bench/locator/work
# writes bench/locator/work/{postgres,cpython,prometheus,tokio}_redacted and redaction_audit.json (0 leaks)
```

### 2. Build zero-leakage redacted copies & training catalogs

```bash
python bench/locator/scripts/build_datasets.py \
  --postgres-repo ./repos/postgres \
  --cpython-repo ./repos/cpython \
  --data-dir bench/locator/data \
  --out-dir bench/locator/work
```

### 3. Run the end-to-end CLI benchmark

```bash
# Default zero-backprop Tier 1 on PostgreSQL DEV & TEST29 + untouched CPython
python bench/locator/scripts/eval_cli.py \
  --work-dir bench/locator/work \
  --data-dir bench/locator/data \
  --split all \
  --out bench/locator/work/cli_tier1.json

# Optional Tier-2 LoRA fine-tuning (`graft compile --train`)
python bench/locator/scripts/eval_cli.py \
  --work-dir bench/locator/work \
  --data-dir bench/locator/data \
  --split all --train \
  --out bench/locator/work/cli_tier2.json
```

### 3b. (0.1.2) All tiers on all four repos

```bash
C="--work-dir bench/locator/work --data-dir bench/locator/data --out-dir out --device cuda"
python bench/locator/scripts/eval_cli.py $C --repos pg_dev cpython prometheus tokio --out-json out/t1.json
python bench/locator/scripts/eval_cli.py $C --repos pg_dev cpython prometheus tokio --reuse-adapters --rerank --out-json out/rr3b.json
python bench/locator/scripts/eval_cli.py $C --repos pg_dev cpython prometheus tokio --reuse-adapters --rerank --reranker-model 7b --out-json out/rr7b.json
python bench/locator/scripts/eval_cli.py $C --repos pg_dev cpython prometheus tokio --train --out-json out/t2.json
# latency / VRAM per tier, escalation threshold (DEV only):
python bench/locator/scripts/latency.py --adapter out/postgres_t1.graft.safetensors --queries bench/locator/data/pg_dev.json --device cuda --rerank
python bench/locator/scripts/calibrate_escalate.py --preds out/postgres_t1_pg_dev_preds.json --items bench/locator/data/pg_dev.json
```

`eval_cli.py` reports two scores. *Frozen labels*: CLI modules are mapped to the benchmark labels (PostgreSQL and
CPython by path prefix, as in earlier rounds; Prometheus and Tokio by the majority label of each module's
files). *Native*: the gold answer is the CLI module that contains the query's source file. Because the CLI's
automatic grouping can be coarser than a label set, the frozen-label score has a ceiling. With the shipped
directory-tree grouping (`--max-classes 96`): PostgreSQL 100%, CPython 100%, Prometheus 100%, Tokio 98.67% (the first
0.1.2 cut, adaptive <= 64 modules: 100 / 66.00 / 79.33 / 75.33; 0.1.1: 100 / 87.00 / 99.67 / 75.33, with 39 CPython
queries in groups 0.1.1 drops).

0.1.1 CPython raw-repo default: an earlier round measured 46.67 / 67.67; re-run on this harness it is 50.67 / 73.33.
The gap was not chased (different run environment); both are reported.

### 3b. (0.1.2) DEV splits for CPython / Prometheus / Tokio (granularity selection)

```bash
python bench/locator/scripts/build_dev_sets.py --repos-dir repos --data-dir bench/locator/data \
  --work-dev-dir bench/locator/work_dev --cpy-train-items <cpy_train_items.json from the CPython catalog>
# cpy_dev.json / prom_dev.json / tokio_dev.json (300 each, 0 raw overlap with TEST), dev_audit.json (0 leaks)
python bench/locator/scripts/eval_cli.py --work-dir bench/locator/work --work-dev-dir bench/locator/work_dev \
  --data-dir bench/locator/data --out-dir out_dev --repos pg_dev cpy_dev prom_dev tokio_dev --out-json out_dev/t1.json
```

### 4. Direct CLI invocations (manual inspection)

```bash
graft compile bench/locator/work/postgres_redacted -o bench/locator/work/pg.graft.safetensors --json
graft query bench/locator/work/pg.graft.safetensors "invalid large object seek target:" --top-k 5 --json
```

## Reference Results (`RESULTS.json`)

| System | Tag | Dataset | Top-1 | Top-5 | MRR | Compile (L40S) | Size |
|---|---|---|---:|---:|---:|---:|---:|
| Stock `graft 0.1.0` | CLI | PG TEST29 | 4.6% | 21.0% | — | ~2 s | 3.5 MB |
| `Qwen3-0.6B` L14 Ridge baseline | Research | PG TEST29 | 27.33% | 55.67% | 0.402 | ~15 s | 3.5 MB |
| `graft compile <repo>` (v0.1.1 default) | CLI | PG TEST29 | **66.33%** | **88.00%** | **0.7581** | 93.5 s | 82.7 MB |
| `graft compile --examples` (v0.1.1 default, 29-class) | CLI | PG TEST29 | **70.67%** | **87.67%** | **0.7816** | 97.0 s | 86.5 MB |
| `graft compile <repo> --train` (v0.1.1 LoRA r32) | CLI | PG TEST29 | **68.00%** | **89.33%** | **0.7709** | 438.7 s | 88.3 MB |
| `graft compile --examples --train` (29-class) | CLI | PG TEST29 | **67.33%** | **91.67%** | **0.7717** | 482.3 s | 87.9 MB |
| `graft compile --examples` (v0.1.1 default) | CLI | CPython TEST45 | **66.00%** | **83.67%** | **0.7349** | 95.9 s | 59.6 MB |
| Tier 2A: 0.6B LoRA ensemble | Research | PG TEST29 | 76.00% | 89.67% | 0.8229 | ~12 min | ~48 MB |
| Tier 2B: Tier 2A + 0.6B cross-encoder | Research | PG TEST29 | 77.67% | 92.00% | 0.8407 | ~22 min | ~92 MB |
| Tier 3: 7-LoRA bi-encoder ensemble | Research | PG TEST29 | 78.33% | 91.33% | 0.8466 | ~2.5 h | ~620 MB |
| Tier 4: Tier 3 + 0.6B/4B cross-encoder | Research | PG TEST29 | **78.00%** | **95.00%** | **0.8513** | ~3.5 h | ~740 MB |
| Tier 4 on Realistic NL Queries | Research | PG NL (300 q) | **80.33%** | **96.67%** | **0.8732** | — | — |
