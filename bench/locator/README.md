# Graft Locator Benchmark (`bench/locator/`)

Reproducible zero-leakage large-monorepo code localization benchmarks on **PostgreSQL `REL_18_6`** (~1.1M SLOC, 3,284 C/H files, 29 major subsystems / 218 fine directories) and **CPython `v3.13.3`** (~1.4M SLOC, 3,029 files, 45 subsystems).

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
