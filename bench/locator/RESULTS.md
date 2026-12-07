# Graft 0.1.2 locator results (CLI)

Every row: `graft compile` + `graft query --batch` run as subprocesses by `scripts/eval_cli.py` on one NVIDIA L40S.
Test sets are frozen and were never used for a decision. DEV rows: PostgreSQL `pg_dev.json` (600) and the DEV splits
`cpy_dev.json`, `prom_dev.json`, `tokio_dev.json` (300 each, disjoint from TEST, built by `scripts/build_dev_sets.py`;
DEV repo copies have TEST and DEV strings redacted).
*Frozen* = CLI modules mapped to the benchmark labels; *native* = gold is the CLI module containing the query's source file.
*Ceiling* = best possible frozen-label Top-1 given the CLI's module grouping.

## Shipped 0.1.2 default: directory-tree partition, `--max-classes 96`

| Split | Config | Frozen Top-1 | Frozen Top-5 | Frozen MRR | Native Top-1 | Native Top-5 | Native fn / err / cmt Top-1 | Accepted (escalate) cov -> Top-1 | Compile wall | Artifact |
|---|---|---:|---:|---:|---:|---:|---|---|---:|---:|
| PostgreSQL DEV (600, DEV) | Tier 1 `graft compile` (78 modules) | 69.00 | 90.33 | 0.7783 | 67.17 | 88.50 | 74 / 72 / 55 | 43.17% -> 89.96% | 120 s | 110.4 MB |
| PostgreSQL DEV (600, DEV) | `--rerank` 3B (78 modules) | 69.00 | 91.33 | 0.7852 | 67.67 | 89.83 | 74 / 70 / 59 | 49.67% -> 89.6% | reused | 110.4 MB |
| PostgreSQL DEV (600, DEV) | `graft compile --train` (78 modules) | 70.67 | 91.17 | 0.7939 | 69.50 | 89.17 | 78 / 73 / 58 | 66.0% -> 85.86% | 1119 s | 338.8 MB |
| CPython DEV (300, DEV) | Tier 1 `graft compile` (96 modules) | 66.67 | 84.00 | 0.7365 | 64.67 | 82.67 | 62 / 59 / 73 | 37.33% -> 91.96% | 99 s | 81.7 MB |
| CPython DEV (300, DEV) | `--rerank` 3B (96 modules) | 67.33 | 85.00 | 0.7486 | 65.00 | 84.00 | 63 / 60 / 72 | 48.0% -> 93.06% | reused | 81.7 MB |
| CPython DEV (300, DEV) | `graft compile --train` (96 modules) | 70.33 | 86.33 | 0.7721 | 68.67 | 86.33 | 68 / 63 / 75 | 58.0% -> 92.53% | 1093 s | 310.2 MB |
| Prometheus DEV (300, DEV) | Tier 1 `graft compile` (71 modules) | 69.33 | 89.67 | 0.7799 | 67.33 | 88.33 | 61 / 66 / 75 | 46.67% -> 90.71% | 23 s | 26.8 MB |
| Prometheus DEV (300, DEV) | `--rerank` 3B (71 modules) | 72.33 | 91.00 | 0.7980 | 70.00 | 89.33 | 62 / 72 / 76 | 62.33% -> 89.3% | reused | 26.8 MB |
| Prometheus DEV (300, DEV) | `graft compile --train` (71 modules) | 71.33 | 91.67 | 0.7955 | 68.67 | 89.67 | 63 / 71 / 72 | 71.33% -> 86.45% | 802 s | 255.2 MB |
| Tokio DEV (300, DEV) | Tier 1 `graft compile` (58 modules) | 58.33 | 87.00 | 0.7087 | 55.00 | 85.67 | 58 / 46 / 61 | 37.0% -> 80.18% | 17 s | 21.5 MB |
| Tokio DEV (300, DEV) | `--rerank` 3B (58 modules) | 67.33 | 89.00 | 0.7709 | 64.33 | 87.33 | 67 / 64 / 62 | 47.0% -> 79.43% | reused | 21.5 MB |
| Tokio DEV (300, DEV) | `graft compile --train` (58 modules) | 65.67 | 89.33 | 0.7593 | 61.33 | 87.33 | 62 / 61 / 61 | 39.0% -> 82.91% | 597 s | 250.0 MB |
| CPython TEST45 (300) | Tier 1 `graft compile` (96 modules) | 63.67 | 89.00 | 0.7394 | 62.00 | 86.00 | 67 / 51 / 68 | 41.0% -> 89.43% | 92 s | 82.0 MB |
| CPython TEST45 (300) | `--rerank` 3B (96 modules) | 68.00 | 91.00 | 0.7763 | 66.67 | 90.67 | 70 / 57 / 73 | 51.67% -> 89.03% | reused | 82.0 MB |
| CPython TEST45 (300) | `graft compile --train` (96 modules) | 70.33 | 91.33 | 0.7893 | 68.33 | 90.00 | 71 / 56 / 78 | 46.67% -> 92.14% | 1005 s | 310.5 MB |
| Prometheus TEST (300) | Tier 1 `graft compile` (71 modules) | 71.00 | 90.67 | 0.7883 | 69.67 | 89.00 | 61 / 68 / 80 | 51.67% -> 93.55% | 24 s | 27.1 MB |
| Prometheus TEST (300) | `--rerank` 3B (71 modules) | 71.33 | 91.33 | 0.7934 | 69.67 | 90.00 | 59 / 69 / 81 | 64.33% -> 91.71% | reused | 27.1 MB |
| Prometheus TEST (300) | `graft compile --train` (71 modules) | 73.00 | 92.00 | 0.8024 | 71.33 | 91.00 | 64 / 68 / 82 | 62.33% -> 92.51% | 784 s | 255.6 MB |
| Tokio TEST (300) | Tier 1 `graft compile` (58 modules) | 65.33 | 83.33 | 0.7291 | 64.67 | 81.33 | 63 / 60 / 71 | 40.67% -> 91.8% | 17 s | 21.8 MB |
| Tokio TEST (300) | `--rerank` 3B (58 modules) | 63.00 | 84.67 | 0.7220 | 62.33 | 84.00 | 62 / 56 / 69 | 46.67% -> 92.14% | reused | 21.8 MB |
| Tokio TEST (300) | `graft compile --train` (58 modules) | 64.00 | 84.00 | 0.7210 | 63.00 | 83.00 | 64 / 54 / 71 | 43.67% -> 92.37% | 609 s | 250.3 MB |

Label-map ceilings with this grouping: TEST CPython 100.0%, Prometheus 100.0%, Tokio 98.67%; DEV PostgreSQL 100.0%,
CPython 99.67%, Prometheus 100.0%, Tokio 99.0%. PostgreSQL TEST29 is closed and was not re-run with this grouping.

0.1.1 default on the same harness (frozen Top-1 / Top-5): PostgreSQL TEST29 66.33 / 88.00, PostgreSQL DEV 66.83 / 88.17,
CPython 50.67 / 73.33, Prometheus 50.00 / 81.00, Tokio 35.33 / 54.33. An earlier round reported 46.67 / 67.67 for
0.1.1 on CPython raw; this harness measures 50.67 / 73.33 (not chased; different run environment). Both are kept.

Granularity sweep (Tier 1, DEV, frozen Top-1; PostgreSQL / CPython / Prometheus / Tokio):

| Partition | Modules | Frozen Top-1 | Mean |
|---|---|---|---:|
| first 0.1.2 cut, adaptive <= 64 | 35 / 46 / 32 / 29 | 70.17 / 38.00 / 54.67 / 48.67 | 52.88 |
| directory tree, max 64 | 64 / 64 / 64 / 58 | 69.00 / 53.33 / 70.00 / 58.33 | 62.67 |
| **directory tree, max 96 (shipped)** | 78 / 96 / 71 / 58 | 69.00 / 66.67 / 69.33 / 58.33 | **65.83** |
| directory tree, max 128 | 86 / 108 / 71 / 58 | 69.33 / 65.67 / 69.33 / 58.33 | 65.67 |

Per-repo `--train` details, shipped grouping (from each adapter manifest, `repo_reranker`):

| Repo (split) | Queries train / val | Redaction leaks | Self-sup val: Stage-1 -> general -> per-repo Top-1 | Train min / total min | Peak VRAM | Escalate thr |
|---|---|---:|---|---:|---:|---:|
| PostgreSQL (DEV copy) | 4500 / 240 | 0 | 67.5 -> 65.42 -> 71.25 (kept) | 13.08 / 16.6 | 8.05 GB | 0.45 |
| CPython (DEV copy) | 4500 / 240 | 0 | 50.42 -> 51.67 -> 59.58 (kept) | 12.43 / 16.43 | 8.06 GB | 0.45 |
| Prometheus (DEV copy) | 4099 / 240 | 0 | 63.75 -> 69.17 -> 72.08 (kept) | 11.84 / 12.95 | 8.06 GB | 0.4 |
| Tokio (DEV copy) | 3036 / 240 | 0 | 57.92 -> 61.25 -> 67.08 (kept) | 8.71 / 9.64 | 8.05 GB | 0.55 |
| CPython (TEST copy) | 4500 / 240 | 0 | 45.42 -> 54.17 -> 55.0 (kept) | 12.05 / 15.18 | 8.06 GB | 0.6 |
| Prometheus (TEST copy) | 4188 / 240 | 0 | 61.67 -> 64.58 -> 67.92 (kept) | 11.53 / 12.66 | 8.05 GB | 0.55 |
| Tokio (TEST copy) | 3109 / 240 | 0 | 53.33 -> 57.5 -> 62.92 (kept) | 8.91 / 9.84 | 8.04 GB | 0.55 |

## First 0.1.2 cut (adaptive partition <= 64 modules), superseded

Kept as logged. PostgreSQL TEST29 numbers below are the only TEST29 numbers for 0.1.2.

| Split | Config | Frozen Top-1 | Frozen Top-5 | Frozen MRR | Native Top-1 | Native Top-5 | Native fn / err / cmt Top-1 | Accepted (escalate) cov -> Top-1 | Compile wall | Artifact |
|---|---|---:|---:|---:|---:|---:|---|---|---:|---:|
| PostgreSQL DEV (600, DEV) | Tier 1 `graft compile` | 70.17 | 90.83 | 0.7904 | 70.17 | 90.67 | 76 / 76 / 59 | 51.5% -> 90.61% | 120 s | 101.4 MB |
| PostgreSQL DEV (600, DEV) | `--rerank` 3B | 70.83 | 92.17 | 0.8016 | 70.83 | 92.00 | 78 / 74 / 62 | 53.7% -> 89.75% | reused | 101.4 MB |
| PostgreSQL DEV (600, DEV) | `--rerank` 7B | 72.33 | 91.67 | 0.8107 | 72.33 | 91.50 | 78 / 75 / 64 | 50.8% -> 91.48% | reused | 101.4 MB |
| PostgreSQL DEV (600, DEV) | `graft compile --train` | 73.33 | 92.00 | 0.8179 | 73.33 | 91.67 | 78 / 76 / 66 | 53.8% -> 91.95% | 1147 s | 329.9 MB |
| PostgreSQL TEST29 (300) | Tier 1 `graft compile` | 71.00 | 89.67 | 0.7940 | 71.00 | 89.67 | 74 / 70 / 69 | 54.7% -> 91.46% | 120 s | 101.4 MB |
| PostgreSQL TEST29 (300) | `graft compile --train` | 75.67 | 92.33 | 0.8290 | 75.67 | 92.00 | 81 / 70 / 76 | 59.3% -> 92.13% | 1147 s | 329.9 MB |
| CPython TEST45 (300) | Tier 1 `graft compile` | 44.00 | 59.00 | 0.5054 | 60.33 | 86.67 | 57 / 56 / 68 | 40.7% -> 63.93% | 100 s | 80.1 MB |
| CPython TEST45 (300) | `--rerank` 3B | 47.00 | 61.33 | 0.5315 | 67.33 | 91.33 | 70 / 57 / 75 | 53.0% -> 60.38% | reused | 80.1 MB |
| CPython TEST45 (300) | `--rerank` 7B | 44.67 | 61.67 | 0.5207 | 64.00 | 90.33 | 65 / 56 / 71 | 45.0% -> 64.44% | reused | 80.1 MB |
| CPython TEST45 (300) | `graft compile --train` | 47.00 | 61.00 | 0.5343 | 62.67 | 89.67 | 61 / 57 / 70 | 54.7% -> 60.37% | 1033 s | 308.6 MB |
| Prometheus TEST (300) | Tier 1 `graft compile` | 56.00 | 71.33 | 0.6231 | 70.67 | 91.00 | 66 / 68 / 78 | 58.0% -> 72.99% | 29 s | 26.1 MB |
| Prometheus TEST (300) | `--rerank` 3B | 56.67 | 71.67 | 0.6270 | 73.00 | 91.33 | 69 / 69 / 81 | 66.0% -> 71.72% | reused | 26.1 MB |
| Prometheus TEST (300) | `--rerank` 7B | 56.00 | 72.00 | 0.6243 | 71.67 | 92.00 | 67 / 67 / 81 | 55.7% -> 73.65% | reused | 26.1 MB |
| Prometheus TEST (300) | `graft compile --train` | 57.33 | 71.00 | 0.6295 | 75.00 | 90.67 | 73 / 72 / 80 | 68.3% -> 70.73% | 803 s | 254.6 MB |
| Tokio TEST (300) | Tier 1 `graft compile` | 52.00 | 65.67 | 0.5794 | 63.33 | 88.00 | 57 / 60 / 73 | 45.3% -> 77.94% | 22 s | 20.6 MB |
| Tokio TEST (300) | `--rerank` 3B | 51.67 | 67.33 | 0.5818 | 66.67 | 90.67 | 67 / 56 / 77 | 50.3% -> 75.50% | reused | 20.6 MB |
| Tokio TEST (300) | `--rerank` 7B | 53.00 | 66.33 | 0.5874 | 67.33 | 89.67 | 65 / 60 / 77 | 45.3% -> 74.26% | reused | 20.6 MB |
| Tokio TEST (300) | `graft compile --train` | 53.33 | 66.33 | 0.5894 | 65.67 | 87.33 | 65 / 58 / 74 | 49.0% -> 76.87% | 647 s | 249.1 MB |

Label-map ceilings (frozen Top-1 upper bound): PostgreSQL 100.0%, CPython 66.0%, Prometheus 79.33%, Tokio 75.33%.

Per-repo `--train` details (from each adapter manifest, `repo_reranker`):

| Repo | Queries train / val | Redaction leaks | Self-sup val: Stage-1 -> general -> per-repo Top-1 | Train min / total min | Peak VRAM | Escalate thr |
|---|---|---:|---|---:|---:|---:|
| PostgreSQL | 4500 / 240 | 0 | 67.5 -> 65.83 -> 71.25 (kept) | 12.68 / 16.85 | 8.06 GB | 0.6 |
| CPython | 4500 / 240 | 0 | 53.33 -> 55.83 -> 60.83 (kept) | 12.07 / 15.21 | 8.06 GB | 0.5 |
| Prometheus | 4230 / 240 | 0 | 61.25 -> 65.42 -> 67.92 (kept) | 11.5 / 12.64 | 8.04 GB | 0.5 |
| Tokio | 3112 / 240 | 0 | 54.58 -> 59.58 -> 66.25 (kept) | 8.71 / 10.34 | 8.05 GB | 0.55 |

Single-query latency through `AdapterRuntime` (PostgreSQL adapter, `scripts/latency.py`, n=60 after 5 warm-up):

| Tier | Device | p50 ms | p95 ms | Peak VRAM GB |
|---|---|---:|---:|---:|
| tier1-cuda | L40S | 14.89 | 15.24 | 1.13 |
| rr3b-bf16 | L40S | 53.53 | 54.79 | 7.05 |
| rr3b-4bit | L40S | 134.23 | 135.23 | 3.37 |
| rr7b-bf16 | L40S | 86.13 | 87.34 | 15.46 |
| rr7b-4bit | L40S | 117.43 | 119.21 | 6.82 |
| rr7b-bf16-3p | L40S | 173.24 | 182.36 | 15.66 |
| tier1 torch fp32 | CPU of the L40S host (4 vCPU) | 294.76 | 326.29 | 0.0 |
| tier1 numpy (no torch) | 16-core ARM Neoverse-V2 CPU | 6.38 | 64.21 | — |
| rr3b fp32 | 16-core ARM Neoverse-V2 CPU (n=8) | 13047.6 | 15373.9 | — |

0.1.1 reference (same frozen sets, CLI): PostgreSQL TEST29 default 66.33 / 88.00 (MRR 0.7581); CPython raw repo 46.67 / 67.67 (earlier round; 50.67 / 73.33 on this harness); CPython `--examples` 66.00 / 83.67.
Research reference (round 2, not CLI): PostgreSQL TEST29 82.67 / 95.67 with PostgreSQL-trained rerankers.
