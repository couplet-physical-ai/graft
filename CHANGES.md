# Changelog

## 0.1.2 (2026-12-07)

Benchmarks below were measured through the real `graft compile` / `graft query` CLI on frozen, zero-leakage test
sets. Choices were made on DEV only (PostgreSQL `pg_dev.json` and held-out splits of the training repos).
See `bench/locator/` to reproduce, and the README results table for per-repo numbers, including where 0.1.2 loses.

### New
- **Full-source window index in the default compile.** `graft compile <repo>` now also embeds a 14-line
  sliding-window BM25 over the whole source tree plus a 6-character identifier prefix-sibling table
  (`graft/fullsource.py`, `fswin.*` tensors). It answers "which subsystem has code like this" for identifiers that
  were never extracted as symbols. Fusion is now 4-way (full-source .52, kNN .45, BM25 .18, ridge .04, prior
  tau .40), tuned on DEV. Zero backprop, still CPU-friendly. `--no-fullsource` turns it off.
- **General listwise code-locator reranker: `graft query --rerank` works on any repo.** A LoRA on
  Qwen2.5-Coder (3B default, 7B optional) reads the top-10 candidate modules with retrieved source snippets,
  prefix siblings and nearest support views, and picks one letter A-J in a single forward pass. It was trained
  on 17,530 self-supervised packets from 11 public repos (C, Python, Go, Rust, JS/TS) that share nothing with the
  evaluation repos. The adapter downloads on first use from the GitHub release, is SHA-256 verified, and is
  cached under `~/.cache/graft/rerankers/` (`$GRAFT_CACHE_DIR`, `$GRAFT_RERANKER_PATH`, `--reranker-path`).
  Base weights come from the Hugging Face hub.
  - `--reranker-model {3b,7b}` (or `$GRAFT_RERANKER_MODEL`); `--quant 4bit` (NF4, CUDA); `--tta-perms 3`.
  - bf16 CUDA Graph replay for single queries; letter-row projection instead of the full vocab matmul.
- **`graft compile --train` is now per-repo reranker fine-tuning.** It builds the Tier-1 adapter, mines
  self-supervised queries (function names, error strings, comments) from your repo, strips every mined literal
  from a temporary mirror before indexing (strict leave-one-out, leak count checked), and fine-tunes the general
  reranker on them. The result is kept only if it beats the general reranker on a held-out slice of those
  queries, and the escalate threshold is calibrated on that slice. Adapters built this way rerank automatically.
  Default 4,500 queries (`--train-queries`); about 19 min wall and 8 GB VRAM on one L40S for PostgreSQL.
  The 0.1.1 LoRA encoder fine-tune moved to `--train-encoder`.
- **`graft doctor`**: Python, torch / transformers / peft / bitsandbytes, CUDA / MPS, VRAM, cache state, and the
  fastest tier this machine can run.
- **`graft query` output**: top-3 with confidence and an `ESCALATE` flag below a DEV-calibrated threshold
  (default 0.50: about 90% accepted Top-1 on PostgreSQL DEV). `--escalate-threshold` overrides it.
- **One-line `graft compile` summary** with tier, size and time; `--verbose` for detail.

### Fixed
- **Raw-repo grouping.** Automatic subsystem discovery is now a directory-tree partition
  (`partition_auto_subsystems`, `--max-classes` default 96, was 64): natural depth-2 directories, plugin umbrellas
  kept whole, large groups split top-down, tiny children in `<parent>/other`, overflow in `other`. 100% of files are
  covered; 0.1.1 silently dropped every group past the 64th (36 of 100 on CPython). The granularity was picked on
  new DEV splits by frozen-label Top-1; Tier 1 on the frozen test sets vs 0.1.1: CPython 63.67 vs 50.67, Prometheus
  71.00 vs 50.00, Tokio 65.33 vs 35.33 (PostgreSQL DEV 69.00 vs 66.83). Repos up to 64 files still get one class per
  file.
- Go, Rust and TypeScript `//` comments are extracted; files record their imports; per-file profile views.
- Clear errors (exit code 2, no traceback) when torch, peft or a GPU is missing for `--rerank`, `--train`,
  `--quant 4bit`, or when `--device cuda` / `--device mps` is requested on a machine without it.
- Compile is faster on CPU: covariance eigendecomposition instead of a full SVD for large support sets
  (PostgreSQL numpy compile 229 s to 73 s), vectorized full-source postings and scoring.

### Changed
- Adapter format `graft_format` "2" (adds `fswin.*` and `knn.texts_zlib`). 0.1.0 and 0.1.1 adapters still load.
- `prior_tau` default 0.40 (was 0.50). `graft query --top-k` default 3.
- The old pointwise Qwen3-Reranker-0.6B path was removed.

### Benchmarks (`bench/locator/`)
- DEV splits for CPython, Prometheus and Tokio (`build_dev_sets.py`; 300 each, disjoint from TEST, DEV copies with
  TEST and DEV strings redacted) used to choose the grouping; `eval_cli.py --repos cpy_dev prom_dev tokio_dev`.
- Two new frozen held-out repos built up front and never tuned on: Prometheus v3.2.1 (Go, 300 queries,
  30 subsystems) and Tokio 1.44.1 (Rust, 300 queries, 38 subsystems). `build_multilang_eval.py` rebuilds them
  and the redacted copies of all four eval repos (0 leaks).
- `eval_cli.py` runs every configuration through the CLI and reports two scores: against the frozen label space
  (CLI classes mapped by majority file label) and "native" (gold = the CLI class that contains the query's
  source file). `latency.py` and `calibrate_escalate.py` added.
