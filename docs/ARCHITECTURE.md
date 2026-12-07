# Graft Architecture

Graft compiles a repository or labeled policy set into a compact `.safetensors` specialist adapter that sits on top of a single shared neural backbone. Instead of injecting 10k–100k+ tokens of repository structure or policy prose into a frontier LLM prompt on every turn, an agent or router queries the compiled specialist locally in milliseconds and only escalates uncertain queries.

## End-to-End Pipeline (v0.1.2)

```
                        +---------------------------------------+
                        |   Repository / Policy Examples Input  |
                        |  (files, symbols, errmsgs, comments,  |
                        |   imports, full source bodies)        |
                        +-------------------+-------------------+
                                            |
                          `graft compile` (zero-backprop default)
                          directory-tree subsystem partitioning (<= 96 classes)
                          (100% file coverage, zero dropped groups)
                                            |
                                            v
                  +---------------------------------------------------+
                  |        Shared Frozen Backbone (0.6B, 1.15 GB)     |
                  |  Default: Qwen3-Embedding-0.6B (L28/28, mix pool) |
                  |  Legacy/fast chop: Qwen3-0.6B (L14/28, mean pool) |
                  |  Hardware: CUDA Graph (CUDA) | MPS (Apple) | CPU  |
                  +-------------------------+-------------------------+
                                            |
     +--------------------------+-----------+-----------+--------------------------+
     |                          |                       |                          |
     v                          v                       v                          v
+------------------+  +-------------------+  +--------------------+  +----------------------+
| ZCA-Whitened kNN |  | Metadata Lexical  |  | Full-Source 14-Line|  | Primal/Dual Ridge +  |
| Support Index    |  | BM25 Index        |  | Window BM25 +      |  | Spherical Prototypes |
| (int8 quantized, |  | (exact idents,    |  | 6-Char Prefix      |  | (closed-form D x D   |
|  cosine top-50 + |  |  snake/camel,     |  | Sibling LCP Index  |  |  solve, zero epochs) |
|  evidence texts) |  |  char 3-5 grams)  |  | (delta-coded zlib) |  |                      |
+--------+---------+  +---------+---------+  +---------+----------+  +----------+-----------+
         |                      |                      |                        |
         +----------------------+----------------------+------------------------+
                                            |
                                            v
                  +---------------------------------------------------+
                  |  DEV-Tuned 4-Way Fusion + Menon Prior Debiasing   |
                  |  p = debias(0.52*FS + 0.45*kNN + 0.18*BM25        |
                  |             + 0.04*Ridge, tau=0.40)               |
                  |  Single self-contained `.graft.safetensors` v2    |
                  +-------------------------+-------------------------+
                                            |
               +----------------------------+----------------------------+
               | (default Tier 1, 0 backprop)                            | (optional Tier 2/3)
               v                                                         v
+------------------------------+                        +-----------------------------------+
|  Direct Prediction + Top-3   |                        |  `graft query --rerank`           |
|  Confidence + ESCALATE flag  |                        |  General Listwise Code Reranker   |
|  (calibrated threshold 0.50) |                        |  (multi-language Qwen2.5-Coder    |
|  CUDA Graph / MPS / CPU      |                        |   LoRA over top-10 candidates +   |
+------------------------------+                        |   full-source evidence snippets;  |
                                                        |   bf16 CUDA Graph or --quant 4bit)|
                                                        +-----------------+-----------------+
                                                                          |
                                                                          | (optional `--train`)
                                                                          v
                                                        +-----------------------------------+
                                                        |  `graft compile --train`          |
                                                        |  Per-repo Stage-1 LoRA r32 +      |
                                                        |  optional per-repo listwise       |
                                                        |  reranker warm-started from the   |
                                                        |  general reranker                 |
                                                        +-----------------------------------+
```

## Core Concepts

### 1. One Shared Trunk, Many Specialists ("Experts")
Every compiled adapter targets a specific repository or policy task (for example: `postgres_locator`, `auth_guardrail`, `incident_router`, or per-repo codebase maps). In `graft serve` and `AdapterRuntime`, **one** frozen backbone stays resident in GPU/MPS/CPU memory while dozens or hundreds of `.safetensors` specialists hot-swap in microseconds via an LRU cache.

For legacy chopped causal backbones (`qwen3-0.6b` L14/28, `qwen3-4b` L18/36, `qwen3.5-9b` L20/32), Graft truncates the decoder at its mid-layer semantic saturation point and deletes `lm_head`. For retrieval-specialized backbones (`qwen3-embedding-0.6b`, `qwen3-embedding-4b`, `qwen3-embedding-8b`), Graft runs the full embedding encoder with `mix` (`0.55 * last + 0.45 * mean`) or `dual` (`concat(last, mean)`) pooling and no `lm_head`.

### 2. Tier 1 — Zero-Backprop 4-Way Hybrid Compilation (`graft compile <repo>`)
Running `graft compile <repo>` with no flags requires **zero gradient descent** and runs on CPU, Apple Silicon (MPS), or CUDA:

1. **Multi-Language Scan & Adaptive Auto-Partitioning (`graft/scanner.py`)**:
   - Walks the repository, ignores build/vendor directories, counts SLOC, and extracts symbols (functions, classes, structs, Go/Rust/TS/C/Python definitions), imports/includes, HTTP routes, error messages, and docstrings/comments (`/* ... */`, `//`, `#`).
   - Generates structured module profiles (`file_profile` views summarizing path, imports, symbols, and comments) so Stage-1 captures codebase architecture, not just isolated lines.
   - For repositories up to 64 code files, each file is a target class. For larger repositories, the **directory-tree partition** (`partition_auto_subsystems`, default `max_classes=96`) starts from the natural depth-2 directories (`src/backend`, `Lib/asyncio`, `tokio/src`), keeps plugin umbrellas with many tiny children (`contrib/*`, `discovery/*`) as one class, then splits the largest group one level deeper while it holds more than 2x the mean class size (files / `max_classes`), down to depth 4. Direct files keep the parent name; child dirs with < 3 files go to `<parent>/other`; test/doc/header umbrellas are never split; any overflow past `max_classes` is rolled into `other`. **100% file coverage** (0.1.1 dropped every group past the 64th). The granularity was chosen on DEV splits of PostgreSQL, CPython, Prometheus and Tokio by frozen-label Top-1 (`bench/locator/`); the first 0.1.2 cut (adaptive, <= 64) was coarser and capped CPython's frozen-label score at 66%.
2. **Full-Source 14-Line Sliding-Window BM25 + 6-Char Prefix-Sibling Index (`graft/fullsource.py`)**:
   - Indexes 14-line overlapping windows (stride 7) across the entire source tree with code subtoken splitting (`snake_case`, `camelCase`, `UPPER_CASE`).
   - Builds an exact `>=6`-char identifier prefix-sibling table (`prefix6_map`) scored by longest common prefix (LCP), enabling zero-shot localization of unseen sibling functions (e.g., matching `HeapTupleHeaderGetCmin` against `HeapTupleHeaderGetCmax` in the same subsystem even when the queried identifier was never seen).
   - Delta-encodes and zlib-compresses postings into the single `.graft.safetensors` v2 file (`fswin.*` tensors), with vectorized NumPy loading and top-K window scoring.
3. **ZCA-Whitened kNN Support Index + Primal/Dual Ridge (`graft/compiler.py`)**:
   - Encodes extracted views once through `Qwen3-Embedding-0.6B`, fits regularized ZCA whitening (`Sigma^{-1/2}`), and solves closed-form Ridge regression (`D x D` primal solve when `N > D`, `N x N` dual solve when `N <= D`) plus spherical class prototypes.
   - Quantizes whitened support embeddings to per-row absmax `int8` (`knn.embeddings_i8`, `knn.scales`, `knn.labels`) and stores compact zlib-compressed support strings (`knn.texts_zlib`) for evidence extraction.
4. **Metadata Lexical BM25 (`graft/lexical.py`)**:
   - Pure-NumPy CSR inverted index over extracted symbols, routes, error strings, and comments (`bm25.*` tensors) with exact-token, subtoken, bigram, and character 3–5 gram features.
5. **4-Way Fusion + Menon Prior Debiasing (`graft/runtime.py`)**:
   - Combines `0.52 * FullSource + 0.45 * kNN + 0.18 * BM25 + 0.04 * Ridge` with Menon class-prior debiasing (`p_c / pi_c^0.40`).
   - Returns calibrated top-K predictions and an `escalate` boolean whenever `confidence < escalate_threshold` (default `0.50`, DEV-calibrated for ~90% accepted Top-1).
6. **Backward Compatibility**:
   - Legacy `0.1.0` and `0.1.1` `.graft.safetensors` files (without `fswin.*` or `knn.texts_zlib`) load and query transparently.

### 3. General Listwise Code Reranker (`graft query --rerank`)
Round 2 showed that **listwise joint reranking** (scoring all top-10 candidate subsystems simultaneously in a single prompt with full-source window snippets, prefix siblings, and semantic support matches) dramatically outperforms pointwise cross-encoders because the model compares conflicting evidence across candidates in one forward pass.

In v0.1.2, Graft ships a **repo-agnostic, multi-language general listwise reranker** (`graft/reranker.py`):
- Trained via LoRA on self-supervised localization packets mined from 11 diverse open-source training repositories spanning **C, Python, Go, Rust, and JS/TS** (completely disjoint from all benchmark evaluation repositories), with strict leave-one-out redaction of every queried literal from all candidate evidence.
- At query time (`graft query <adapter> "<q>" --rerank`):
  1. Stage 1 retrieves the top-10 candidate modules/files in milliseconds.
  2. Graft assembles compact per-candidate evidence directly from the embedded `FullSourceWindowIndex` and `knn.texts` inside the `.safetensors` file (no source repo required at query time).
  3. The reranker runs a single forward pass (projecting only the 10 letter rows `A`–`J` of `lm_head`, avoiding the full 152k-vocab matmul), blends with Stage-1 calibrated probabilities (`0.50 * reranker + 0.50 * stage1`, chosen on DEV), and supports optional `--tta-perms 3` permutation averaging and `--quant 4bit` (NF4) for smaller GPUs.
  4. On CUDA in bf16, static length-bucketed CUDA Graph replay accelerates single-query inference.
- **Distribution & Security**: Base weights load from Hugging Face Hub as usual; the compact LoRA adapter tarball is downloaded on first `--rerank` use from the GitHub release (`graft-reranker-3b-v0.1.2.tar.gz`, 222 MB, default; `graft-reranker-7b-v0.1.2.tar.gz`, 299 MB, with `--reranker-model 7b`) into `~/.cache/graft/rerankers/general-<model>-v0.1.2/`, with SHA-256 pinned in `graft/reranker.py` and tar path-traversal checks (override with `GRAFT_CACHE_DIR`, `GRAFT_RERANKER_PATH` or `--reranker-path`).

### 4. Optional Per-Repo Fine-Tuning (`graft compile --train`)
`graft compile <repo> --train` (`graft/repo_reranker.py`, `graft/selfsup.py`) needs one CUDA GPU:
1. Builds the normal Tier-1 adapter.
2. Mines unique-module literals from the repo (function names, error strings, comments; default 4,500, balanced by kind and module) and holds out 240 for validation.
3. Writes a temporary mirror of the repo with every mined literal deleted (identifiers, then strings, then identifiers again, so a removal cannot splice another literal back together), checks the leak count is 0, and compiles a Tier-1 adapter on the mirror. Each training prompt is therefore built from the same Stage-1 scores and evidence a genuinely unseen query would get, through the same `build_rerank_inputs` code `graft query --rerank` uses.
4. Fine-tunes the general reranker LoRA (3B default, `--reranker-model 7b`) for one pass with shuffled candidate order.
5. Keeps the per-repo reranker only if it beats the general reranker on the held-out queries, calibrates the escalate threshold on them, and records everything under `repo_reranker` in the manifest. Adapters with a `.reranker/` directory rerank automatically.

The 0.1.1 dual-pool LoRA encoder fine-tune is still available as `--train-encoder`.

### 5. Hardware Backends & Diagnostics (`graft doctor`)
- **CUDA (`--device cuda`)**: bf16/fp16 with CUDA Graph replay for both Stage-1 (`Qwen3-Embedding-0.6B`) and single-query bf16 reranking; optional `--quant 4bit` NF4 for 8–12 GB GPUs.
- **Apple Silicon (`--device mps`)**: fp16 MPS path for Stage-1 and reranker on unified-memory Macs.
- **CPU (`--device cpu` / `numpy`)**: Full PyTorch CPU execution or zero-dependency `numpy` mode (pure lexical + full-source + hashed projection, requiring no torch/GPU at all).
- **`graft doctor`**: Inspects Python, PyTorch, CUDA/MPS availability, VRAM, `transformers`/`peft`/`bitsandbytes`, and cache health, recommending the fastest tier available on the current machine.
