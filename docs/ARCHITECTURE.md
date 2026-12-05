# Graft Architecture

Graft compiles a repository or labeled policy set into a compact `.safetensors` specialist adapter that sits on top of a single shared neural backbone. Instead of injecting 10k–100k+ tokens of repository structure or policy prose into a frontier LLM prompt on every turn, an agent or router queries the compiled specialist locally in milliseconds and only escalates uncertain queries.

## End-to-End Pipeline

```
                        +---------------------------------------+
                        |   Repository / Policy Examples Input  |
                        |  (files, symbols, errmsgs, comments)  |
                        +-------------------+-------------------+
                                            |
                          `graft compile` (zero-backprop default)
                          auto-groups large repos by subsystem
                                            |
                                            v
                  +---------------------------------------------------+
                  |        Shared Frozen Backbone (0.6B, 1.15 GB)     |
                  |  Default: Qwen3-Embedding-0.6B (L28/28, mix pool) |
                  |  Legacy/fast chop: Qwen3-0.6B (L14/28, mean pool) |
                  |  Hardware: CUDA Graph (CUDA) | MPS (Apple) | CPU  |
                  +-------------------------+-------------------------+
                                            |
          +---------------------------------+---------------------------------+
          |                                 |                                 |
          v                                 v                                 v
+-------------------+            +---------------------+           +----------------------+
| ZCA-Whitened kNN  |            | Code-Aware Lexical  |           | Primal/Dual Ridge +  |
| Support Index     |            | BM25 Inverted Index |           | Spherical Prototypes |
| (int8 quantized,  |            | (exact idents,      |           | (closed-form D x D   |
|  cosine top-50)   |            |  snake/camel split, |           |  solve, zero epochs) |
|                   |            |  char 3-5 grams)    |           |                      |
+---------+---------+            +----------+----------+           +----------+-----------+
          |                                 |                                 |
          +---------------------------------+---------------------------------+
                                            |
                                            v
                  +---------------------------------------------------+
                  |   DEV-Tuned Hybrid Fusion + Menon Prior Debiasing |
                  |   p = debias(0.65 * kNN + 0.30 * BM25 + 0.05 * R) |
                  |   Single self-contained `.graft.safetensors` file |
                  +-------------------------+-------------------------+
                                            |
               +----------------------------+----------------------------+
               | (default Tier 1)                                        | (optional Tier 2)
               v                                                         v
+------------------------------+                        +-----------------------------------+
|  Direct Prediction + Top-K   |                        |  `graft compile --train`          |
|  Sub-15 ms on GPU (CUDA      |                        |  Dual-pool LoRA-r32 contrastive   |
|  Graph), ~30-90 ms on CPU,   |                        |  fine-tune (cosine margin + Menon |
|  confidence-based escalation |                        |  logit adjustment) + BM25 fusion  |
+------------------------------+                        +-----------------+-----------------+
                                                                          |
                                                                          | (optional `--rerank`)
                                                                          v
                                                        +-----------------------------------+
                                                        |  Cross-Encoder Reranker           |
                                                        |  Qwen3-Reranker-0.6B LoRA over    |
                                                        |  top-K candidate modules + local  |
                                                        |  code evidence snippets           |
                                                        +-----------------------------------+
```

## Core Concepts

### 1. One Shared Trunk, Many Tiny Specialists ("Experts")
Every compiled adapter targets a specific repository or policy task (for example: `postgres_locator`, `auth_guardrail`, `incident_router`, or per-repo codebase maps). In `graft serve` and `AdapterRuntime`, **one** frozen backbone stays resident in GPU/MPS/CPU memory while dozens or hundreds of `.safetensors` specialists hot-swap in microseconds via an LRU cache.

For legacy chopped causal backbones (`qwen3-0.6b` L14/28, `qwen3-4b` L18/36, `qwen3.5-9b` L20/32), Graft truncates the decoder at its mid-layer semantic saturation point and deletes `lm_head`. For retrieval-specialized backbones (`qwen3-embedding-0.6b`, `qwen3-embedding-4b`, `qwen3-embedding-8b`), Graft runs the full embedding encoder with `mix` (`0.55 * last + 0.45 * mean`) or `dual` (`concat(last, mean)`) pooling and no `lm_head`.

### 2. Tier 1 — Zero-Backprop Hybrid Compilation (`graft compile <repo>`)
Running `graft compile <repo>` with no flags requires **zero gradient descent**:
1. **Scan & Auto-Grouping (`graft/scanner.py`)**: Walks the repository, ignores build/vendor directories, counts SLOC, and extracts symbols (functions, classes, structs, multiline C definitions), HTTP routes, error messages, and docstrings/block comments. For repositories up to 64 code files, each file is a target class. For larger repositories (e.g. PostgreSQL or CPython), Graft automatically switches to balanced directory subsystem grouping — collapsing high-fanout plugin directories (`contrib/*`) and splitting mega-directories (`src/backend/*`) so 100% of the codebase is covered without truncating to 32 files.
2. **ZCA Whitening + Primal/Dual Ridge (`graft/compiler.py`)**: Encodes all extracted views once through `Qwen3-Embedding-0.6B`, fits regularized ZCA whitening (`Sigma^{-1/2}`) to remove anisotropy, and solves closed-form Ridge regression (`D x D` primal solve when `N > D`, `N x N` dual solve when `N <= D`) plus spherical class prototypes.
3. **Embedded Quantized kNN Index (`graft/compiler.py`, `graft/runtime.py`)**: Quantizes normalized whitened support embeddings to per-row absmax `int8` (1 byte/dim, ~2x smaller than fp16 with <0.05% cosine drift) and embeds them directly inside the `.safetensors` artifact (`knn.embeddings_i8`, `knn.scales`, `knn.labels`). At query time, top-50 cosine neighbors vote with temperature `T=0.06`.
4. **Embedded Code-Aware Lexical BM25 (`graft/lexical.py`)**: Pure-NumPy CSR inverted index stored inside the same `.safetensors` file (`bm25.vocab_zlib`, `bm25.idf`, `bm25.indptr`, `bm25.indices`, `bm25.weights`). Tokenizes code identifiers into exact tokens (`E:`), `snake_case`/`camelCase` subtokens (`S:`), subtoken prefixes/suffixes (`P:`, `X:`), bigrams (`B:`, `W:`), and word-boundary character 3–5 grams (`C:`), with sqrt-damped TF and per-query z-score probability calibration.
5. **Hybrid Fusion + Menon Prior Debiasing (`graft/runtime.py`)**: Combines `0.65 * kNN + 0.30 * BM25 + 0.05 * Ridge` and applies Menon post-hoc class-prior debiasing (`p_c / pi_c^tau`, `tau=0.50`) when class sizes are imbalanced.
6. **Hardware Acceleration (`graft/chop.py`)**: Automatically selects `cuda` (with CUDA Graph capture enabled by default for batch=1 queries), `mps` on Apple Silicon, or `cpu` otherwise. Legacy `0.1.0` `.safetensors` adapters (without whitening, kNN, or BM25 tensors) remain 100% loadable.

### 3. Tier 2 — Optional LoRA Fine-Tuning & Cross-Encoder Reranking (`--train`, `--rerank`)
When higher accuracy is worth 1–5 minutes of GPU compilation, `graft compile <repo> --train` (requires `pip install 'graft-ml[train]'`):
- Fine-tunes rank-32 LoRA adapters across attention and MLP projections of `Qwen3-Embedding-0.6B` with **dual pooling** (`concat(last, mean)` -> 2048-dim -> 512-dim LayerNorm projection), cosine margin (`m=0.05`), and **Menon Logit Adjustment** (`tau=0.55`) during training.
- Merges the LoRA weights at load time for zero runtime overhead and fuses with the embedded BM25 lexical index.
- Adding `--rerank` also trains a compact `Qwen3-Reranker-0.6B` LoRA cross-encoder with listwise InfoNCE over hard negatives, reranking the top-8 candidate modules with local code evidence snippets at query time.

### 4. Confidence-Aware Escalation
Because Graft returns calibrated class probabilities, callers can escalate low-confidence queries to a frontier model or code search tool (e.g., escalating the least confident ~20% of queries on PostgreSQL pushes accepted localization accuracy to ~90% while avoiding frontier calls on the other ~80%).

### 5. Artifact Footprint
- **Small repo (8–32 files, ~80–500 views)**: ~3.6–4.5 MB single `.safetensors` file.
- **Large monorepo (~1M SLOC, e.g., PostgreSQL REL_18_6, ~72k views)**: ~75–85 MB single `.safetensors` file (dominated by the int8 kNN support index and zlib-compressed BM25 vocabulary). Disable kNN (`--no-knn`) or cap items (`--knn-max-items 8192`) to shrink back down to ~5–15 MB at the cost of lower fine-grained recall.
- **Tier-2 LoRA (`--train`)**: `.safetensors` head + BM25 index plus a sibling `.lora/` PEFT adapter directory (~40–50 MB total; +~45 MB for `.reranker/` when `--rerank` is enabled).
