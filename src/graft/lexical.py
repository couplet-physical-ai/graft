"""Code-aware lexical BM25 index (identifier subtokens + char 3-5 grams) serialized into Graft adapters.

Pure-NumPy + Python stdlib (zero scipy/sklearn dependency) so the core `graft-ml` wheel stays
lightweight and runs anywhere. Encodes compact CSR sparse postings inside the `.safetensors`
artifact (`bm25.indptr`, `bm25.indices`, `bm25.weights`, `bm25.idf`, `bm25.doc_lens`) plus a
zlib-compressed UTF-8 vocabulary tensor (`bm25.vocab_zlib`) so the entire hybrid specialist
remains a single self-contained `.safetensors` file.
"""
from __future__ import annotations

import math
import re
import zlib
from collections import Counter
from dataclasses import dataclass
from typing import Dict, List, Mapping, Sequence, Tuple

import numpy as np

_IDENT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_NON_ALNUM_RE = re.compile(r"[^a-z0-9_]+")


def code_tokenize(text: str, *, include_char_ngrams: bool = True, max_char_tokens: int = 128) -> List[str]:
    """Code-aware tokenizer combining exact identifiers, snake/camel subtokens, prefixes/suffixes,
    adjacent bigrams, and word-boundary character 3-5 grams."""
    raw_toks = _IDENT_RE.findall(text)
    out: List[str] = []
    for tok in raw_toks:
        low = tok.lower()
        if len(low) < 2:
            continue
        out.append(f"E:{low}")
        parts = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", tok)
        parts = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1_\2", parts)
        subs = [p.lower() for p in parts.split("_") if len(p) >= 2]
        for s in subs:
            out.append(f"S:{s}")
        for i in range(len(subs) - 1):
            out.append(f"B:{subs[i]}_{subs[i + 1]}")
        if len(subs) >= 2:
            out.append(f"P:{subs[0]}")
            out.append(f"X:{subs[-1]}")

    words = [t.lower() for t in raw_toks if len(t) >= 2]
    for i in range(min(len(words) - 1, 64)):
        out.append(f"W:{words[i]}_{words[i + 1]}")

    if include_char_ngrams:
        # Word-boundary character 3..5 grams on normalized tokens (catches C stems like btree/bt, jsonb, pgstat)
        char_added = 0
        seen_words = set()
        for w in words:
            if len(w) < 3 or w in seen_words:
                continue
            seen_words.add(w)
            padded = f" {w[:24]} "
            L = len(padded)
            for n in (3, 4, 5):
                if L < n:
                    continue
                for i in range(L - n + 1):
                    out.append(f"C:{padded[i : i + n]}")
                    char_added += 1
                    if char_added >= max_char_tokens:
                        break
                if char_added >= max_char_tokens:
                    break
            if char_added >= max_char_tokens:
                break
    return out


def _softmax(x: np.ndarray, temp: float = 1.0) -> np.ndarray:
    scaled = x / max(temp, 1e-6)
    shifted = scaled - np.max(scaled, axis=-1, keepdims=True)
    ex = np.exp(shifted)
    return ex / np.maximum(np.sum(ex, axis=-1, keepdims=True), 1e-12)


@dataclass
class LexicalBM25Index:
    """Compact class-level + item-level-free BM25 index stored directly inside `.safetensors`.

    Stores a CSR inverted index mapping each vocabulary token -> `(class_id, bm25_tf_norm)` pairs
    plus per-token IDF, enabling < 0.2 ms pure-NumPy scoring at query time.
    """

    vocab: Dict[str, int]
    idf: np.ndarray            # (V,) float32
    indptr: np.ndarray         # (V + 1,) int32
    indices: np.ndarray        # (NNZ,) int32  (class indices)
    weights: np.ndarray        # (NNZ,) float16 (precomputed BM25 tf_norm * idf * kind_weight)
    num_classes: int
    score_temp: float = 4.0

    @classmethod
    def fit(
        cls,
        texts: Sequence[str],
        labels: Sequence[int],
        num_classes: int,
        *,
        class_names: Sequence[str] | None = None,
        k1: float = 1.2,
        b: float = 0.75,
        max_vocab: int = 250_000,
        min_df: int = 1,
        score_temp: float = 4.0,
    ) -> "LexicalBM25Index":
        """Build a BM25 inverted index over support texts grouped by class."""
        C = int(num_classes)
        cls_tok_cnt: List[Counter] = [Counter() for _ in range(C)]
        cls_len = np.zeros(C, dtype=np.float64)

        for txt, lbl in zip(texts, labels):
            c = int(lbl)
            if 0 <= c < C:
                toks = set(code_tokenize(txt))
                for t in toks:
                    cls_tok_cnt[c][t] += 1
                cls_len[c] += len(toks)

        if class_names is not None:
            for c, cname in enumerate(class_names):
                if 0 <= c < C:
                    toks = set(code_tokenize(cname))
                    for t in toks:
                        cls_tok_cnt[c][t] += 2
                    cls_len[c] += len(toks)

        df: Counter = Counter()
        total_tf: Counter = Counter()
        for c in range(C):
            for t, cnt in cls_tok_cnt[c].items():
                df[t] += 1
                total_tf[t] += cnt

        # Drop singleton char n-grams and word-bigrams first (noise), preserve exact/subtoken stems
        cand_tokens = [
            t for t, d in df.items()
            if d >= min_df and not (t.startswith(("C:", "W:")) and total_tf[t] < 2 and len(df) > 40_000)
        ]
        if len(cand_tokens) > max_vocab:
            def _tok_score(t: str) -> float:
                d = df[t]
                idf_v = math.log((C - d + 0.5) / (d + 0.5) + 1.0)
                kind_boost = 0.45 if t.startswith("C:") else (1.4 if t.startswith(("E:", "S:", "P:", "X:")) else 1.0)
                return kind_boost * idf_v * math.log1p(total_tf[t])

            cand_tokens.sort(key=lambda t: (-_tok_score(t), t))
            cand_tokens = cand_tokens[:max_vocab]
        cand_tokens.sort()

        vocab = {t: i for i, t in enumerate(cand_tokens)}
        V = len(cand_tokens)
        avg_len = float(np.mean(cls_len)) + 1e-6

        postings: List[List[Tuple[int, float]]] = [[] for _ in range(V)]
        idf_arr = np.zeros(V, dtype=np.float32)
        for tid, t in enumerate(cand_tokens):
            d = df[t]
            idf_v = math.log((C - d + 0.5) / (d + 0.5) + 1.0)
            kind_w = 0.35 if t.startswith("C:") else (1.25 if t.startswith(("E:", "P:", "X:")) else 1.0)
            idf_arr[tid] = float(idf_v * kind_w)

        for c in range(C):
            len_norm = 1.0 - b + b * (cls_len[c] / avg_len)
            denom_base = k1 * len_norm
            for t, tf in cls_tok_cnt[c].items():
                tid = vocab.get(t)
                if tid is None:
                    continue
                # Sqrt-damped TF preserves informative frequency signal while capping bursts
                tf_sub = math.sqrt(float(tf))
                bm25_w = idf_arr[tid] * (tf_sub * (k1 + 1.0)) / (tf_sub + denom_base)
                postings[tid].append((c, bm25_w))

        nnz = sum(len(p) for p in postings)
        indptr = np.zeros(V + 1, dtype=np.int32)
        indices = np.zeros(nnz, dtype=np.int32)
        weights = np.zeros(nnz, dtype=np.float16)
        cursor = 0
        for tid, plist in enumerate(postings):
            indptr[tid] = cursor
            for c, w in plist:
                indices[cursor] = c
                weights[cursor] = np.float16(min(w, 65000.0))
                cursor += 1
        indptr[V] = cursor

        return cls(
            vocab=vocab,
            idf=idf_arr,
            indptr=indptr,
            indices=indices,
            weights=weights,
            num_classes=C,
            score_temp=score_temp,
        )

    def to_tensors(self) -> Dict[str, np.ndarray]:
        """Serialize into `.safetensors`-compatible NumPy tensors."""
        ordered = [None] * len(self.vocab)
        for tok, tid in self.vocab.items():
            ordered[tid] = tok
        joined = "\n".join(t for t in ordered if t is not None).encode("utf-8")
        compressed = zlib.compress(joined, level=6)
        vocab_bytes = np.frombuffer(compressed, dtype=np.uint8).copy()
        return {
            "bm25.vocab_zlib": np.ascontiguousarray(vocab_bytes),
            "bm25.idf": np.ascontiguousarray(self.idf.astype(np.float16)),
            "bm25.indptr": np.ascontiguousarray(self.indptr.astype(np.int32)),
            "bm25.indices": np.ascontiguousarray(self.indices.astype(np.int32)),
            "bm25.weights": np.ascontiguousarray(self.weights.astype(np.float16)),
        }

    @classmethod
    def from_tensors(
        cls,
        tensors: Mapping[str, np.ndarray],
        num_classes: int,
        score_temp: float = 4.0,
    ) -> "LexicalBM25Index | None":
        if "bm25.vocab_zlib" not in tensors or "bm25.indptr" not in tensors:
            return None
        raw_bytes = tensors["bm25.vocab_zlib"].astype(np.uint8).tobytes()
        text = zlib.decompress(raw_bytes).decode("utf-8")
        tokens = text.split("\n") if text else []
        vocab = {t: i for i, t in enumerate(tokens)}
        return cls(
            vocab=vocab,
            idf=tensors["bm25.idf"].astype(np.float32),
            indptr=tensors["bm25.indptr"].astype(np.int32),
            indices=tensors["bm25.indices"].astype(np.int32),
            weights=tensors["bm25.weights"].astype(np.float16),
            num_classes=int(num_classes),
            score_temp=float(score_temp),
        )

    def score_batch(self, texts: Sequence[str]) -> Tuple[np.ndarray, np.ndarray]:
        """Return `(probs, raw_scores)` of shape `(len(texts), num_classes)`.

        Uses per-query z-score calibration so short identifier queries and long error/comment
        queries share a consistent probability sharpness regardless of raw BM25 magnitude.
        """
        B = len(texts)
        C = self.num_classes
        scores = np.zeros((B, C), dtype=np.float32)
        vocab = self.vocab
        indptr = self.indptr
        indices = self.indices
        weights = self.weights

        for bi, txt in enumerate(texts):
            qtoks = set(code_tokenize(txt))
            row = scores[bi]
            for t in qtoks:
                tid = vocab.get(t)
                if tid is None:
                    continue
                s0 = int(indptr[tid])
                s1 = int(indptr[tid + 1])
                if s1 > s0:
                    row[indices[s0:s1]] += weights[s0:s1].astype(np.float32)

        row_max = np.max(scores, axis=1, keepdims=True)
        has_hit = (row_max > 1e-5).astype(np.float32)
        # Per-query z-score normalization handles both 1-token identifiers and 20-token comments
        if C >= 3:
            mean = np.mean(scores, axis=1, keepdims=True)
            std = np.std(scores, axis=1, keepdims=True)
            z = (scores - mean) / np.maximum(std, 1e-5)
            probs = _softmax(z, temp=0.45)
        else:
            probs = _softmax(scores, temp=self.score_temp)
        uniform = np.full((B, C), 1.0 / max(1, C), dtype=np.float32)
        probs = np.where(has_hit > 0.5, probs, uniform)
        return probs.astype(np.float32), scores
