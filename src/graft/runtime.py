"""Multi-adapter hot-swap runtime and optional FastAPI HTTP server for Graft.

Loads `.safetensors` specialist adapters into a bounded LRU cache, supports sub-millisecond
hot-swapping between adapters on one shared chopped trunk, and exposes `/query`, `/swap`,
`/adapters`, and `/health` when serving over HTTP.
"""
from __future__ import annotations

import json
import os
import time
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from safetensors import safe_open
from safetensors.numpy import load_file

from graft.chop import ChopSpec, get_chop_spec, load_chopped_trunk


@dataclass
class LoadedAdapter:
    adapter_id: str
    path: Path
    backbone: str
    classes: List[str]
    class_meta: Dict[str, Dict[str, Any]]
    estimated_prompt_tokens: int
    file_bytes: int
    lora: Dict[int, Tuple[np.ndarray, np.ndarray]]
    mu: np.ndarray
    W_ridge: np.ndarray
    proto: np.ndarray
    load_ms: float


@dataclass
class QueryResult:
    adapter_id: str
    verdict: str
    confidence: float
    top_k: List[Tuple[str, float]]
    latency_ms: float
    prompt_tokens_saved: int
    estimated_usd_saved: float
    meta: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "adapter_id": self.adapter_id,
            "verdict": self.verdict,
            "confidence": round(self.confidence, 4),
            "top_k": [{"label": lbl, "score": round(sc, 4)} for lbl, sc in self.top_k],
            "latency_ms": round(self.latency_ms, 3),
            "prompt_tokens_saved": self.prompt_tokens_saved,
            "estimated_usd_saved": round(self.estimated_usd_saved, 6),
            "meta": self.meta,
        }


def _softmax(x: np.ndarray) -> np.ndarray:
    shifted = x - np.max(x, axis=-1, keepdims=True)
    ex = np.exp(shifted)
    return ex / np.sum(ex, axis=-1, keepdims=True)


def _l2_normalize(x: np.ndarray, axis: int = -1, eps: float = 1e-8) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=axis, keepdims=True), eps)


class AdapterRuntime:
    """In-memory LRU multi-adapter hot-swap runtime sharing one chopped backbone trunk."""

    def __init__(
        self,
        backbone: str = "qwen3-0.6b",
        device: str = "numpy",
        max_cached: int = 256,
    ):
        self.spec: ChopSpec = get_chop_spec(backbone)
        self.device = device
        self.max_cached = max(1, max_cached)
        self.trunk = load_chopped_trunk(backbone=self.spec.alias, device=device)
        self._cache: "OrderedDict[str, LoadedAdapter]" = OrderedDict()
        self._paths: Dict[str, Path] = {}
        self.active_adapter_id: Optional[str] = None
        self.swap_count: int = 0
        self.query_count: int = 0

    def register_dir(self, directory: str | os.PathLike[str]) -> List[str]:
        """Discover and load all `.safetensors` specialists in a directory."""
        root = Path(directory)
        if not root.exists():
            raise FileNotFoundError(f"Adapter directory does not exist: {root}")
        loaded: List[str] = []
        for path in sorted(root.glob("*.safetensors")):
            aid = path.name
            if aid.endswith(".graft.safetensors"):
                aid = aid[: -len(".graft.safetensors")]
            else:
                aid = path.stem
            self.load_adapter(path, adapter_id=aid)
            loaded.append(aid)
        return loaded

    def load_adapter(
        self,
        adapter_path: str | os.PathLike[str],
        adapter_id: Optional[str] = None,
    ) -> LoadedAdapter:
        """Load a `.safetensors` specialist (plus optional `.manifest.json`) into the LRU cache."""
        t0 = time.perf_counter()
        path = Path(adapter_path).resolve()
        if not path.exists():
            raise FileNotFoundError(f"Adapter file does not exist: {path}")

        aid = adapter_id or path.stem.removesuffix(".graft")
        manifest_path = path.with_suffix(".manifest.json")
        manifest: Dict[str, Any] = {}
        if manifest_path.exists():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

        with safe_open(str(path), framework="numpy") as f:
            meta = f.metadata() or {}

        classes = manifest.get("classes")
        if not classes and "classes_json" in meta:
            classes = json.loads(meta["classes_json"])
        if not classes:
            raise ValueError(f"Adapter {path} is missing class labels in manifest or safetensors metadata")

        backbone = str(manifest.get("backbone") or meta.get("backbone") or self.spec.alias)
        if backbone != self.spec.alias:
            self.spec = get_chop_spec(backbone)
            self.trunk = load_chopped_trunk(backbone=backbone, device=self.device)

        tensors = load_file(str(path))
        lora: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
        for l_idx in self.spec.adapter_layers:
            ka = f"layer_{l_idx}.resid_A"
            kb = f"layer_{l_idx}.resid_B"
            if ka in tensors and kb in tensors:
                lora[l_idx] = (tensors[ka].astype(np.float32), tensors[kb].astype(np.float32))

        mu = tensors["head.mu"].astype(np.float32)[None, :]
        W_ridge = tensors["head.W_ridge"].astype(np.float32)
        proto = tensors["head.proto"].astype(np.float32)
        load_ms = (time.perf_counter() - t0) * 1000.0

        loaded = LoadedAdapter(
            adapter_id=aid,
            path=path,
            backbone=backbone,
            classes=list(classes),
            class_meta=dict(manifest.get("class_meta") or {}),
            estimated_prompt_tokens=int(manifest.get("estimated_prompt_tokens") or 962),
            file_bytes=path.stat().st_size,
            lora=lora,
            mu=mu,
            W_ridge=W_ridge,
            proto=proto,
            load_ms=load_ms,
        )
        self._paths[aid] = path
        self._cache[aid] = loaded
        self._cache.move_to_end(aid)
        while len(self._cache) > self.max_cached:
            self._cache.popitem(last=False)
        self.active_adapter_id = aid
        return loaded

    def swap(self, adapter_id: str) -> Tuple[LoadedAdapter, float]:
        """Hot-swap the active specialist adapter (reloads from disk if evicted from LRU)."""
        t0 = time.perf_counter()
        if adapter_id in self._cache:
            self._cache.move_to_end(adapter_id)
            adapter = self._cache[adapter_id]
        elif adapter_id in self._paths:
            adapter = self.load_adapter(self._paths[adapter_id], adapter_id=adapter_id)
        else:
            known = ", ".join(sorted(self._paths)) or "(none)"
            raise KeyError(f"Unknown adapter '{adapter_id}'. Registered: {known}")
        self.active_adapter_id = adapter_id
        self.swap_count += 1
        swap_ms = (time.perf_counter() - t0) * 1000.0
        return adapter, swap_ms

    def list_adapters(self) -> List[Dict[str, Any]]:
        out = []
        for aid, ad in self._cache.items():
            out.append({
                "adapter_id": aid,
                "path": str(ad.path),
                "backbone": ad.backbone,
                "num_classes": len(ad.classes),
                "file_mb": round(ad.file_bytes / (1024.0 * 1024.0), 3),
                "load_ms": round(ad.load_ms, 3),
                "active": aid == self.active_adapter_id,
            })
        return out

    def query(
        self,
        text: str,
        adapter_id: Optional[str] = None,
        *,
        top_k: int = 3,
        override_weights_from: Optional[str] = None,
    ) -> QueryResult:
        """Run single-query inference against the active or specified 3.5 MB specialist."""
        results = self.query_batch(
            [text],
            adapter_ids=[adapter_id] if adapter_id is not None else None,
            top_k=top_k,
            override_weights_from=override_weights_from,
        )
        return results[0]

    def query_batch(
        self,
        texts: Sequence[str],
        adapter_ids: Optional[Sequence[Optional[str]]] = None,
        *,
        top_k: int = 3,
        override_weights_from: Optional[str] = None,
    ) -> List[QueryResult]:
        """Segmented heterogeneous multi-adapter batch query.

        Every item in the batch can target a different compiled specialist on the same shared trunk.
        """
        if not texts:
            return []
        if adapter_ids is None:
            resolved_ids = [self.active_adapter_id] * len(texts)
        else:
            if len(adapter_ids) != len(texts):
                raise ValueError("adapter_ids must have the same length as texts")
            resolved_ids = [aid or self.active_adapter_id for aid in adapter_ids]

        results: List[Optional[QueryResult]] = [None] * len(texts)
        # Segment batch by adapter_id (supports heterogeneous multi-adapter serving)
        groups: Dict[str, List[int]] = {}
        for idx, aid in enumerate(resolved_ids):
            if aid is None:
                raise RuntimeError("No adapter loaded. Call load_adapter() first.")
            groups.setdefault(aid, []).append(idx)

        for aid, indices in groups.items():
            adapter, _ = self.swap(aid)
            weight_src = adapter
            if override_weights_from is not None:
                weight_src, _ = self.swap(override_weights_from)

            batch_texts = [texts[i] for i in indices]
            t0 = time.perf_counter()
            H = self.trunk.encode_texts(batch_texts, lora_adapters=weight_src.lora)
            Z = _l2_normalize(H - weight_src.mu, axis=-1)

            C = len(adapter.classes)
            W = weight_src.W_ridge
            P = weight_src.proto
            if W.shape[1] != C:
                if W.shape[1] > C:
                    W = W[:, :C]
                    P = P[:C, :]
                else:
                    W = np.pad(W, ((0, 0), (0, C - W.shape[1])))
                    P = np.pad(P, ((0, C - P.shape[0]), (0, 0)))

            logits = 0.70 * (Z @ W) * 6.0 + 0.30 * (Z @ P.T) * 6.0
            probs = _softmax(logits)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            per_item_ms = elapsed_ms / max(1, len(indices))

            k = min(max(1, top_k), C)
            for row_i, orig_idx in enumerate(indices):
                p_row = probs[row_i]
                order = np.argsort(-p_row)[:k]
                top_pairs = [(adapter.classes[int(j)], float(p_row[int(j)])) for j in order]
                best_label, best_conf = top_pairs[0]
                tokens_saved = adapter.estimated_prompt_tokens
                # At $4 / 1M frontier input tokens
                usd_saved = (tokens_saved / 1_000_000.0) * 4.0
                results[orig_idx] = QueryResult(
                    adapter_id=aid,
                    verdict=best_label,
                    confidence=best_conf,
                    top_k=top_pairs,
                    latency_ms=per_item_ms,
                    prompt_tokens_saved=tokens_saved,
                    estimated_usd_saved=usd_saved,
                    meta=adapter.class_meta.get(best_label, {}),
                )
            self.query_count += len(indices)

        return [r for r in results if r is not None]


def _make_request_models():
    from pydantic import BaseModel, Field  # type: ignore

    class QueryRequest(BaseModel):
        query: str = Field(..., min_length=1)
        adapter_id: Optional[str] = None
        top_k: int = Field(default=3, ge=1, le=20)

    class BatchQueryRequest(BaseModel):
        queries: List[str] = Field(..., min_length=1)
        adapter_ids: Optional[List[Optional[str]]] = None
        top_k: int = Field(default=3, ge=1, le=20)

    class SwapRequest(BaseModel):
        adapter_id: str = Field(..., min_length=1)

    return QueryRequest, BatchQueryRequest, SwapRequest


def create_app(
    adapters_dir: Optional[str | os.PathLike[str]] = None,
    *,
    backbone: str = "qwen3-0.6b",
    device: str = "numpy",
    runtime: Optional[AdapterRuntime] = None,
):
    """Build the FastAPI multi-adapter hot-swap HTTP server."""
    try:
        from fastapi import Body, FastAPI, HTTPException  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "HTTP server requires optional server extras: `pip install 'graft-ml[server]'`"
        ) from exc

    rt = runtime or AdapterRuntime(backbone=backbone, device=device)
    if adapters_dir is not None:
        rt.register_dir(adapters_dir)

    app = FastAPI(
        title="Graft Specialist Server",
        version="0.1.0",
        description="Multi-adapter 3.5 MB neural specialist hot-swap inference server.",
    )

    @app.get("/health")
    def health() -> Dict[str, Any]:
        return {
            "status": "ok",
            "backbone": rt.spec.alias,
            "layer_ratio": rt.spec.layer_ratio,
            "backend": rt.trunk.backend,
            "adapters_loaded": len(rt._cache),
            "active_adapter": rt.active_adapter_id,
            "swap_count": rt.swap_count,
            "query_count": rt.query_count,
        }

    @app.get("/adapters")
    def list_adapters() -> Dict[str, Any]:
        return {"adapters": rt.list_adapters()}

    @app.post("/swap")
    def swap_adapter(payload: Dict[str, Any] = Body(...)) -> Dict[str, Any]:
        adapter_id = str(payload.get("adapter_id") or "").strip()
        if not adapter_id:
            raise HTTPException(status_code=422, detail="adapter_id is required")
        try:
            adapter, swap_ms = rt.swap(adapter_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return {
            "status": "swapped",
            "adapter_id": adapter.adapter_id,
            "swap_ms": round(swap_ms, 4),
            "num_classes": len(adapter.classes),
            "file_mb": round(adapter.file_bytes / (1024.0 * 1024.0), 3),
        }

    @app.post("/query")
    def query_one(payload: Dict[str, Any] = Body(...)) -> Dict[str, Any]:
        query = str(payload.get("query") or "").strip()
        if not query:
            raise HTTPException(status_code=422, detail="query is required")
        adapter_id = payload.get("adapter_id")
        top_k = int(payload.get("top_k", 3))
        try:
            res = rt.query(query, adapter_id=adapter_id, top_k=top_k)
        except (KeyError, RuntimeError) as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return res.to_dict()

    @app.post("/query/batch")
    def query_many(payload: Dict[str, Any] = Body(...)) -> Dict[str, Any]:
        queries = payload.get("queries")
        if not isinstance(queries, list) or not queries:
            raise HTTPException(status_code=422, detail="queries must be a non-empty list")
        adapter_ids = payload.get("adapter_ids")
        top_k = int(payload.get("top_k", 3))
        try:
            res = rt.query_batch([str(q) for q in queries], adapter_ids=adapter_ids, top_k=top_k)
        except (KeyError, RuntimeError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"results": [r.to_dict() for r in res]}

    return app
