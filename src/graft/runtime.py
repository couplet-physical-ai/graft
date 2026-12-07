"""Multi-adapter hot-swap runtime and optional FastAPI HTTP server for Graft.

Loads `.safetensors` specialist adapters into a bounded LRU cache, supports sub-millisecond
hot-swapping between adapters on one shared chopped trunk, and exposes `/query`, `/swap`,
`/adapters`, and `/health` when serving over HTTP.
"""
from __future__ import annotations

import json
import os
import re
import time
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from safetensors import safe_open
from safetensors.numpy import load_file

from graft.chop import DEFAULT_BACKBONE, ChopSpec, get_chop_spec, load_chopped_trunk
from graft.fullsource import FullSourceWindowIndex
from graft.lexical import LexicalBM25Index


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
    adapter_kind: str = "flashlora_ridge"
    apply_svd_lora: bool = True
    whiten: Optional[np.ndarray] = None
    class_prior: Optional[np.ndarray] = None
    prior_tau: float = 0.0
    knn_embeddings: Optional[np.ndarray] = None
    knn_labels: Optional[np.ndarray] = None
    knn_texts: Optional[List[str]] = None
    bm25: Optional[LexicalBM25Index] = None
    fswin: Optional[FullSourceWindowIndex] = None
    fusion_weights: Optional[Dict[str, float]] = None
    escalate_threshold: float = 0.50
    # Tier-2 LoRA-trained specialist fields (optional)
    lora_model: Any = None
    lora_tokenizer: Any = None
    lora_head: Optional[Dict[str, np.ndarray]] = None
    reranker_dir: Optional[Path] = None
    reranker_model_id: Optional[str] = None
    reranker_top_k: int = 8
    reranker_state: Any = None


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
    escalate: bool = False
    escalate_threshold: float = 0.50
    reranked: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "adapter_id": self.adapter_id,
            "verdict": self.verdict,
            "confidence": round(self.confidence, 4),
            "escalate": bool(self.escalate),
            "escalate_threshold": round(self.escalate_threshold, 4),
            "reranked": bool(self.reranked),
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


def build_rerank_inputs(
    adapter: "LoadedAdapter",
    batch_texts: Sequence[str],
    probs: np.ndarray,
    sims: Optional[np.ndarray] = None,
    *,
    exclude_literals: Optional[Sequence[Optional[str]]] = None,
    forced_gold: Optional[Sequence[Optional[int]]] = None,
) -> Tuple[List[List[int]], List[Dict[int, str]]]:
    """Build top-10 candidate lists + per-candidate evidence strings for the listwise reranker.

    Shared by `graft query --rerank` and per-repo reranker fine-tuning (`graft compile --train`) so the
    training prompts are byte-identical in format to inference prompts. `exclude_literals` drops any
    evidence containing the query literal (leave-one-out); `forced_gold` injects the gold class into the
    candidate list during training only.
    """
    C = len(adapter.classes)
    K = min(10, C)
    cand_lists: List[List[int]] = []
    ev_per_query: List[Dict[int, str]] = []

    # Precompute per-class kNN doc index lists if dense support texts are stored
    cls_doc_idxs: Optional[Dict[int, np.ndarray]] = None
    if sims is not None and adapter.knn_labels is not None and adapter.knn_texts is not None:
        cls_doc_idxs = {c: np.where(adapter.knn_labels == c)[0] for c in range(C)}

    for qi, qtxt in enumerate(batch_texts):
        cands = [int(c) for c in np.argsort(-probs[qi])[:K]]
        if forced_gold is not None and forced_gold[qi] is not None and int(forced_gold[qi]) not in cands:
            cands[-1] = int(forced_gold[qi])
        cand_lists.append(cands)
        excl = exclude_literals[qi] if exclude_literals is not None else None
        fs_evs = (
            adapter.fswin.retrieve_evidence(qtxt, cands, exclude_literal=excl, max_snippets=1, max_siblings=2)
            if adapter.fswin is not None
            else {}
        )
        ev_map: Dict[int, str] = {}
        for c in cands:
            parts: List[str] = []
            fe = fs_evs.get(c, {})
            if fe.get("siblings"):
                parts.append("sib:" + ",".join(fe["siblings"][:2]))
            if fe.get("snippets") and fe.get("win_score", 0.0) >= 2.5:
                parts.append(f"src({fe['win_score']:.0f}){fe['snippets'][0][:135]}")

            top_sim = 0.0
            if cls_doc_idxs is not None and sims is not None and adapter.knn_texts is not None:
                idxs = cls_doc_idxs[c]
                if len(idxs) > 0:
                    sc_c = sims[qi, idxs]
                    tk = min(2, len(idxs))
                    top_local = np.argpartition(-sc_c, tk - 1)[:tk]
                    top_local = top_local[np.argsort(-sc_c[top_local])]
                    for li in top_local:
                        sv = float(sc_c[li])
                        if top_sim == 0.0:
                            top_sim = sv
                        di = int(idxs[li])
                        if di < len(adapter.knn_texts):
                            kt = adapter.knn_texts[di]
                            if excl and excl.lower() in kt.lower():
                                continue
                            parts.append(kt[:95])
            elif adapter.class_meta:
                cm = adapter.class_meta.get(adapter.classes[c]) or {}
                syms = cm.get("symbols") or []
                if syms:
                    parts.append("syms:" + ",".join(str(s) for s in syms[:5]))

            ev_map[c] = (
                f"(sim={top_sim:.2f}) "
                + (" | ".join(parts) if parts else "(no close evidence)")
            )
        ev_per_query.append(ev_map)
    return cand_lists, ev_per_query


class AdapterRuntime:
    """In-memory LRU multi-adapter hot-swap runtime sharing one chopped backbone trunk."""

    def __init__(
        self,
        backbone: str = DEFAULT_BACKBONE,
        device: str = "auto",
        max_cached: int = 256,
        use_cuda_graph: Optional[bool] = None,
    ):
        self.spec: ChopSpec = get_chop_spec(backbone)
        self.device = device
        self.use_cuda_graph = use_cuda_graph
        self.max_cached = max(1, max_cached)
        self.trunk = load_chopped_trunk(backbone=self.spec.alias, device=device, use_cuda_graph=use_cuda_graph)
        self._cache: "OrderedDict[str, LoadedAdapter]" = OrderedDict()
        self._paths: Dict[str, Path] = {}
        self.active_adapter_id: Optional[str] = None
        self.swap_count: int = 0
        self.query_count: int = 0
        self._general_reranker: Any = None
        self._general_reranker_key: Optional[Tuple[str, str]] = None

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

        adapter_kind = str(manifest.get("adapter_kind") or meta.get("adapter_kind") or "flashlora_ridge")
        backbone = str(manifest.get("backbone") or meta.get("backbone") or self.spec.alias)
        if adapter_kind != "lora_trained" and backbone != self.spec.alias:
            self.spec = get_chop_spec(backbone)
            self.trunk = load_chopped_trunk(backbone=backbone, device=self.device, use_cuda_graph=self.use_cuda_graph)

        tensors = load_file(str(path))
        C = len(classes)
        bm25 = LexicalBM25Index.from_tensors(tensors, num_classes=C)
        fswin = FullSourceWindowIndex.from_tensors(tensors, num_classes=C)
        class_prior = tensors["head.class_prior"].astype(np.float32) if "head.class_prior" in tensors else None
        prior_tau = float(manifest.get("prior_tau", 0.0))
        escalate_threshold = float(manifest.get("escalate_threshold", 0.50))

        if adapter_kind == "lora_trained":
            lora_dir = path.parent / str(manifest.get("lora_adapter_dir", f"{aid}.lora"))
            lora_head = {
                "proj_w": tensors["lora_head.proj_w"].astype(np.float32),
                "proj_b": tensors["lora_head.proj_b"].astype(np.float32),
                "ln_w": tensors["lora_head.ln_w"].astype(np.float32),
                "ln_b": tensors["lora_head.ln_b"].astype(np.float32),
                "W_cls": tensors["lora_head.W_cls"].astype(np.float32),
                "log_scale": tensors["lora_head.log_scale"].astype(np.float32),
            }
            if "lora_head.W_file" in tensors and "lora_head.file_to_cls" in tensors:
                lora_head["W_file"] = tensors["lora_head.W_file"].astype(np.float32)
                lora_head["log_scale_f"] = tensors["lora_head.log_scale_f"].astype(np.float32)
                lora_head["file_to_cls"] = tensors["lora_head.file_to_cls"].astype(np.int64)
            lora_model, lora_tok = self._load_peft_biencoder(backbone, lora_dir)
            rr_name = manifest.get("reranker_dir")
            rr_dir = (path.parent / str(rr_name)) if rr_name else None
            if rr_dir is not None and not rr_dir.exists():
                rr_dir = None
            load_ms = (time.perf_counter() - t0) * 1000.0
            loaded = LoadedAdapter(
                adapter_id=aid,
                path=path,
                backbone=backbone,
                classes=list(classes),
                class_meta=dict(manifest.get("class_meta") or {}),
                estimated_prompt_tokens=int(manifest.get("estimated_prompt_tokens") or 962),
                file_bytes=int(manifest.get("total_artifact_bytes") or path.stat().st_size),
                lora={},
                mu=np.zeros((1, 1), dtype=np.float32),
                W_ridge=np.zeros((1, C), dtype=np.float32),
                proto=np.zeros((C, 1), dtype=np.float32),
                load_ms=load_ms,
                adapter_kind="lora_trained",
                apply_svd_lora=False,
                class_prior=class_prior,
                prior_tau=prior_tau,
                bm25=bm25,
                fswin=fswin,
                escalate_threshold=escalate_threshold,
                fusion_weights={"lora": 1.0 - float(manifest.get("lexical_weight", 0.15)), "bm25": float(manifest.get("lexical_weight", 0.15))},
                lora_model=lora_model,
                lora_tokenizer=lora_tok,
                lora_head=lora_head,
                reranker_dir=rr_dir,
                reranker_model_id=manifest.get("reranker_model"),
                reranker_top_k=int(manifest.get("reranker_top_k", 8)),
            )
        else:
            lora: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
            for l_idx in self.spec.adapter_layers:
                ka = f"layer_{l_idx}.resid_A"
                kb = f"layer_{l_idx}.resid_B"
                if ka in tensors and kb in tensors:
                    lora[l_idx] = (tensors[ka].astype(np.float32), tensors[kb].astype(np.float32))

            # Preserve exact 0.1.0 semantics: old adapters had no apply_svd_lora field and always applied it
            apply_svd_lora = bool(manifest.get("apply_svd_lora", True))
            mu = tensors["head.mu"].astype(np.float32)[None, :]
            W_ridge = tensors["head.W_ridge"].astype(np.float32)
            proto = tensors["head.proto"].astype(np.float32)
            whiten = tensors["head.whiten"].astype(np.float32) if "head.whiten" in tensors else None
            if "knn.embeddings_i8" in tensors and "knn.scales" in tensors:
                knn_emb = (
                    tensors["knn.embeddings_i8"].astype(np.float32)
                    * (tensors["knn.scales"].astype(np.float32)[:, None] / 127.0)
                )
            elif "knn.embeddings" in tensors:
                knn_emb = tensors["knn.embeddings"].astype(np.float32)
            else:
                knn_emb = None
            knn_lbl = tensors["knn.labels"].astype(np.int64) if "knn.labels" in tensors else None
            knn_texts: Optional[List[str]] = None
            if "knn.texts_zlib" in tensors:
                import zlib
                raw_kt = zlib.decompress(tensors["knn.texts_zlib"].astype(np.uint8).tobytes()).decode("utf-8")
                knn_texts = raw_kt.split("\n") if raw_kt else []
            fusion_weights = manifest.get("fusion_weights")
            rr_name_t1 = manifest.get("reranker_dir")
            rr_dir_t1 = (path.parent / str(rr_name_t1)) if rr_name_t1 else None
            if rr_dir_t1 is not None and not (rr_dir_t1 / "adapter_config.json").exists():
                rr_dir_t1 = None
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
                adapter_kind="flashlora_ridge",
                apply_svd_lora=apply_svd_lora,
                whiten=whiten,
                class_prior=class_prior,
                prior_tau=prior_tau,
                knn_embeddings=knn_emb,
                knn_labels=knn_lbl,
                knn_texts=knn_texts,
                bm25=bm25,
                fswin=fswin,
                fusion_weights=dict(fusion_weights) if isinstance(fusion_weights, dict) else None,
                escalate_threshold=escalate_threshold,
                reranker_dir=rr_dir_t1,
            )
        self._paths[aid] = path
        self._cache[aid] = loaded
        self._cache.move_to_end(aid)
        while len(self._cache) > self.max_cached:
            self._cache.popitem(last=False)
        self.active_adapter_id = aid
        return loaded

    def _load_peft_biencoder(self, backbone: str, lora_dir: Path):
        try:
            import torch  # type: ignore
            from peft import PeftModel  # type: ignore
            from transformers import AutoModel, AutoTokenizer  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "Loading a `--train` LoRA adapter requires `pip install 'graft-ml[train]'` (torch, transformers, peft)."
            ) from exc

        spec = get_chop_spec(backbone)
        if self.device == "auto":
            if torch.cuda.is_available():
                dev = "cuda"
            elif getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
                dev = "mps"
            else:
                dev = "cpu"
        else:
            dev = "cpu" if self.device in ("numpy", "cpu-fast") else self.device
        dtype = torch.bfloat16 if dev == "cuda" else (torch.float16 if dev == "mps" else torch.float32)
        tok = AutoTokenizer.from_pretrained(spec.model_id, padding_side="left")
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        base = AutoModel.from_pretrained(spec.model_id, dtype=dtype)
        merged = PeftModel.from_pretrained(base, str(lora_dir)).merge_and_unload().to(dev).eval()
        return merged, tok

    def _score_lora_trained(self, adapter: LoadedAdapter, batch_texts: List[str]) -> np.ndarray:
        import torch  # type: ignore
        import torch.nn.functional as F  # type: ignore

        model = adapter.lora_model
        tok = adapter.lora_tokenizer
        head = adapter.lora_head
        assert head is not None
        dev = next(model.parameters()).device
        dtype = next(model.parameters()).dtype
        C = len(adapter.classes)

        proj_w = torch.as_tensor(head["proj_w"], device=dev, dtype=torch.float32)
        proj_b = torch.as_tensor(head["proj_b"], device=dev, dtype=torch.float32)
        ln_w = torch.as_tensor(head["ln_w"], device=dev, dtype=torch.float32)
        ln_b = torch.as_tensor(head["ln_b"], device=dev, dtype=torch.float32)
        w_cls = F.normalize(torch.as_tensor(head["W_cls"], device=dev, dtype=torch.float32), p=2, dim=-1)
        scale = float(np.exp(float(head["log_scale"][0])))

        has_file_head = "W_file" in head and "file_to_cls" in head
        if has_file_head:
            w_file = F.normalize(torch.as_tensor(head["W_file"], device=dev, dtype=torch.float32), p=2, dim=-1)
            scale_f = float(np.exp(float(head["log_scale_f"][0])))
            f2c = head["file_to_cls"]

        # Keep raw query texts unmodified to match the raw training support views
        enc_texts = [q.strip() for q in batch_texts]

        probs_chunks: List[np.ndarray] = []
        with torch.inference_mode():
            for i in range(0, len(enc_texts), 64):
                enc = tok(enc_texts[i : i + 64], padding=True, truncation=True, max_length=64, return_tensors="pt").to(dev)
                with torch.amp.autocast("cuda", dtype=dtype, enabled=(dev.type == "cuda")):
                    h = model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], use_cache=False).last_hidden_state
                mask = enc["attention_mask"]
                last_h = h[:, -1, :]
                mf = mask.unsqueeze(-1).to(h.dtype)
                mean_h = (h * mf).sum(dim=1) / mf.sum(dim=1).clamp(min=1.0)
                feat = torch.cat([last_h, mean_h], dim=-1).float()
                x = F.linear(feat, proj_w, proj_b)
                x = F.layer_norm(x, (proj_w.shape[0],), ln_w, ln_b)
                z = F.normalize(x, p=2, dim=-1)
                p_c = F.softmax(scale * (z @ w_cls.T), dim=-1).cpu().numpy()
                if has_file_head:
                    p_f = F.softmax(scale_f * (z @ w_file.T), dim=-1).cpu().numpy()
                    p_fc = np.zeros_like(p_c)
                    for r_i in range(p_c.shape[0]):
                        np.add.at(p_fc[r_i], f2c, p_f[r_i])
                    p_c = 0.65 * p_c + 0.35 * p_fc
                probs_chunks.append(p_c)

        probs = np.concatenate(probs_chunks, axis=0).astype(np.float64)
        if adapter.bm25 is not None:
            p_bm25, _ = adapter.bm25.score_batch(batch_texts)
            fw = adapter.fusion_weights or {"lora": 0.85, "bm25": 0.15}
            w_l = float(fw.get("lora", 0.85))
            w_b = float(fw.get("bm25", 0.15))
            probs = w_l * probs + w_b * p_bm25.astype(np.float64)
        # Note: Menon Logit Adjustment was already applied during training; do NOT double-debias!
        return probs.astype(np.float32)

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

    def _get_general_reranker(
        self,
        *,
        reranker_path: Optional[str | Path] = None,
        quant: str = "none",
        reranker_model: Optional[str] = None,
    ):
        from graft.reranker import ListwiseCodeReranker, ensure_general_reranker

        # Fail fast (before a multi-hundred-MB download) when the LLM extras are missing
        import importlib.util

        missing = [m for m in ("torch", "transformers", "peft") if importlib.util.find_spec(m) is None]
        if missing:
            raise RuntimeError(
                f"`--rerank` needs {', '.join(missing)}: `pip install 'graft-ml[train]'`. Run `graft doctor` to check."
            )
        resolved_dir = ensure_general_reranker(adapter_path=reranker_path, variant=reranker_model)
        key = (str(resolved_dir), str(quant))
        if self._general_reranker is None or self._general_reranker_key != key:
            self._general_reranker = ListwiseCodeReranker(
                resolved_dir,
                device=self.device,
                quant=quant,
            )
            self._general_reranker_key = key
        return self._general_reranker

    def _apply_general_listwise_reranker(
        self,
        adapter: LoadedAdapter,
        batch_texts: List[str],
        probs: np.ndarray,
        *,
        sims: Optional[np.ndarray] = None,
        reranker_path: Optional[str | Path] = None,
        quant: str = "none",
        tta_perms: int = 1,
        blend_weight: float = 0.50,
        reranker_model: Optional[str] = None,
    ) -> np.ndarray:
        reranker = self._get_general_reranker(reranker_path=reranker_path, quant=quant, reranker_model=reranker_model)
        C = len(adapter.classes)
        cand_lists, ev_per_query = build_rerank_inputs(adapter, batch_texts, probs, sims)

        p_rr = reranker.score_candidates(
            batch_texts,
            cand_lists,
            adapter.classes,
            ev_per_query,
            num_classes=C,
            tta_perms=tta_perms,
        )
        blended = (1.0 - blend_weight) * probs.astype(np.float64) + blend_weight * p_rr.astype(np.float64)
        blended /= np.maximum(blended.sum(axis=1, keepdims=True), 1e-12)
        return blended.astype(np.float32)

    def _stage1_hybrid(self, adapter: "LoadedAdapter", weight_src: "LoadedAdapter", batch_texts: List[str]):
        """Tier-1 zero-backprop 4-way hybrid scoring. Returns `(probs, knn_sims_or_None)`."""
        C = len(adapter.classes)
        sims_out: Optional[np.ndarray] = None
        # Mirror scanner identifier humanization for single-identifier queries (e.g., `pgstat_update_dbstats`)
        enc_texts = []
        for q in batch_texts:
            qs = q.strip()
            if " " not in qs and ("_" in qs or any(ch.isupper() for ch in qs[1:])):
                sp = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", qs)
                sp = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1 \2", sp).replace("_", " ").lower().strip()
                enc_texts.append(f"{qs} {sp}" if sp and sp != qs.lower() else qs)
            else:
                enc_texts.append(qs)
        active_lora = weight_src.lora if weight_src.apply_svd_lora else None
        H = self.trunk.encode_texts(enc_texts, lora_adapters=active_lora)
        X = H - weight_src.mu
        if weight_src.whiten is not None:
            X = X @ weight_src.whiten
        Z = _l2_normalize(X, axis=-1)

        W = weight_src.W_ridge
        P = weight_src.proto
        if W.shape[1] != C:
            if W.shape[1] > C:
                W = W[:, :C]
                P = P[:C, :]
            else:
                W = np.pad(W, ((0, 0), (0, C - W.shape[1])))
                P = np.pad(P, ((0, C - P.shape[0]), (0, 0)))

        # Calibrated Ridge + prototype logits (robust to large N where Ridge outputs shrink to ~0.1)
        r_raw = Z @ W
        p_raw = Z @ P.T
        if C >= 3:
            r_z = (r_raw - r_raw.mean(axis=1, keepdims=True)) / np.maximum(r_raw.std(axis=1, keepdims=True), 1e-5)
            p_z = (p_raw - p_raw.mean(axis=1, keepdims=True)) / np.maximum(p_raw.std(axis=1, keepdims=True), 1e-5)
            logits = 0.70 * r_z * 1.4 + 0.30 * p_z * 1.4
        else:
            logits = 0.70 * r_raw * 6.0 + 0.30 * p_raw * 6.0
        p_ridge = _softmax(logits)

        has_knn = (
            weight_src.knn_embeddings is not None
            and weight_src.knn_labels is not None
            and weight_src.knn_embeddings.shape[0] > 0
            and weight_src is adapter
        )
        has_bm25 = weight_src.bm25 is not None and weight_src is adapter
        has_fswin = weight_src.fswin is not None and weight_src is adapter

        p_knn = None
        if has_knn:
            sims = Z @ weight_src.knn_embeddings.T  # type: ignore[union-attr]
            sims_out = sims
            k_nn = min(50, sims.shape[1])
            top_idx = np.argpartition(-sims, k_nn - 1, axis=1)[:, :k_nn]
            p_knn = np.zeros((Z.shape[0], C), dtype=np.float32)
            for r_i in range(Z.shape[0]):
                s_v = sims[r_i, top_idx[r_i]]
                w_v = _softmax(s_v / 0.06)
                lbls_i = weight_src.knn_labels[top_idx[r_i]]  # type: ignore[index]
                np.add.at(p_knn[r_i], lbls_i[lbls_i < C], w_v[lbls_i < C])

        p_bm25 = None
        if has_bm25:
            p_bm25, _ = weight_src.bm25.score_batch(batch_texts)  # type: ignore[union-attr]

        p_fswin = None
        has_fs_hit = None
        if has_fswin:
            p_fswin, has_fs_hit = weight_src.fswin.score_batch(batch_texts)  # type: ignore[union-attr]

        # Combine available branches with DEV-tuned fusion weights (normalized over active branches)
        fw = weight_src.fusion_weights or {"ridge": 0.04, "knn": 0.45, "bm25": 0.18, "fullsource": 0.52}
        w_r = float(fw.get("ridge", 0.04))
        w_k = float(fw.get("knn", 0.45)) if p_knn is not None else 0.0
        w_b = float(fw.get("bm25", 0.18)) if p_bm25 is not None else 0.0
        w_f = float(fw.get("fullsource", 0.52)) if p_fswin is not None else 0.0

        w_base_sum = max(w_r + w_k + w_b, 1e-8)
        p_base = (w_r / w_base_sum) * p_ridge
        if p_knn is not None:
            p_base = p_base + (w_k / w_base_sum) * p_knn
        if p_bm25 is not None:
            p_base = p_base + (w_b / w_base_sum) * p_bm25

        if p_fswin is not None and has_fs_hit is not None and w_f > 0.0:
            w_tot = w_base_sum + w_f
            p_comb = (w_base_sum / w_tot) * p_base + (w_f / w_tot) * p_fswin
            probs = np.where(has_fs_hit[:, None] > 0.5, p_comb, p_base)
        else:
            probs = p_base

        # Menon post-hoc prior debiasing when class distribution is imbalanced
        if (
            weight_src.class_prior is not None
            and weight_src.prior_tau > 0.0
            and len(weight_src.class_prior) == C
            and weight_src is adapter
        ):
            pi = np.maximum(weight_src.class_prior.astype(np.float64), 1e-6)
            if float(pi.max() / pi.min()) > 1.5:
                probs = probs / (pi[None, :] ** weight_src.prior_tau)
                probs = probs / np.maximum(probs.sum(axis=1, keepdims=True), 1e-12)
        return probs, sims_out

    def query(
        self,
        text: str,
        adapter_id: Optional[str] = None,
        *,
        top_k: int = 3,
        override_weights_from: Optional[str] = None,
        rerank: bool = False,
        reranker_path: Optional[str | Path] = None,
        quant: str = "none",
        tta_perms: int = 1,
        escalate_threshold: Optional[float] = None,
        reranker_model: Optional[str] = None,
    ) -> QueryResult:
        """Run single-query inference against the active or specified specialist."""
        results = self.query_batch(
            [text],
            adapter_ids=[adapter_id] if adapter_id is not None else None,
            top_k=top_k,
            override_weights_from=override_weights_from,
            rerank=rerank,
            reranker_path=reranker_path,
            quant=quant,
            tta_perms=tta_perms,
            escalate_threshold=escalate_threshold,
            reranker_model=reranker_model,
        )
        return results[0]

    def query_batch(
        self,
        texts: Sequence[str],
        adapter_ids: Optional[Sequence[Optional[str]]] = None,
        *,
        top_k: int = 3,
        override_weights_from: Optional[str] = None,
        rerank: bool = False,
        reranker_path: Optional[str | Path] = None,
        quant: str = "none",
        tta_perms: int = 1,
        escalate_threshold: Optional[float] = None,
        reranker_model: Optional[str] = None,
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
            C = len(adapter.classes)
            sims_for_rr: Optional[np.ndarray] = None
            did_rerank = False

            if weight_src.adapter_kind == "lora_trained" and weight_src is adapter:
                probs = self._score_lora_trained(adapter, batch_texts)
                if adapter.fswin is not None:
                    p_fs, has_fs = adapter.fswin.score_batch(batch_texts)
                    p_fs64 = p_fs.astype(np.float64)
                    probs = np.where(
                        has_fs[:, None] > 0.5,
                        0.72 * probs.astype(np.float64) + 0.28 * p_fs64,
                        probs.astype(np.float64),
                    )
                    probs = (probs / np.maximum(probs.sum(axis=1, keepdims=True), 1e-12)).astype(np.float32)
            else:
                probs, sims_for_rr = self._stage1_hybrid(adapter, weight_src, batch_texts)

            # Adapters compiled with `graft compile --train` carry a per-repo reranker and rerank by default
            use_rr = bool(rerank) or (
                adapter.reranker_dir is not None and (adapter.reranker_dir / "adapter_config.json").exists()
            )
            if use_rr and weight_src is adapter and C >= 2:
                probs = self._apply_general_listwise_reranker(
                    adapter,
                    batch_texts,
                    probs,
                    sims=sims_for_rr,
                    reranker_path=reranker_path or adapter.reranker_dir,
                    quant=quant,
                    tta_perms=tta_perms,
                    reranker_model=reranker_model,
                )
                did_rerank = True

            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            per_item_ms = elapsed_ms / max(1, len(indices))

            eff_thresh = float(
                escalate_threshold if escalate_threshold is not None else adapter.escalate_threshold
            )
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
                    escalate=bool(best_conf < eff_thresh),
                    escalate_threshold=eff_thresh,
                    reranked=did_rerank,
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
    backbone: str = DEFAULT_BACKBONE,
    device: str = "auto",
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
