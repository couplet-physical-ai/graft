"""Optional Tier-2 LoRA contrastive bi-encoder training and cross-encoder reranking for Graft.

Only imported when the user explicitly requests `graft compile --train` (or `--tier 2`) or
`--rerank` (requires `torch`, `transformers`, and `peft`). Keeps the default zero-backprop
`graft compile` path 100% free of gradient descent and `peft` dependencies.
"""
from __future__ import annotations

import json
import math
import random
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from safetensors.numpy import save_file

from graft.chop import ChopSpec, get_chop_spec
from graft.fullsource import FullSourceWindowIndex
from graft.lexical import LexicalBM25Index


@dataclass
class TrainConfig:
    epochs: int = 3
    rank: int = 32
    lr: float = 3e-4
    head_lr: float = 4e-3
    batch_size: int = 96
    max_length: int = 64
    proj_dim: int = 512
    tau_la: float = 0.55
    margin: float = 0.05
    seed: int = 42
    train_reranker: bool = False
    reranker_model: str = "Qwen/Qwen2.5-Coder-7B-Instruct"
    reranker_init_adapter: Optional[str] = None
    reranker_top_k: int = 10
    reranker_max_train: int = 2400
    reranker_epochs: int = 1
    reranker_lr: float = 6e-5
    reranker_quant: str = "none"


def _resolve_torch_device(device: str) -> str:
    import torch  # type: ignore

    if device != "auto":
        return device
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _pool_hidden(h, mask, pool: str, *, left_padded: bool = True):
    import torch  # type: ignore

    if left_padded:
        last_h = h[:, -1, :]
    else:
        lengths = mask.sum(dim=1) - 1
        last_h = h[torch.arange(h.shape[0], device=h.device), lengths]
    mf = mask.unsqueeze(-1).to(h.dtype)
    mean_h = (h * mf).sum(dim=1) / mf.sum(dim=1).clamp(min=1.0)
    if pool == "dual":
        return torch.cat([last_h, mean_h], dim=-1)
    if pool == "last":
        return last_h
    if pool == "mean":
        return mean_h
    return 0.55 * last_h + 0.45 * mean_h


class _BucketBatchSampler:
    def __init__(self, lengths: Sequence[int], batch_size: int, seed: int = 42):
        self.lengths = list(lengths)
        self.batch_size = max(1, int(batch_size))
        self.seed = seed
        self.epoch = 0

    def set_epoch(self, ep: int) -> None:
        self.epoch = ep

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch * 997)
        indices = list(range(len(self.lengths)))
        rng.shuffle(indices)
        # Sort inside mega-batches of 20*batch_size to minimize padding waste while keeping stochasticity
        mega = self.batch_size * 20
        batches: List[List[int]] = []
        for i in range(0, len(indices), mega):
            chunk = indices[i : i + mega]
            chunk.sort(key=lambda idx: self.lengths[idx])
            for j in range(0, len(chunk), self.batch_size):
                batches.append(chunk[j : j + self.batch_size])
        rng.shuffle(batches)
        yield from batches

    def __len__(self) -> int:
        return (len(self.lengths) + self.batch_size - 1) // self.batch_size


def train_lora_specialist(
    name: str,
    classes: Sequence[str],
    support: Sequence[Mapping[str, str]],
    out_path: str | Path,
    *,
    backbone: str = "qwen3-embedding-0.6b",
    device: str = "auto",
    config: Optional[TrainConfig] = None,
    class_meta: Optional[Dict[str, Dict[str, Any]]] = None,
    scan_stats: Optional[Dict[str, Any]] = None,
    repo_root: Optional[Path] = None,
    prior_tau: float = 0.15,
    use_lexical: bool = True,
    use_fullsource: bool = True,
) -> Dict[str, Any]:
    """Run Tier-2 dual-pool cosine-margin Menon Logit-Adjusted LoRA fine-tuning.

    Saves:
      - `<out_path>` (`.safetensors` containing projection head, class weights, BM25 index, class prior)
      - `<out_stem>.lora/` (PEFT LoRA adapter directory)
      - optional `<out_stem>.reranker/` (PEFT LoRA cross-encoder adapter if `config.train_reranker=True`)
      - `<out_path>.manifest.json`
    """
    try:
        import torch  # type: ignore
        import torch.nn as nn  # type: ignore
        import torch.nn.functional as F  # type: ignore
        from peft import LoraConfig, get_peft_model  # type: ignore
        from transformers import AutoModel, AutoTokenizer  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "`graft compile --train` requires optional training extras: "
            "`pip install 'graft-ml[train]'` (torch, transformers, peft)."
        ) from exc

    cfg = config or TrainConfig()
    spec: ChopSpec = get_chop_spec(backbone)
    dev_str = _resolve_torch_device(device)
    torch_dev = torch.device(dev_str)
    amp_dtype = torch.bfloat16 if dev_str == "cuda" else (torch.float16 if dev_str == "mps" else torch.float32)

    t0 = time.perf_counter()
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    random.seed(cfg.seed)

    cls_list = list(classes)
    C = len(cls_list)
    if C < 2:
        raise ValueError(f"Need at least 2 classes, got {C}")
    cls_to_idx = {c: i for i, c in enumerate(cls_list)}
    sup_texts = [str(it["query"]) for it in support]
    sup_labels = np.array([cls_to_idx[str(it["label"])] for it in support], dtype=np.int64)
    N = len(sup_texts)

    # Optional hierarchical file-level auxiliary supervision when `file` metadata is present
    # (dramatically sharpens representations on large repos: +8-12 pp over flat class loss!)
    file_vals = [str(it.get("file", "")) for it in support]
    unique_files = sorted({f for f in file_vals if f})
    use_file_head = len(unique_files) >= max(C * 2, 16)
    file_to_idx = {f: i for i, f in enumerate(unique_files)}
    sup_file_labels = np.array([file_to_idx.get(f, -1) for f in file_vals], dtype=np.int64)
    file_to_cls = np.zeros(len(unique_files), dtype=np.int64)
    if use_file_head:
        for f_i, lbl_i in zip(sup_file_labels, sup_labels):
            if f_i >= 0:
                file_to_cls[f_i] = lbl_i

    counts = np.bincount(sup_labels, minlength=C).astype(np.float64)
    pi = (counts + 1.0) / (counts.sum() + float(C))
    log_pi = torch.tensor(np.log(pi), device=torch_dev, dtype=torch.float32) * cfg.tau_la

    log_pi_f = None
    if use_file_head:
        valid_f = sup_file_labels[sup_file_labels >= 0]
        fc = np.bincount(valid_f, minlength=len(unique_files)).astype(np.float64)
        pi_f = (fc + 1.0) / (fc.sum() + float(len(unique_files)))
        log_pi_f = torch.tensor(np.log(pi_f), device=torch_dev, dtype=torch.float32) * (cfg.tau_la * 0.7)

    # CRITICAL for causal-architecture embedding encoders (Qwen3-Embedding): LEFT padding!
    tok = AutoTokenizer.from_pretrained(spec.model_id, padding_side="left")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    base = AutoModel.from_pretrained(spec.model_id, dtype=amp_dtype)
    lora_cfg = LoraConfig(
        r=cfg.rank,
        lora_alpha=cfg.rank * 2,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        bias="none",
    )
    peft_m = get_peft_model(base, lora_cfg).to(torch_dev)
    hid = int(base.config.hidden_size)
    in_dim = hid * 2  # dual pooling: concat(last, mean)
    proj = nn.Sequential(nn.Linear(in_dim, cfg.proj_dim), nn.LayerNorm(cfg.proj_dim)).to(torch_dev)
    w_cls = nn.Parameter(torch.randn(C, cfg.proj_dim, device=torch_dev) * 0.02)
    log_scale = nn.Parameter(torch.tensor(math.log(16.0), device=torch_dev))
    w_file = nn.Parameter(torch.randn(len(unique_files), cfg.proj_dim, device=torch_dev) * 0.02) if use_file_head else None
    log_scale_f = nn.Parameter(torch.tensor(math.log(20.0), device=torch_dev)) if use_file_head else None

    lora_params = [p for p in peft_m.parameters() if p.requires_grad]
    head_params = list(proj.parameters()) + [w_cls, log_scale]
    if w_file is not None and log_scale_f is not None:
        head_params += [w_file, log_scale_f]
    opt = torch.optim.AdamW(
        [
            {"params": lora_params, "lr": cfg.lr, "weight_decay": 0.01},
            {"params": head_params, "lr": cfg.head_lr, "weight_decay": 1e-4},
        ]
    )

    sampler = _BucketBatchSampler([len(t) for t in sup_texts], batch_size=cfg.batch_size, seed=cfg.seed)
    total_steps = max(1, len(sampler) * cfg.epochs)
    warmup = max(10, int(0.06 * total_steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: (s + 1) / warmup
        if s < warmup
        else max(0.02, 0.5 * (1.0 + math.cos(math.pi * min(1.0, (s - warmup) / max(1, total_steps - warmup))))),
    )

    peak_vram_mb = 0.0
    if dev_str == "cuda":
        torch.cuda.reset_peak_memory_stats(torch_dev)

    for ep in range(1, cfg.epochs + 1):
        peft_m.train()
        proj.train()
        sampler.set_epoch(ep)
        for batch_idxs in sampler:
            b_texts = [sup_texts[i] for i in batch_idxs]
            yb = torch.tensor([sup_labels[i] for i in batch_idxs], dtype=torch.long, device=torch_dev)
            enc = tok(
                b_texts,
                padding=True,
                truncation=True,
                max_length=cfg.max_length,
                return_tensors="pt",
            ).to(torch_dev)
            opt.zero_grad(set_to_none=True)
            use_amp = dev_str == "cuda"
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                h = peft_m(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], use_cache=False).last_hidden_state
                feat = _pool_hidden(h, enc["attention_mask"], "dual", left_padded=True).float()
                z = F.normalize(proj(feat), p=2, dim=-1)
                cos = z @ F.normalize(w_cls, p=2, dim=-1).T
                if cfg.margin > 0:
                    cos = cos.clone()
                    cos[torch.arange(yb.shape[0], device=torch_dev), yb] -= cfg.margin
                logits = log_scale.exp().clamp(max=40.0) * cos
                loss_c = F.cross_entropy(logits + log_pi[None, :], yb, label_smoothing=0.04)
                if use_file_head and w_file is not None and log_scale_f is not None and log_pi_f is not None:
                    yf = torch.tensor([sup_file_labels[i] for i in batch_idxs], dtype=torch.long, device=torch_dev)
                    cos_f = z @ F.normalize(w_file, p=2, dim=-1).T
                    if cfg.margin > 0:
                        valid_m = yf >= 0
                        if valid_m.any():
                            cos_f = cos_f.clone()
                            cos_f[valid_m, yf[valid_m]] -= cfg.margin
                    logits_f = log_scale_f.exp().clamp(max=40.0) * cos_f
                    loss_f = F.cross_entropy(logits_f + log_pi_f[None, :], yf, ignore_index=-1, label_smoothing=0.04)
                    loss = 0.50 * loss_c + 0.50 * loss_f
                else:
                    loss = loss_c
            loss.backward()
            torch.nn.utils.clip_grad_norm_(lora_params + head_params, 1.0)
            opt.step()
            sched.step()

    if dev_str == "cuda":
        peak_vram_mb = torch.cuda.max_memory_allocated(torch_dev) / (1024.0 * 1024.0)

    # Save LoRA adapter + safetensors head + optional hierarchical file head + optional BM25 lexical index
    adapter_path = Path(out_path)
    if adapter_path.suffix != ".safetensors":
        adapter_path = adapter_path.with_suffix(".safetensors")
    adapter_path.parent.mkdir(parents=True, exist_ok=True)
    stem = adapter_path.name
    if stem.endswith(".graft.safetensors"):
        base_stem = stem[: -len(".graft.safetensors")]
    else:
        base_stem = adapter_path.stem
    lora_dir = adapter_path.parent / f"{base_stem}.lora"
    peft_m.save_pretrained(str(lora_dir))

    tensors: Dict[str, np.ndarray] = {
        "lora_head.proj_w": np.ascontiguousarray(proj[0].weight.detach().float().cpu().numpy().astype(np.float16)),
        "lora_head.proj_b": np.ascontiguousarray(proj[0].bias.detach().float().cpu().numpy().astype(np.float16)),
        "lora_head.ln_w": np.ascontiguousarray(proj[1].weight.detach().float().cpu().numpy().astype(np.float16)),
        "lora_head.ln_b": np.ascontiguousarray(proj[1].bias.detach().float().cpu().numpy().astype(np.float16)),
        "lora_head.W_cls": np.ascontiguousarray(w_cls.detach().float().cpu().numpy().astype(np.float16)),
        "lora_head.log_scale": np.ascontiguousarray(np.array([float(log_scale.detach().cpu().item())], dtype=np.float32)),
        "head.class_prior": np.ascontiguousarray(pi.astype(np.float32)),
    }
    if use_file_head and w_file is not None and log_scale_f is not None:
        tensors["lora_head.W_file"] = np.ascontiguousarray(w_file.detach().float().cpu().numpy().astype(np.float16))
        tensors["lora_head.log_scale_f"] = np.ascontiguousarray(np.array([float(log_scale_f.detach().cpu().item())], dtype=np.float32))
        tensors["lora_head.file_to_cls"] = np.ascontiguousarray(file_to_cls.astype(np.int32))

    has_lexical = False
    if use_lexical:
        bm25 = LexicalBM25Index.fit(sup_texts, sup_labels, C, class_names=cls_list)
        tensors.update(bm25.to_tensors())
        has_lexical = True

    has_fullsource = False
    fullsource_windows = 0
    fswin: Optional[FullSourceWindowIndex] = None
    if use_fullsource and repo_root is not None and class_meta:
        file_cls_pairs: List[Tuple[str, int]] = []
        for c_idx, cname in enumerate(cls_list):
            cm = class_meta.get(cname) or {}
            flist = cm.get("files")
            if isinstance(flist, list) and flist:
                for rel in flist:
                    file_cls_pairs.append((str(rel), c_idx))
            elif (repo_root / cname).is_file():
                file_cls_pairs.append((cname, c_idx))
        if file_cls_pairs:
            fswin = FullSourceWindowIndex.fit_from_files(repo_root, file_cls_pairs, C, store_snippets=True)
            if len(fswin.win_labels) > 0:
                tensors.update(fswin.to_tensors())
                has_fullsource = True
                fullsource_windows = int(len(fswin.win_labels))

    # Optional per-repo listwise reranker fine-tuning (warm-started from the general reranker!)
    reranker_dir: Optional[Path] = None
    reranker_vram_mb = 0.0
    reranker_s = 0.0
    if cfg.train_reranker and dev_str == "cuda":
        t_rr = time.perf_counter()
        del peft_m, base
        torch.cuda.empty_cache()
        reranker_dir = adapter_path.parent / f"{base_stem}.reranker"
        reranker_vram_mb = _train_listwise_repo_reranker(
            sup_texts=sup_texts,
            sup_labels=sup_labels,
            classes=cls_list,
            out_dir=reranker_dir,
            model_id=cfg.reranker_model,
            init_adapter=cfg.reranker_init_adapter,
            fswin=fswin,
            top_k=min(cfg.reranker_top_k, C),
            max_train=cfg.reranker_max_train,
            epochs=cfg.reranker_epochs,
            lr=cfg.reranker_lr,
            seed=cfg.seed,
        )
        reranker_s = time.perf_counter() - t_rr

    metadata = {
        "graft_format": "2",
        "adapter_kind": "lora_trained",
        "name": name,
        "backbone": spec.alias,
        "model_id": spec.model_id,
        "rank": str(cfg.rank),
        "backend": f"torch-{dev_str}-lora",
        "classes_json": json.dumps(cls_list),
    }
    save_file(tensors, str(adapter_path), metadata=metadata)
    compile_ms = (time.perf_counter() - t0) * 1000.0

    # Compute total artifact footprint (safetensors + lora dir + optional reranker dir)
    def _dir_bytes(p: Path) -> int:
        return sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) if p.exists() else 0

    file_bytes = adapter_path.stat().st_size
    lora_bytes = _dir_bytes(lora_dir)
    reranker_bytes = _dir_bytes(reranker_dir) if reranker_dir else 0
    total_artifact_bytes = file_bytes + lora_bytes + reranker_bytes

    manifest_path = adapter_path.with_suffix(".manifest.json")
    scan_ms = float(scan_stats.get("scan_ms", 0.0)) if scan_stats else 0.0
    files_scanned = int(scan_stats.get("file_count", 0)) if scan_stats else 0
    total_sloc = int(scan_stats.get("total_sloc", 0)) if scan_stats else 0
    est_tokens = int(scan_stats.get("estimated_prompt_tokens", 962)) if scan_stats else 962
    ms_per_ksloc = (compile_ms / (total_sloc / 1000.0)) if total_sloc > 0 else None

    compact_class_meta = {
        k: {mk: mv for mk, mv in v.items() if mk != "files"}
        for k, v in (class_meta or {}).items()
    }

    manifest = {
        "graft_version": "0.1.2",
        "adapter_kind": "lora_trained",
        "tier": "tier2-lora+rerank" if reranker_dir else "tier2-lora",
        "name": name,
        "backbone": spec.alias,
        "model_id": spec.model_id,
        "layer_ratio": spec.layer_ratio,
        "pooling": "dual",
        "backend": f"torch-{dev_str}-lora",
        "rank": cfg.rank,
        "epochs": cfg.epochs,
        "proj_dim": cfg.proj_dim,
        "tau_la": cfg.tau_la,
        "prior_tau": prior_tau,
        "has_lexical_index": has_lexical,
        "lexical_weight": 0.15 if has_lexical else 0.0,
        "has_fullsource_index": has_fullsource,
        "fullsource_windows": fullsource_windows,
        "escalate_threshold": 0.50,
        "lora_adapter_dir": lora_dir.name,
        "reranker_dir": reranker_dir.name if reranker_dir else None,
        "reranker_model": cfg.reranker_model if reranker_dir else None,
        "reranker_kind": "listwise" if reranker_dir else None,
        "reranker_top_k": min(cfg.reranker_top_k, C) if reranker_dir else 0,
        "peak_vram_mb": round(max(peak_vram_mb, reranker_vram_mb), 1),
        "reranker_train_s": round(reranker_s, 1),
        "classes": cls_list,
        "class_meta": compact_class_meta,
        "num_support": N,
        "num_tensors": len(tensors),
        "total_params": int(sum(t.size for t in tensors.values())),
        "file_bytes": file_bytes,
        "lora_bytes": lora_bytes,
        "reranker_bytes": reranker_bytes,
        "total_artifact_bytes": total_artifact_bytes,
        "file_mb": round(total_artifact_bytes / (1024.0 * 1024.0), 3),
        "scan_ms": round(scan_ms, 2),
        "compile_ms": round(compile_ms, 2),
        "total_ms": round(scan_ms + compile_ms, 2),
        "files_scanned": files_scanned,
        "total_sloc": total_sloc,
        "ms_per_ksloc": round(ms_per_ksloc, 2) if ms_per_ksloc is not None else None,
        "estimated_prompt_tokens": est_tokens,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def _train_listwise_repo_reranker(
    *,
    sup_texts: Sequence[str],
    sup_labels: np.ndarray,
    classes: Sequence[str],
    out_dir: Path,
    model_id: str,
    init_adapter: Optional[str],
    fswin: Optional[FullSourceWindowIndex],
    top_k: int,
    max_train: int,
    epochs: int,
    lr: float,
    seed: int,
) -> float:
    """Fine-tune a per-repo listwise A..J reranker starting from the general reranker (or fresh LoRA)."""
    import torch  # type: ignore
    import torch.nn.functional as F  # type: ignore
    from peft import LoraConfig, PeftModel, get_peft_model  # type: ignore
    from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore
    from graft.reranker import ensure_general_reranker, format_listwise_prompt

    rng = random.Random(seed + 17)
    C = len(classes)
    K = min(max(2, top_k), min(10, C))

    bm25 = LexicalBM25Index.fit(sup_texts, sup_labels, C, class_names=classes)
    by_cls: Dict[int, List[int]] = {}
    for i, c in enumerate(sup_labels):
        by_cls.setdefault(int(c), []).append(i)

    # Sample balanced self-supervised queries across classes
    sel: List[int] = []
    per_c = max(1, max_train // max(1, C))
    for c in range(C):
        idxs = by_cls.get(c, [])
        if not idxs:
            continue
        sel.extend(idxs if len(idxs) <= per_c else rng.sample(idxs, per_c))
    rng.shuffle(sel)
    sel = sel[:max_train]

    q_sel = [sup_texts[i] for i in sel]
    bm_probs, _ = bm25.score_batch(q_sel)
    fs_probs = fswin.score_batch(q_sel)[0] if fswin is not None else None

    # Resolve general reranker as warm-start if available
    warm_dir: Optional[Path] = None
    try:
        warm_dir = ensure_general_reranker(adapter_path=init_adapter)
        cfg_f = warm_dir / "adapter_config.json"
        if cfg_f.exists():
            acfg = json.loads(cfg_f.read_text(encoding="utf-8"))
            if acfg.get("base_model_name_or_path"):
                model_id = str(acfg["base_model_name_or_path"])
    except Exception:
        warm_dir = None

    tok = AutoTokenizer.from_pretrained(model_id, padding_side="left")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    letter_ids = [tok.encode(chr(ord("A") + j), add_special_tokens=False)[0] for j in range(10)]

    # Build strict leave-one-out listwise packets
    prompts: List[str] = []
    labels: List[int] = []
    ks: List[int] = []
    for row_i, gidx in enumerate(sel):
        true_c = int(sup_labels[gidx])
        qtxt = sup_texts[gidx]
        p_s1 = 0.50 * bm_probs[row_i].astype(np.float64) + (
            0.50 * fs_probs[row_i].astype(np.float64) if fs_probs is not None else 0.50 * bm_probs[row_i].astype(np.float64)
        )
        cands = [int(c) for c in np.argsort(-p_s1)[:K]]
        if true_c not in cands:
            cands[-1] = true_c
        rng.shuffle(cands)
        lbl = cands.index(true_c)
        fs_evs = (
            fswin.retrieve_evidence(qtxt, cands, exclude_literal=qtxt, max_snippets=1, max_siblings=2)
            if fswin is not None
            else {}
        )
        ev_strs: List[str] = []
        for c in cands:
            parts: List[str] = []
            fe = fs_evs.get(c, {})
            if fe.get("siblings"):
                parts.append("sib:" + ",".join(fe["siblings"][:2]))
            if fe.get("snippets") and fe.get("win_score", 0.0) >= 2.5:
                parts.append(f"src({fe['win_score']:.0f}){fe['snippets'][0][:130]}")
            c_idxs = [j for j in by_cls.get(c, []) if j != gidx]
            if c_idxs:
                samp = rng.sample(c_idxs, min(2, len(c_idxs)))
                for sj in samp:
                    if qtxt.lower() not in sup_texts[sj].lower():
                        parts.append(sup_texts[sj][:85])
            ev_strs.append(" | ".join(parts) if parts else "(no close evidence)")
        prompts.append(format_listwise_prompt(tok, qtxt, [classes[c] for c in cands], ev_strs))
        labels.append(lbl)
        ks.append(len(cands))

    base_lm = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16)
    base_lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if warm_dir is not None and (warm_dir / "adapter_config.json").exists():
        model = PeftModel.from_pretrained(base_lm, str(warm_dir), is_trainable=True).to("cuda")
    else:
        lora_cfg = LoraConfig(
            r=32,
            lora_alpha=64,
            lora_dropout=0.05,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            bias="none",
        )
        model = get_peft_model(base_lm, lora_cfg).to("cuda")
    w_letters = model.get_output_embeddings().weight[letter_ids].detach()

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01)
    torch.cuda.reset_peak_memory_stats("cuda")
    bs = 2
    grad_accum = 8
    model.train()
    for _ in range(epochs):
        perm = list(range(len(prompts)))
        rng.shuffle(perm)
        opt.zero_grad(set_to_none=True)
        for step, s0 in enumerate(range(0, len(perm), bs)):
            b_idx = perm[s0 : s0 + bs]
            enc = tok([prompts[i] for i in b_idx], padding=True, truncation=True, max_length=1152, return_tensors="pt").to("cuda")
            yb = torch.tensor([labels[i] for i in b_idx], dtype=torch.long, device="cuda")
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                h_last = model.base_model.model.model(
                    input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], use_cache=False
                ).last_hidden_state[:, -1, :]
                logits = (h_last @ w_letters.to(h_last.device, dtype=h_last.dtype).T).float()
                for ri, gi in enumerate(b_idx):
                    if ks[gi] < 10:
                        logits[ri, ks[gi]:] = -1e4
                loss = F.cross_entropy(logits, yb, label_smoothing=0.04) / grad_accum
            loss.backward()
            if (step + 1) % grad_accum == 0 or (s0 + bs) >= len(perm):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)

    peak_mb = torch.cuda.max_memory_allocated("cuda") / (1024.0 * 1024.0)
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out_dir))
    del model, base_lm
    torch.cuda.empty_cache()
    return peak_mb
