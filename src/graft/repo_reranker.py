"""Per-repo listwise reranker fine-tuning (`graft compile --train`).

Starts from the general listwise code-locator reranker and adapts it to one repository with
self-supervised, strictly leave-one-out packets mined from that repository:

  1. Extract unique-class literals (function names, error strings, comments) from the repo.
  2. Strip every sampled literal from a temporary mirror of the repo, then compile a Tier-1 adapter
     on the mirror, so Stage-1 scores and evidence for each query match a genuinely unseen query.
  3. Build prompts with the SAME `build_rerank_inputs` code `graft query --rerank` uses.
  4. Fine-tune the general LoRA for one pass, and keep the per-repo reranker only if it beats the
     general reranker on a held-out slice of the self-supervised queries (otherwise report and keep
     the general one).
"""
from __future__ import annotations

import json
import math
import random
import shutil
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np


def _score_split(
    probs_s1: Sequence[np.ndarray],
    rr_probs: Sequence[np.ndarray],
    golds: Sequence[int],
    alpha: float,
) -> Tuple[float, float]:
    t1 = t5 = 0
    for s1, rr, g in zip(probs_s1, rr_probs, golds):
        p = (1.0 - alpha) * s1 + alpha * rr
        order = np.argsort(-p)
        if int(order[0]) == g:
            t1 += 1
        if g in [int(x) for x in order[:5]]:
            t5 += 1
    n = max(1, len(golds))
    return 100.0 * t1 / n, 100.0 * t5 / n


def _calibrate_threshold(
    probs_s1: Sequence[np.ndarray],
    rr_probs: Sequence[np.ndarray],
    golds: Sequence[int],
    alpha: float,
    target: float = 90.0,
) -> Optional[float]:
    """Smallest confidence threshold whose accepted held-out Top-1 reaches `target` (clamped 0.30-0.80)."""
    rows = []
    for s1, rr, g in zip(probs_s1, rr_probs, golds):
        p = (1.0 - alpha) * s1 + alpha * rr
        p = p / max(float(p.sum()), 1e-12)
        rows.append((float(p.max()), int(np.argmax(p)) == g))
    for t100 in range(30, 81, 5):
        t = t100 / 100.0
        acc = [ok for c, ok in rows if c >= t]
        if len(acc) >= 10 and 100.0 * sum(acc) / len(acc) >= target:
            return t
    return 0.80


def train_repo_reranker(
    repo_root: Path,
    adapter_path: Path,
    *,
    device: str = "cuda",
    n_queries: int = 4500,
    val_queries: int = 240,
    epochs: int = 1,
    lr: float = 1.0e-4,
    batch_size: int = 4,
    grad_accum: int = 8,
    max_length: int = 768,
    init_adapter: Optional[str | Path] = None,
    seed: int = 42,
    work_dir: Optional[Path] = None,
    max_classes: Optional[int] = None,
    blend_weight: float = 0.50,
    reranker_model: Optional[str] = None,
    log: Callable[[str], None] = lambda s: None,
) -> Dict[str, Any]:
    """Fine-tune and attach a per-repo reranker to the compiled Tier-1 `adapter_path`.

    Returns a stats dict (also written into the adapter manifest under `repo_reranker`).
    """
    import torch  # type: ignore
    import torch.nn.functional as F  # type: ignore
    from peft import PeftModel  # type: ignore
    from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore

    from graft.compiler import compile_repo
    from graft.reranker import ensure_general_reranker, format_listwise_prompt
    from graft.runtime import AdapterRuntime, build_rerank_inputs
    from graft.scanner import build_repo_training_examples, scan_repo
    from graft.selfsup import count_leaks, extract_queries, redacted_mirror, sample_balanced

    if device not in ("cuda", "auto") or not torch.cuda.is_available():
        raise RuntimeError("Per-repo reranker training (`graft compile --train`) needs a CUDA GPU (>= 24 GB recommended).")

    t_all = time.perf_counter()
    repo_root = Path(repo_root).resolve()
    adapter_path = Path(adapter_path).resolve()
    manifest_path = adapter_path.with_suffix(".manifest.json")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    classes: List[str] = list(manifest["classes"])
    cls_i = {c: i for i, c in enumerate(classes)}
    mc = int(max_classes or manifest.get("max_classes") or 96)

    # 1. Class -> file mapping identical to the compiled adapter
    scan = scan_repo(repo_root)
    s_classes, _, s_meta = build_repo_training_examples(
        scan, max_classes=mc, group_by="auto", max_views_per_class=64
    )
    files_by_cls: Dict[int, List[str]] = {}
    all_files: List[str] = []
    for cname in s_classes:
        if cname not in cls_i:
            continue
        fl = list(s_meta.get(cname, {}).get("files", []))
        files_by_cls[cls_i[cname]] = fl
        all_files.extend(fl)
    items = extract_queries(repo_root, files_by_cls)
    picked = sample_balanced(items, n_queries + val_queries, seed=seed)
    if len(picked) < 60:
        raise RuntimeError(f"Not enough self-supervised queries in repo ({len(picked)} < 60) for per-repo reranker training.")
    rng = random.Random(seed)
    rng.shuffle(picked)
    n_val = min(val_queries, max(30, len(picked) // 8))
    val_items = picked[:n_val]
    train_items = picked[n_val:]
    log(f"per-repo reranker: {len(train_items)} train / {len(val_items)} val self-supervised queries")

    # 2. Redacted mirror + Tier-1 compile on the mirror (strict leave-one-out)
    wdir = Path(work_dir) if work_dir else adapter_path.parent / f".{adapter_path.stem}.train-tmp"
    if wdir.exists():
        shutil.rmtree(wdir)
    wdir.mkdir(parents=True, exist_ok=True)
    stats: Dict[str, Any] = {}
    try:
        mirror = redacted_mirror(repo_root, all_files, [it["raw"] for it in picked], wdir / "mirror")
        leaks = count_leaks(mirror, all_files, [it["raw"] for it in picked])
        t_mc = time.perf_counter()
        mir_ad = wdir / "mirror.graft.safetensors"
        compile_repo(mirror, mir_ad, device="cuda", max_classes=mc)
        log(f"per-repo reranker: redacted mirror compiled in {time.perf_counter()-t_mc:.1f}s (leaks={leaks})")

        rt = AdapterRuntime(device="cuda")
        mad = rt.load_adapter(mir_ad, adapter_id="mirror")
        mad_classes: List[str] = list(mad.classes)
        m_cls_i = {c: i for i, c in enumerate(mad_classes)}

        def _packets(its: Sequence[Dict[str, Any]], train: bool) -> List[Dict[str, Any]]:
            out: List[Dict[str, Any]] = []
            usable = [it for it in its if classes[it["cls"]] in m_cls_i]
            for s0 in range(0, len(usable), 64):
                chunk = usable[s0 : s0 + 64]
                texts = [it["raw"] for it in chunk]
                golds = [m_cls_i[classes[it["cls"]]] for it in chunk]
                probs, sims = rt._stage1_hybrid(mad, mad, texts)
                cands, evs = build_rerank_inputs(
                    mad, texts, probs, sims, exclude_literals=texts, forced_gold=golds if train else None
                )
                for qi, it in enumerate(chunk):
                    s1 = probs[qi].astype(np.float64)
                    out.append({
                        "raw": texts[qi],
                        "gold": golds[qi],
                        "cands": cands[qi],
                        "ev": [evs[qi][c] for c in cands[qi]],
                        "s1_full": s1 / max(float(s1.sum()), 1e-12),
                    })
            return out

        tr_pk = _packets(train_items, True)
        va_pk = _packets(val_items, False)
        s1_val_t1 = 100.0 * sum(1 for p in va_pk if int(np.argmax(p["s1_full"])) == p["gold"]) / max(1, len(va_pk))
        del rt, mad
        torch.cuda.empty_cache()

        # 3. Load the general reranker (warm start)
        gen_dir = ensure_general_reranker(adapter_path=init_adapter, variant=reranker_model)
        acfg = json.loads((gen_dir / "adapter_config.json").read_text(encoding="utf-8"))
        model_id = str(acfg.get("base_model_name_or_path"))
        tok = AutoTokenizer.from_pretrained(model_id, padding_side="left")
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        letter_ids = [tok.encode(chr(ord("A") + j), add_special_tokens=False)[0] for j in range(10)]
        base = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16)
        base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model = PeftModel.from_pretrained(base, str(gen_dir), is_trainable=True).to("cuda")
        w_letters = model.get_output_embeddings().weight[letter_ids].detach()
        inner = model.base_model.model.model

        def _eval(pkts: Sequence[Dict[str, Any]]) -> List[np.ndarray]:
            model.eval()
            res: List[np.ndarray] = []
            with torch.inference_mode():
                for s0 in range(0, len(pkts), 8):
                    ch = pkts[s0 : s0 + 8]
                    prompts = [format_listwise_prompt(tok, p["raw"], [mad_classes[c] for c in p["cands"]], p["ev"]) for p in ch]
                    enc = tok(prompts, padding=True, truncation=True, max_length=max_length, return_tensors="pt").to("cuda")
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        h = inner(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], use_cache=False).last_hidden_state[:, -1, :]
                        lg = (h @ w_letters.to(h.device, dtype=h.dtype).T).float().cpu().numpy()
                    for ri, p in enumerate(ch):
                        K = len(p["cands"])
                        l = lg[ri, :K] - lg[ri, :K].max()
                        pk = np.exp(l)
                        pk /= max(pk.sum(), 1e-12)
                        full = np.zeros_like(p["s1_full"])
                        for j, c in enumerate(p["cands"]):
                            full[c] = pk[j]
                        res.append(full)
            return res

        golds_va = [p["gold"] for p in va_pk]
        s1s_va = [p["s1_full"] for p in va_pk]
        before = _score_split(s1s_va, _eval(va_pk), golds_va, blend_weight)
        log(f"per-repo reranker: held-out self-sup val Stage-1 {s1_val_t1:.1f}% -> general reranker {before[0]:.1f}%")

        # 4. Fine-tune
        torch.cuda.reset_peak_memory_stats("cuda")
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01)
        steps = max(1, math.ceil(len(tr_pk) * epochs / (batch_size * grad_accum)))
        warm = max(5, int(0.06 * steps))
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda s: (s + 1) / warm if s < warm else max(0.05, 0.5 * (1 + math.cos(math.pi * min(1.0, (s - warm) / max(1, steps - warm)))))
        )
        t_tr = time.perf_counter()
        model.train()
        bi_glob = 0
        for _ep in range(epochs):
            order = list(range(len(tr_pk)))
            rng.shuffle(order)
            opt.zero_grad(set_to_none=True)
            for s0 in range(0, len(order), batch_size):
                prompts: List[str] = []
                tgts: List[int] = []
                ks: List[int] = []
                for idx in order[s0 : s0 + batch_size]:
                    p = tr_pk[idx]
                    perm = list(range(len(p["cands"])))
                    rng.shuffle(perm)
                    names = [mad_classes[p["cands"][j]] for j in perm]
                    evs = [p["ev"][j] for j in perm]
                    prompts.append(format_listwise_prompt(tok, p["raw"], names, evs))
                    tgts.append(perm.index(p["cands"].index(p["gold"])))
                    ks.append(len(perm))
                enc = tok(prompts, padding=True, truncation=True, max_length=max_length, return_tensors="pt").to("cuda")
                yb = torch.tensor(tgts, dtype=torch.long, device="cuda")
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    h = inner(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], use_cache=False).last_hidden_state[:, -1, :]
                    lg = (h @ w_letters.to(h.device, dtype=h.dtype).T).float()
                    for ri, k_i in enumerate(ks):
                        if k_i < 10:
                            lg[ri, k_i:] = -1e4
                    loss = F.cross_entropy(lg, yb, label_smoothing=0.04) / grad_accum
                loss.backward()
                bi_glob += 1
                if bi_glob % grad_accum == 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                    sched.step()
                    opt.zero_grad(set_to_none=True)
            opt.step()
            opt.zero_grad(set_to_none=True)
        train_s = time.perf_counter() - t_tr
        peak_gb = torch.cuda.max_memory_allocated("cuda") / (1024 ** 3)

        rr_va_after = _eval(va_pk)
        after = _score_split(s1s_va, rr_va_after, golds_va, blend_weight)
        esc_thr = _calibrate_threshold(s1s_va, rr_va_after, golds_va, blend_weight)
        keep = after[0] > before[0]
        log(
            f"per-repo reranker: fine-tuned {train_s/60:.1f} min (peak {peak_gb:.1f} GB) -> held-out val {after[0]:.1f}% "
            f"({'kept' if keep else 'NOT better than general; keeping general'})"
        )
        rr_dir_name = adapter_path.name.replace(".graft.safetensors", "").replace(".safetensors", "") + ".reranker"
        rr_dir = adapter_path.parent / rr_dir_name
        if keep:
            if rr_dir.exists():
                shutil.rmtree(rr_dir)
            model.save_pretrained(str(rr_dir))
        stats = {
            "kept": bool(keep),
            "base_model": model_id,
            "n_train": len(tr_pk),
            "n_val": len(va_pk),
            "redaction_leaks": int(leaks),
            "val_stage1_top1": round(s1_val_t1, 2),
            "val_general_top1": round(before[0], 2),
            "val_general_top5": round(before[1], 2),
            "val_repo_top1": round(after[0], 2),
            "val_repo_top5": round(after[1], 2),
            "train_minutes": round(train_s / 60.0, 2),
            "total_minutes": round((time.perf_counter() - t_all) / 60.0, 2),
            "peak_train_vram_gb": round(peak_gb, 2),
        }
        stats["escalate_threshold"] = esc_thr
        manifest["repo_reranker"] = stats
        if keep and esc_thr is not None:
            manifest["escalate_threshold"] = esc_thr
        manifest["reranker_dir"] = rr_dir_name if keep else None
        manifest["reranker_kind"] = "listwise" if keep else None
        manifest["reranker_model"] = model_id if keep else None
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        del model, base
        torch.cuda.empty_cache()
    finally:
        shutil.rmtree(wdir, ignore_errors=True)
    return stats
