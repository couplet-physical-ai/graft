#!/usr/bin/env python3
"""End-to-end CLI evaluation harness for Graft 0.1.2 across ALL 4 frozen held-out EVAL repos:
  1. PostgreSQL REL_18_6 (C, 29 subsystems, 300 frozen queries)  -- raw repo & optional --examples
  2. CPython v3.13.3 (Python+C, 45 coarse subsystems, 300 queries) -- raw repo & optional --examples
  3. Prometheus v3.2.1 (Go, 30 subsystems, 300 frozen queries) -- raw repo
  4. Tokio 1.44.1 (Rust, 38 subsystems, 300 frozen queries) -- raw repo

Every metric is measured strictly through the REAL `graft compile` and `graft query` CLI subprocesses!
"""
from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional


def to_pg_29(sub: str) -> str:
    parts = sub.split("/")
    if parts[0] == "src":
        if len(parts) >= 3 and parts[1] == "backend":
            if parts[2] in (
                "access", "catalog", "commands", "executor", "libpq", "nodes",
                "optimizer", "parser", "postmaster", "replication", "rewrite",
                "snowball", "statistics", "storage", "tsearch", "utils",
            ):
                return f"src/backend/{parts[2]}"
            return "src/backend/other"
        if len(parts) >= 2 and parts[1] in (
            "bin", "common", "fe_utils", "include", "interfaces",
            "pl", "port", "test", "timezone", "tools",
        ):
            return f"src/{parts[1]}"
        return "src/other"
    if parts[0] == "contrib":
        return "contrib"
    return "other"


def to_cpy_45(sub: str) -> str:
    parts = sub.split("/")
    if parts[0] == "Lib":
        if len(parts) == 1:
            return "Lib/stdlib_root"
        if parts[1] == "other":
            return "Lib/packages_other"
        if parts[1] in (
            "_pyrepl", "asyncio", "collections", "concurrent", "ctypes", "curses", "dbm",
            "email", "encodings", "ensurepip", "html", "http", "idlelib", "importlib",
            "json", "logging", "multiprocessing", "pathlib", "re", "sqlite3", "sysconfig",
            "test", "tkinter", "tomllib", "turtledemo", "unittest", "urllib", "wsgiref",
            "xml", "xmlrpc", "zipfile", "zoneinfo",
        ):
            return f"Lib/{parts[1]}"
        return "Lib/packages_other"
    if parts[0] in ("Include", "Mac", "Modules", "Objects", "PC", "PCbuild", "Parser", "Programs", "Python", "Tools"):
        return parts[0]
    return "other"


def cli_partition(repo_dir: Path, max_classes: int = 96) -> Dict[str, List[str]]:
    """Rebuild the exact class -> files partition `graft compile <repo>` uses (same scanner code)."""
    from graft.scanner import build_repo_training_examples, scan_repo

    scan = scan_repo(repo_dir)
    classes, _, meta = build_repo_training_examples(scan, max_classes=max_classes, group_by="auto", max_views_per_class=8)
    return {c: list(meta.get(c, {}).get("files", [])) for c in classes}


def majority_label_map(part: Dict[str, List[str]], files_json: Path, label_key: str = "label") -> Callable[[str], str]:
    """Map each auto-discovered CLI class to the frozen eval label held by the majority of its files."""
    from collections import Counter

    lab = {f["rel_path"]: f[label_key] for f in json.loads(files_json.read_text(encoding="utf-8"))}
    cmap: Dict[str, str] = {}
    for c, files in part.items():
        votes = Counter(lab[f] for f in files if f in lab)
        cmap[c] = votes.most_common(1)[0][0] if votes else c
    return lambda lbl: cmap.get(lbl, lbl)


def _run_cli(cmd: List[str], *, timeout: int = 3600) -> Dict[str, Any]:
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    dt = time.perf_counter() - t0
    if proc.returncode != 0:
        raise RuntimeError(f"CLI failed (rc={proc.returncode}): {' '.join(cmd)}\nSTDERR:\n{proc.stderr[-2000:]}")
    return {"stdout": proc.stdout, "stderr": proc.stderr, "wall_s": round(dt, 2)}


def score_predictions(
    items: List[Dict[str, Any]],
    preds: List[Dict[str, Any]],
    label_key: str,
    map_fn: Optional[Callable[[str], str]] = None,
    gold_override: Optional[List[Optional[str]]] = None,
) -> Dict[str, Any]:
    t1 = t5 = 0
    mrr = 0.0
    bk: Dict[str, List[int]] = defaultdict(lambda: [0, 0, 0])
    esc_count = 0
    acc_accepted = 0
    n_accepted = 0
    for ii, (it, pr) in enumerate(zip(items, preds)):
        gold = str(gold_override[ii]) if gold_override is not None else str(it[label_key])
        seen: List[str] = []
        for entry in pr["top_k"]:
            lbl = map_fn(entry["label"]) if map_fn else entry["label"]
            if lbl not in seen:
                seen.append(lbl)
        kind = str(it.get("kind", "all"))
        bk[kind][0] += 1
        hit1 = bool(seen and seen[0] == gold)
        if hit1:
            t1 += 1
            bk[kind][1] += 1
        if gold in seen[:5]:
            t5 += 1
            bk[kind][2] += 1
        if gold in seen:
            mrr += 1.0 / (seen.index(gold) + 1)
        if pr.get("escalate"):
            esc_count += 1
        else:
            n_accepted += 1
            if hit1:
                acc_accepted += 1
    n = max(1, len(items))
    return {
        "n": len(items),
        "top1": round(100.0 * t1 / n, 2),
        "top5": round(100.0 * t5 / n, 2),
        "mrr": round(mrr / n, 4),
        "accepted_cov_pct": round(100.0 * n_accepted / n, 2),
        "accepted_top1_pct": round(100.0 * acc_accepted / max(1, n_accepted), 2) if n_accepted else 0.0,
        "by_kind": {
            k: {"n": v[0], "top1": round(100.0 * v[1] / max(1, v[0]), 2), "top5": round(100.0 * v[2] / max(1, v[0]), 2)}
            for k, v in sorted(bk.items())
        },
    }


def eval_repo_cli(
    name: str,
    repo_dir: Path,
    eval_file: Path,
    label_key: str,
    map_fn: Optional[Callable[[str], str]],
    out_dir: Path,
    *,
    python_exe: str,
    device: str = "auto",
    train: bool = False,
    rerank_query: bool = False,
    reranker_path: Optional[str] = None,
    quant: str = "none",
    tta_perms: int = 1,
    adapter_override: Optional[Path] = None,
    partition: Optional[Dict[str, List[str]]] = None,
    reranker_model: Optional[str] = None,
) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    ad_path = adapter_override or (out_dir / f"{name}{'_t2' if train else '_t1'}.graft.safetensors")

    comp_meta: Dict[str, Any] = {}
    if adapter_override is None or not ad_path.exists():
        comp_cmd = [python_exe, "-m", "graft.cli", "compile", str(repo_dir), "-o", str(ad_path), "--device", device, "--json"]
        if train:
            comp_cmd.append("--train")
            if reranker_model:
                comp_cmd.extend(["--reranker-model", reranker_model])
        c_res = _run_cli(comp_cmd)
        comp_meta = json.loads(c_res["stdout"])
        comp_meta["wall_s"] = c_res["wall_s"]
        try:
            man = json.loads(Path(comp_meta["manifest_path"]).read_text(encoding="utf-8"))
            comp_meta["repo_reranker"] = man.get("repo_reranker")
            comp_meta["num_classes"] = comp_meta.get("num_classes") or len(man.get("classes", []))
        except (KeyError, OSError, ValueError):
            pass
    else:
        m_path = ad_path.with_suffix(".manifest.json")
        if m_path.exists():
            comp_meta = json.loads(m_path.read_text(encoding="utf-8"))

    items = json.loads(eval_file.read_text(encoding="utf-8"))
    q_batch = out_dir / f"{name}_queries.json"
    q_batch.write_text(json.dumps([{"query": it["raw"]} for it in items]), encoding="utf-8")

    q_cmd = [
        python_exe, "-m", "graft.cli", "query", str(ad_path),
        "--batch", str(q_batch), "--top-k", "10", "--device", device, "--json",
    ]
    if rerank_query:
        q_cmd.append("--rerank")
        if reranker_path:
            q_cmd.extend(["--reranker-path", reranker_path])
        if quant != "none":
            q_cmd.extend(["--quant", quant])
        if tta_perms > 1:
            q_cmd.extend(["--tta-perms", str(tta_perms)])
        if reranker_model:
            q_cmd.extend(["--reranker-model", reranker_model])
    q_res = _run_cli(q_cmd)
    preds = json.loads(q_res["stdout"])
    tag = f"{name}{'_t2' if train else '_t1'}{'_rr' if rerank_query else ''}{(reranker_model or '') if rerank_query else ''}{f'_p{tta_perms}' if rerank_query and tta_perms > 1 else ''}"
    (out_dir / f"{tag}_{eval_file.stem}_preds.json").write_text(
        json.dumps([{"confidence": pr.get("confidence"), "reranked": pr.get("reranked"), "top_k": pr["top_k"]} for pr in preds]),
        encoding="utf-8",
    )
    metrics = score_predictions(items, preds, label_key, map_fn)
    native = None
    if partition is not None:
        f2c = {f: c for c, fl in partition.items() for f in fl}
        golds = [f2c.get(it.get("source_file") or it.get("label_file") or "") for it in items]
        keep = [i for i, g in enumerate(golds) if g is not None]
        native = score_predictions([items[i] for i in keep], [preds[i] for i in keep], label_key, None, [golds[i] for i in keep])
        native["n_unmapped"] = len(items) - len(keep)
    return {
        "repo": name,
        "adapter_path": str(ad_path),
        "compile": {
            "wall_s": comp_meta.get("wall_s"),
            "compile_ms": comp_meta.get("compile_ms"),
            "file_mb": comp_meta.get("file_mb"),
            "num_classes": comp_meta.get("num_classes") or len(comp_meta.get("classes", [])),
            "num_support": comp_meta.get("num_support"),
        },
        "query_wall_s": q_res["wall_s"],
        "reranker_model": reranker_model,
        "repo_reranker": comp_meta.get("repo_reranker"),
        "reranked": rerank_query,
        "quant": quant if rerank_query else "none",
        "tta_perms": tta_perms if rerank_query else 0,
        "metrics": metrics,
        "native_metrics": native,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", type=Path, required=True)
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--repos", nargs="+", default=["pg_dev"], choices=["pg_dev", "pg_test29", "cpython", "prometheus", "tokio", "cpy_dev", "prom_dev", "tokio_dev"])
    ap.add_argument("--work-dev-dir", type=Path, default=None, help="DEV repo copies (TEST+DEV redacted) from build_dev_sets.py")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--rerank", action="store_true")
    ap.add_argument("--reranker-path", default=None)
    ap.add_argument("--quant", default="none", choices=["none", "4bit"])
    ap.add_argument("--tta-perms", type=int, default=1)
    ap.add_argument("--reranker-model", default=None, choices=["3b", "7b"])
    ap.add_argument("--reuse-adapters", action="store_true")
    ap.add_argument("--out-json", type=Path, required=True)
    args = ap.parse_args()

    cfg_map = {
        "pg_dev": ("postgres", args.work_dir / "postgres_redacted", args.data_dir / "pg_dev.json", "label_29", to_pg_29),
        "pg_test29": ("postgres", args.work_dir / "postgres_redacted", args.data_dir / "pg_test29.json", "label_29", to_pg_29),
        "cpython": ("cpython", args.work_dir / "cpython_redacted", args.data_dir / "cpy_test.json", "label_coarse", to_cpy_45),
        "prometheus": ("prometheus", args.work_dir / "prometheus_redacted", args.data_dir / "prom_test.json", "label", None),
        "tokio": ("tokio", args.work_dir / "tokio_redacted", args.data_dir / "tokio_test.json", "label", None),
    }
    wd = args.work_dev_dir or args.work_dir.parent / "work_dev"
    cfg_map.update({
        "cpy_dev": ("cpython", wd / "cpython_redacted", args.data_dir / "cpy_dev.json", "label_coarse", to_cpy_45),
        "prom_dev": ("prometheus", wd / "prometheus_redacted", args.data_dir / "prom_dev.json", "label", None),
        "tokio_dev": ("tokio", wd / "tokio_redacted", args.data_dir / "tokio_dev.json", "label", None),
    })

    all_res: Dict[str, Any] = {}
    for key in args.repos:
        rname, rdir, efile, lkey, mfn = cfg_map[key]
        part = cli_partition(rdir)
        if mfn is None:
            fj = args.data_dir / {"prometheus": "prom_files.json", "tokio": "tokio_files.json"}[rname]
            mfn = majority_label_map(part, fj)
        ad_ov = (args.out_dir / f"{rname}{'_t2' if args.train else '_t1'}.graft.safetensors") if args.reuse_adapters else None
        if ad_ov is not None and not ad_ov.exists():
            ad_ov = None
        res = eval_repo_cli(
            rname, rdir, efile, lkey, mfn, args.out_dir,
            python_exe=sys.executable,
            device=args.device,
            train=args.train,
            rerank_query=args.rerank,
            reranker_path=args.reranker_path,
            quant=args.quant,
            tta_perms=args.tta_perms,
            adapter_override=ad_ov,
            partition=part,
            reranker_model=args.reranker_model,
        )
        all_res[key] = res
        m = res["metrics"]
        print(
            f"[{key:<10}] Top-1={m['top1']:6.2f}%  Top-5={m['top5']:6.2f}%  MRR={m['mrr']:.4f}  "
            f"| cov={m['accepted_cov_pct']:5.1f}% -> sel={m['accepted_top1_pct']:5.2f}% "
            f"| native T1={(res['native_metrics'] or {}).get('top1')}% T5={(res['native_metrics'] or {}).get('top5')}% "
            f"| size={res['compile'].get('file_mb')}MB | q_wall={res['query_wall_s']}s",
            flush=True,
        )

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(all_res, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
