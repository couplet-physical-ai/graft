#!/usr/bin/env python3
"""Evaluate the actual `graft compile` and `graft query` CLI end to end on PostgreSQL REL_18_6 & CPython v3.13.3.

Usage:
  python bench/locator/scripts/eval_cli.py \
      --work-dir bench/locator/work \
      --data-dir bench/locator/data \
      --split dev            # or: test29, cpython, all
      [--train] [--rerank] [--device auto]
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional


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
            "bin", "common", "fe_utils", "include", "interfaces", "pl", "port", "test", "timezone", "tools",
        ):
            return f"src/{parts[1]}"
        return "src/other"
    if parts[0] == "contrib":
        return "contrib"
    return "other"


def run_cli(cmd: List[str], timeout: int = 3600) -> Dict[str, Any]:
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    wall_s = round(time.perf_counter() - t0, 3)
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed ({proc.returncode}): {' '.join(cmd)}\n{proc.stderr}")
    return {"wall_s": wall_s, "stdout": proc.stdout}


def score_batch(results: List[Dict[str, Any]], queries: List[Dict[str, Any]], label_key: str, map_fn=None) -> Dict[str, Any]:
    t1 = t5 = 0
    mrr = 0.0
    by_kind = defaultdict(lambda: [0, 0, 0])
    for r, q in zip(results, queries):
        gold = q[label_key]
        k = q.get("kind", "all")
        by_kind[k][0] += 1
        agg: Dict[str, float] = {}
        for item in r["top_k"]:
            lbl = item["label"] if isinstance(item, dict) else item[0]
            sc = float(item["score"] if isinstance(item, dict) else item[1])
            ml = map_fn(lbl) if map_fn else lbl
            agg[ml] = agg.get(ml, 0.0) + sc
        ranked = [lbl for lbl, _ in sorted(agg.items(), key=lambda kv: -kv[1])]
        if ranked and ranked[0] == gold:
            t1 += 1
            by_kind[k][1] += 1
        if gold in ranked[:5]:
            t5 += 1
            by_kind[k][2] += 1
        if gold in ranked:
            mrr += 1.0 / (ranked.index(gold) + 1)
    n = max(1, len(queries))
    return {
        "n": len(queries),
        "top1_pct": round(100.0 * t1 / n, 2),
        "top5_pct": round(100.0 * t5 / n, 2),
        "mrr": round(mrr / n, 4),
        "by_kind": {
            k: {
                "n": v[0],
                "top1_pct": round(100.0 * v[1] / max(1, v[0]), 2),
                "top5_pct": round(100.0 * v[2] / max(1, v[0]), 2),
            }
            for k, v in sorted(by_kind.items())
        },
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", type=Path, default=Path("bench/locator/work"))
    ap.add_argument("--data-dir", type=Path, default=Path("bench/locator/data"))
    ap.add_argument("--split", choices=("dev", "test29", "cpython", "all"), default="dev")
    ap.add_argument("--train", action="store_true", help="Compile with Tier-2 `--train` LoRA fine-tuning")
    ap.add_argument("--rerank", action="store_true", help="Also train `--rerank` cross-encoder")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    extra_flags: List[str] = ["--device", args.device]
    if args.train:
        extra_flags.append("--train")
    if args.rerank:
        extra_flags.append("--rerank")

    out: Dict[str, Any] = {"split": args.split, "train": args.train, "rerank": args.rerank}

    if args.split in ("dev", "test29", "all"):
        pg_red = args.work_dir / "postgres_redacted"
        tag = "t2_rr" if args.rerank else ("t2" if args.train else "t1_default")
        ad = args.work_dir / f"pg_{tag}.graft.safetensors"
        comp = run_cli(["graft", "compile", str(pg_red), "-o", str(ad), "--json"] + extra_flags)
        out["pg_compile"] = {"wall_s": comp["wall_s"], **json.loads(comp["stdout"])}
        for sp_name, fname in [("dev", "pg_dev.json"), ("test29", "pg_test29.json")]:
            if args.split not in (sp_name, "all"):
                continue
            qs = json.loads((args.data_dir / fname).read_text())
            qf = args.work_dir / f"{sp_name}_queries.json"
            qf.write_text(json.dumps([e["raw"] for e in qs]))
            qr = run_cli(["graft", "query", str(ad), "--batch", str(qf), "--top-k", "10", "--device", args.device, "--json"])
            out[f"pg_{sp_name}"] = {
                "wall_s": qr["wall_s"],
                "metrics": score_batch(json.loads(qr["stdout"]), qs, "label_29", map_fn=to_pg_29),
            }

    if args.split in ("cpython", "all"):
        cpy_red = args.work_dir / "cpython_redacted"
        cpy_meta = json.loads((args.data_dir / "cpy_meta.json").read_text())
        cpy_test = json.loads((args.data_dir / "cpy_test.json").read_text())
        valid_cpy = set(cpy_meta.get("classes_coarse") or {e["label_coarse"] for e in cpy_test})
        tag = "t2_rr" if args.rerank else ("t2" if args.train else "t1_default")
        ad_c = args.work_dir / f"cpy_{tag}.graft.safetensors"
        comp_c = run_cli(["graft", "compile", str(cpy_red), "-o", str(ad_c), "--json"] + extra_flags)
        out["cpy_compile"] = {"wall_s": comp_c["wall_s"], **json.loads(comp_c["stdout"])}
        qf = args.work_dir / "cpy_queries.json"
        qf.write_text(json.dumps([e["raw"] for e in cpy_test]))
        qr_c = run_cli(["graft", "query", str(ad_c), "--batch", str(qf), "--top-k", "10", "--device", args.device, "--json"])

        def to_cpy_coarse(s: str) -> str:
            if s in valid_cpy:
                return s
            parts = s.split("/")
            if len(parts) >= 2 and "/".join(parts[:2]) in valid_cpy:
                return "/".join(parts[:2])
            return parts[0] if parts[0] in valid_cpy else (f"{parts[0]}/other" if f"{parts[0]}/other" in valid_cpy else s)

        out["cpy_test"] = {
            "wall_s": qr_c["wall_s"],
            "metrics": score_batch(
                json.loads(qr_c["stdout"]),
                cpy_test,
                "label_coarse",
                map_fn=to_cpy_coarse,
            ),
        }

    txt = json.dumps(out, indent=2) + "\n"
    if args.out:
        args.out.write_text(txt)
    print(txt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
