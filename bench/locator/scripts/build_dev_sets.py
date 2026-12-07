#!/usr/bin/env python3
"""Build DEV splits (300 queries each) for CPython, Prometheus and Tokio, disjoint from their frozen TEST sets.

Same extractors, same stratified sampler and same strict redaction as `build_multilang_eval.py`:
  - candidates = unique-subsystem items whose raw string is NOT in the frozen TEST set (and not in any
    other held-out set), sampled with `sample_frozen_test` under a different seed;
  - DEV copies of the repos (`<work-dev-dir>/<repo>_redacted`) have BOTH the TEST and the DEV strings
    redacted (0 leaks verified), so DEV queries never match their own source text.
The frozen TEST copies in `work/` are left untouched; TEST runs keep using them.

Writes `cpy_dev.json`, `prom_dev.json`, `tokio_dev.json` and `dev_audit.json` (overlap + redaction checks).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_multilang_eval import (  # noqa: E402
    GO_CMT_RE, GO_ERR_RE, GO_FN_RE, RS_CMT_RE, RS_ERR_RE, RS_FN_RE,
    extract_repo_items, redact_repo_strict, sample_frozen_test, to_prom_sub, to_tokio_sub,
)

SKIP = {".git", "vendor", "node_modules", "target", "dist", "build", "testdata", "__pycache__", ".venv", "venv"}


def _is_test_path(rel: str) -> bool:
    fn = rel.rsplit("/", 1)[-1]
    return fn.endswith("_test.go") or fn.startswith("test_") or "/tests/" in f"/{rel}" or "/test/" in f"/{rel}"


def build_dev(raw_items: List[Dict[str, Any]], test: List[Dict[str, Any]], seed: int) -> List[Dict[str, Any]]:
    test_raws = {t["raw"] for t in test}
    pool = [it for it in raw_items if it["raw"] not in test_raws]
    dev, _ = sample_frozen_test(pool, n_per_kind=100, seed=seed)
    return dev


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repos-dir", type=Path, default=Path("repos"))
    ap.add_argument("--data-dir", type=Path, default=Path("bench/locator/data"))
    ap.add_argument("--work-dev-dir", type=Path, default=Path("bench/locator/work_dev"))
    ap.add_argument("--cpy-train-items", type=Path, default=None, help="cpy_train_items.json (CPython catalog, TEST excluded)")
    args = ap.parse_args()
    d = args.data_dir
    audit: Dict[str, Any] = {}

    # Prometheus / Tokio: re-extract with the exact TEST extractors (keeps is_test), exclude TEST raws, resample.
    specs = [
        ("prometheus", "prom", {".go"}, GO_FN_RE, GO_ERR_RE, GO_CMT_RE, to_prom_sub, 20261217),
        ("tokio", "tokio", {".rs"}, RS_FN_RE, RS_ERR_RE, RS_CMT_RE, to_tokio_sub, 20261218),
    ]
    for repo, short, exts, fr, er, cr, sub, seed in specs:
        test = json.loads((d / f"{short}_test.json").read_text())
        _, raw = extract_repo_items(args.repos_dir / repo, exts, fr, er, cr, sub, SKIP)
        dev = build_dev(raw, test, seed)
        txt = json.dumps(dev, indent=2) + "\n"
        (d / f"{short}_dev.json").write_text(txt)
        audit[repo] = {"n_dev": len(dev), "sha256": hashlib.sha256(txt.encode()).hexdigest(),
                       "raw_overlap_with_test": len({x["raw"] for x in dev} & {t["raw"] for t in test})}
        audit[repo]["redaction"] = redact_repo_strict(args.repos_dir / repo, args.work_dev_dir / f"{repo}_redacted", test + dev, SKIP)

    # CPython: TEST was built from the cpy catalog (label_coarse). Same sampler over the TEST-excluded catalog.
    test = json.loads((d / "cpy_test.json").read_text())
    cat_path = args.cpy_train_items or (d / "cpy_train_items.json")
    cat = json.loads(cat_path.read_text())
    raw = [{"kind": it["kind"], "raw": it["raw"], "label": it["label_coarse"], "source_file": it["source_file"],
            "is_test": _is_test_path(it["source_file"]), "_fine": it.get("label_fine"), "_file": it.get("label_file")}
           for it in cat]
    dev0 = build_dev(raw, test, 20261219)
    look = {(it["raw"], it["source_file"]): it for it in raw}
    dev = []
    for x in dev0:
        it = look[(x["raw"], x["source_file"])]
        dev.append({"kind": x["kind"], "raw": x["raw"], "source_file": x["source_file"], "label_coarse": x["label"],
                    "label_fine": it["_fine"], "label_file": it["_file"]})
    txt = json.dumps(dev, indent=2) + "\n"
    (d / "cpy_dev.json").write_text(txt)
    audit["cpython"] = {"n_dev": len(dev), "sha256": hashlib.sha256(txt.encode()).hexdigest(),
                        "raw_overlap_with_test": len({x["raw"] for x in dev} & {t["raw"] for t in test})}
    audit["cpython"]["redaction"] = redact_repo_strict(args.repos_dir / "cpython", args.work_dev_dir / "cpython_redacted", test + dev, SKIP)

    for k, v in audit.items():
        assert v["raw_overlap_with_test"] == 0, f"{k}: DEV overlaps TEST"
    (d / "dev_audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps(audit, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
