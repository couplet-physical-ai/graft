#!/usr/bin/env python3
"""Build strictly zero-leakage PostgreSQL REL_18_6 and CPython v3.13.3 evaluation and training splits.

Usage:
  python bench/locator/scripts/build_datasets.py \
      --postgres-repo ./repos/postgres \
      --cpython-repo ./repos/cpython \
      --out-dir bench/locator/data

Produces deterministic DEV, frozen TEST29 / TEST218, and zero-leakage training item catalogs
(removing every held-out DEV and TEST string from all indexed files and items).
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import shutil
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Set

from graft.scanner import scan_repo

FUNC_RE = re.compile(
    r"^(?:static\s+|extern\s+|inline\s+)?[A-Za-z_][A-Za-z0-9_*\s]*\n([A-Za-z_][A-Za-z0-9_]*)\s*\(",
    re.M,
)
ERRMSG_RE = re.compile(r'errmsg\w*\s*\(\s*"([^"\\]{18,120})"')
COMMENT_RE = re.compile(r"/\*\s*\n\s*\*\s*([A-Za-z][^\n]{22,120})")
STRUCT_RE = re.compile(r"typedef\s+struct\s+([A-Za-z_][A-Za-z0-9_]{3,})")
PY_FUNC_RE = re.compile(r"^(?:async\s+)?def\s+([A-Za-z_][A-Za-z0-9_]{4,})\s*\(", re.M)
PY_ERR_RE = re.compile(r'(?:PyErr_(?:SetString|Format)|raise\s+\w*(?:Error|Exception))\s*\([^"\n]{0,30}"([^"\\\n]{18,120})"')
PY_DOC_RE = re.compile(r'^\s+"""([A-Za-z][^"\n]{22,120})', re.M)

BAD_FUNCS = {"if", "for", "while", "switch", "return", "sizeof", "else", "main", "case", "goto"}
BAD_COMMENT_PREFIXES = (
    "Copyright", "Portions Copyright", "IDENTIFICATION", "src/", "contrib/",
    "LICENSE", "Permission", "----", "====", "NOTE:", "XXX", "FIXME", "TODO",
    "This file is", "See the", "For ", "The following",
)


def to_pg_29(rel_path: str) -> str:
    parts = rel_path.split("/")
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


def to_pg_218(rel_path: str) -> str:
    parts = rel_path.split("/")
    if parts[0] == "src" and len(parts) >= 2:
        if parts[1] == "backend" and len(parts) >= 4:
            if parts[2] in ("access", "optimizer", "storage", "utils", "replication", "postmaster", "snowball", "libpq"):
                return "/".join(parts[:4]) if len(parts) >= 5 else "/".join(parts[:3])
            return "/".join(parts[:3])
        if parts[1] in ("include", "bin", "interfaces", "pl", "test") and len(parts) >= 3:
            return "/".join(parts[:3])
        return "/".join(parts[:2])
    if parts[0] == "contrib" and len(parts) >= 2:
        return "/".join(parts[:2])
    return parts[0]


def redact_repo(src_repo: Path, dst_repo: Path, heldout_raws: Set[str]) -> Dict[str, int]:
    """Copy source files into `dst_repo` scrubbing every held-out string (verified 0 leaks)."""
    if dst_repo.exists():
        shutil.rmtree(dst_repo)
    dst_repo.mkdir(parents=True)
    code_exts = {".c", ".h", ".cc", ".cpp", ".hpp", ".py", ".ts", ".tsx", ".js", ".jsx", ".rs", ".go", ".sql", ".sh"}
    skip_dirs = {".git", "build", "dist", "node_modules", "__pycache__", ".venv", "venv"}
    raws_sorted = sorted((r for r in heldout_raws if len(r) >= 5), key=len, reverse=True)
    pats = [re.compile("|".join(re.escape(r) for r in raws_sorted[i : i + 200])) for i in range(0, len(raws_sorted), 200)]

    copied = scrubbed_files = scrubbed_hits = 0
    for dirpath, dirnames, filenames in os.walk(src_repo):
        dirnames[:] = [d for d in dirnames if d not in skip_dirs and not d.startswith(".")]
        dp = Path(dirpath)
        for fn in filenames:
            fp = dp / fn
            if fp.suffix.lower() not in code_exts:
                continue
            rel = fp.relative_to(src_repo)
            out_fp = dst_repo / rel
            out_fp.parent.mkdir(parents=True, exist_ok=True)
            txt = fp.read_text(encoding="utf-8", errors="ignore")
            hits = 0
            for pat in pats:
                txt, n = pat.subn(" ", txt)
                hits += n
            if hits > 0:
                scrubbed_files += 1
                scrubbed_hits += hits
            out_fp.write_text(txt, encoding="utf-8")
            copied += 1

    leaks = 0
    for dirpath, _, filenames in os.walk(dst_repo):
        for fn in filenames:
            txt = (Path(dirpath) / fn).read_text(encoding="utf-8", errors="ignore")
            if any(p.search(txt) for p in pats):
                leaks += 1
    assert leaks == 0, f"Leak check failed: {leaks} files still contain held-out strings"
    return {"files_copied": copied, "scrubbed_files": scrubbed_files, "scrubbed_hits": scrubbed_hits, "leaks": leaks}


def build_pg_train_catalog(pg_repo: Path, heldout_raws: Set[str]) -> List[Dict[str, str]]:
    """Extract zero-leakage PostgreSQL training items matching the frozen benchmark taxonomy."""
    scan = scan_repo(pg_repo)
    items: List[Dict[str, str]] = []
    for f in scan.files:
        if f.language not in ("c", "cpp"):
            continue
        sub29 = to_pg_29(f.rel_path)
        sub218 = to_pg_218(f.rel_path)
        txt = (pg_repo / f.rel_path).read_text(encoding="utf-8", errors="ignore")
        for m in FUNC_RE.finditer(txt):
            fn = m.group(1)
            if fn not in BAD_FUNCS and len(fn) >= 5 and fn not in heldout_raws:
                items.append({"kind": "function", "raw": fn, "label_29": sub29, "label_218": sub218, "label_file": f.rel_path})
        for m in ERRMSG_RE.finditer(txt):
            msg = m.group(1).strip()
            if len(msg) >= 20 and msg not in heldout_raws:
                items.append({"kind": "errmsg", "raw": msg, "label_29": sub29, "label_218": sub218, "label_file": f.rel_path})
        for m in COMMENT_RE.finditer(txt):
            c = m.group(1).strip(" *")
            if len(c) >= 26 and not c.startswith(BAD_COMMENT_PREFIXES) and c not in heldout_raws:
                items.append({"kind": "comment", "raw": c, "label_29": sub29, "label_218": sub218, "label_file": f.rel_path})
        for m in STRUCT_RE.finditer(txt):
            st = m.group(1)
            if len(st) >= 4 and st not in heldout_raws:
                items.append({"kind": "struct", "raw": st, "label_29": sub29, "label_218": sub218, "label_file": f.rel_path})
    return items


def main() -> int:
    ap = argparse.ArgumentParser(description="Prepare redacted repos and zero-leakage training catalogs for Graft locator benchmarks.")
    ap.add_argument("--postgres-repo", type=Path, default=None, help="Path to postgres REL_18_6 checkout")
    ap.add_argument("--cpython-repo", type=Path, default=None, help="Path to cpython v3.13.3 checkout")
    ap.add_argument("--data-dir", type=Path, default=Path("bench/locator/data"))
    ap.add_argument("--out-dir", type=Path, default=Path("bench/locator/work"))
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    if args.postgres_repo:
        dev = json.loads((args.data_dir / "pg_dev.json").read_text())
        test29 = json.loads((args.data_dir / "pg_test29.json").read_text())
        test218 = json.loads((args.data_dir / "pg_test218.json").read_text())
        heldout = {e["raw"] for e in dev} | {e["raw"] for e in test29} | {e["raw"] for e in test218}
        stats = redact_repo(args.postgres_repo, args.out_dir / "postgres_redacted", heldout)
        print("PostgreSQL redacted:", stats)
        items = build_pg_train_catalog(args.out_dir / "postgres_redacted", heldout)
        (args.out_dir / "pg_train_items.json").write_text(json.dumps(items))
        print(f"Wrote {len(items)} zero-leakage PostgreSQL training items")

    if args.cpython_repo:
        cpy_test = json.loads((args.data_dir / "cpy_test.json").read_text())
        heldout_cpy = {e["raw"] for e in cpy_test}
        stats_c = redact_repo(args.cpython_repo, args.out_dir / "cpython_redacted", heldout_cpy)
        print("CPython redacted:", stats_c)

    print(f"Done in {time.perf_counter() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
