#!/usr/bin/env python3
"""Build strictly frozen zero-leakage eval datasets for Prometheus (Go, v3.2.1) and Tokio (Rust, tokio-1.44.1).

Builds:
  - prom_test.json (300 frozen queries: 100 function, 100 errmsg, 100 comment across 27 Go subsystems)
  - prom_meta.json (subsystem classes, repo commit, counts)
  - prom_files.json (all Go source files with subsystem labels)
  - tokio_test.json (300 frozen queries: 100 function, 100 errmsg, 100 comment across 29 Rust subsystems)
  - tokio_meta.json
  - tokio_files.json

AND produces strictly redacted repository copies (`work/prometheus_redacted`, `work/tokio_redacted`,
`work/postgres_redacted`, `work/cpython_redacted`) verified to have 0 leaks of ANY held-out string!
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import shutil
import subprocess
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Set, Tuple

# ── Subsystem mappers (purely structural directory rules) ───────────────────

def to_prom_sub(rel: str) -> str:
    parts = rel.split("/")
    if len(parts) <= 1:
        return "root"
    d0 = parts[0]
    if d0 in ("tsdb", "storage", "model", "web", "cmd"):
        if len(parts) >= 3 and parts[1] in (
            "chunkenc", "chunks", "index", "wlog", "fileutil", "remote",
            "labels", "textparse", "relabel", "metadata", "api", "promtool", "prometheus",
        ):
            return f"{d0}/{parts[1]}"
        return d0
    if d0 in ("discovery", "promql", "rules", "scrape", "notifier", "config", "template", "plugins", "schema", "tracing", "util", "prompb", "documentation"):
        return d0
    return "other"


def to_tokio_sub(rel: str) -> str:
    parts = rel.split("/")
    if len(parts) <= 1:
        return "root"
    if parts[0] == "tokio" and len(parts) >= 4 and parts[1] == "src":
        return f"tokio/src/{parts[2]}"
    if parts[0] in ("tokio", "tokio-util", "tokio-stream") and len(parts) >= 2:
        if parts[1] == "src" and len(parts) >= 4 and parts[2] in ("codec", "io", "sync", "task", "time", "net", "udp", "util", "stream_ext", "wrappers"):
            return f"{parts[0]}/src/{parts[2]}"
        if parts[1] in ("src", "tests"):
            return f"{parts[0]}/{parts[1]}"
        return f"{parts[0]}/other"
    if parts[0] in ("tokio-macros", "tokio-test", "tests-integration", "examples", "benches"):
        return parts[0]
    return "other"


# ── Extractors ──────────────────────────────────────────────────────────────

GO_FN_RE = re.compile(r"^func\s+(?:\([^)]*\)\s*)?([A-Za-z_][A-Za-z0-9_]{4,})\s*\(", re.M)
GO_ERR_RE = re.compile(
    r'(?:errors\.New|fmt\.Errorf|errors\.Wrapf?|level\.Error|slog\.Error|http\.Error)\s*\([^"\n]{0,30}"([^"\\\n]{18,120})"'
)
GO_CMT_RE = re.compile(r"^//\s+([A-Z][A-Za-z0-9_ ,.;:()'/-]{26,120})$", re.M)

RS_FN_RE = re.compile(
    r"^\s*(?:pub(?:\([^)]*\))?\s+)?(?:async\s+)?(?:unsafe\s+)?fn\s+([a-zA-Z_][a-zA-Z0-9_]{4,})\s*[<(]",
    re.M,
)
RS_ERR_RE = re.compile(
    r'(?:panic!|expect|assert!|assert_eq!|assert_ne!|io::Error::new|Err\([^"\n]{0,20}|format!|compile_error!|unreachable!|unimplemented!|writeln!|write!)\s*\([^"\n]{0,30}"([^"\\\n]{18,120})"'
)
RS_CMT_RE = re.compile(r"^\s*///?\s+([A-Z][A-Za-z0-9_ ,.;:()'/`-]{26,120})$", re.M)

BAD_CMT_PREFIXES = (
    "copyright", "licensed", "spdx", "todo", "fixme", "note:", "see ", "http",
    "this file", "for ", "the following", "generated", "code generated", "do not edit",
    "portions copyright", "permission",
)
BAD_FNS = {"main", "init", "default", "clone", "drop", "from", "into", "deref", "fmt", "String", "Error", "Close", "Reset", "Clear", "Close"}


def git_head(repo: Path) -> str:
    try:
        return subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True, timeout=10).strip()
    except Exception:
        return "unknown"


def extract_repo_items(
    root: Path,
    exts: Set[str],
    fn_re: re.Pattern,
    err_re: re.Pattern,
    cmt_re: re.Pattern,
    sub_fn: Callable[[str], str],
    skip_dirs: Set[str],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    files_meta: List[Dict[str, Any]] = []
    raw_items: List[Dict[str, Any]] = []

    for dp, dns, fns in os.walk(root):
        dns[:] = sorted(d for d in dns if d not in skip_dirs and not d.startswith("."))
        for fn in sorted(fns):
            p = Path(dp) / fn
            if p.suffix.lower() not in exts:
                continue
            rel = p.relative_to(root).as_posix()
            sub = sub_fn(rel)
            txt = p.read_text(encoding="utf-8", errors="ignore")
            lines = txt.splitlines()
            files_meta.append({"rel_path": rel, "label": sub, "lines": len(lines)})
            is_test_file = fn.endswith("_test.go") or fn.startswith("test_") or "/tests/" in f"/{rel}"

            for m in fn_re.finditer(txt):
                s = m.group(1).strip()
                if len(s) >= 5 and s not in BAD_FNS and not s.startswith(("Test", "Benchmark", "Example", "test_", "bench_", "newTest")):
                    raw_items.append({"kind": "function", "raw": s, "label": sub, "source_file": rel, "is_test": is_test_file})
            for m in err_re.finditer(txt):
                s = m.group(1).strip()
                if 18 <= len(s) <= 120 and not s.startswith("%") and "%" not in s[:4]:
                    raw_items.append({"kind": "errmsg", "raw": s, "label": sub, "source_file": rel, "is_test": is_test_file})
            for m in cmt_re.finditer(txt):
                s = m.group(1).strip()
                sl = s.lower()
                if 26 <= len(s) <= 120 and not any(sl.startswith(b) for b in BAD_CMT_PREFIXES):
                    raw_items.append({"kind": "comment", "raw": s, "label": sub, "source_file": rel, "is_test": is_test_file})

    return files_meta, raw_items


def sample_frozen_test(
    raw_items: List[Dict[str, Any]],
    n_per_kind: int = 100,
    seed: int = 20261207,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Deterministically sample 300 strictly unique-subsystem test items (100 fn, 100 err, 100 cmt),
    stratified across subsystems, preferring non-test files when available."""
    rng = random.Random(seed)
    # Deduplicate by (kind, raw) and keep only items appearing in exactly 1 subsystem
    raw_to_subs: Dict[str, Set[str]] = defaultdict(set)
    for it in raw_items:
        raw_to_subs[it["raw"]].add(it["label"])

    unique_items: Dict[str, List[Dict[str, Any]]] = {"function": [], "errmsg": [], "comment": []}
    seen_raw: Set[str] = set()
    for it in raw_items:
        r = it["raw"]
        if r in seen_raw or len(raw_to_subs[r]) != 1:
            continue
        seen_raw.add(r)
        unique_items[it["kind"]].append(it)

    test_set: List[Dict[str, Any]] = []
    test_raws: Set[str] = set()

    for kind in ("function", "errmsg", "comment"):
        pool = unique_items[kind]
        # Prefer non-test files, fall back to all if needed for errmsg
        non_test = [it for it in pool if not it["is_test"]]
        cand_pool = non_test if len(non_test) >= int(n_per_kind * 1.4) else pool
        by_sub: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for it in cand_pool:
            by_sub[it["label"]].append(it)
        subs = sorted(by_sub.keys())
        for s in subs:
            rng.shuffle(by_sub[s])

        # Cap per-subsystem share to keep multi-subsystem diversity while respecting natural size
        picked: List[Dict[str, Any]] = []
        ptr = {s: 0 for s in subs}
        # Round-robin with mild sqrt weighting so small & large subsystems both appear
        max_per_sub = max(12, n_per_kind // 4)
        while len(picked) < n_per_kind:
            progressed = False
            for s in subs:
                if len(picked) >= n_per_kind:
                    break
                if ptr[s] < len(by_sub[s]) and ptr[s] < max_per_sub:
                    it = by_sub[s][ptr[s]]
                    ptr[s] += 1
                    picked.append({
                        "kind": it["kind"],
                        "raw": it["raw"],
                        "label": it["label"],
                        "source_file": it["source_file"],
                    })
                    test_raws.add(it["raw"])
                    progressed = True
            if not progressed:
                # Relax cap if pool is concentrated (e.g. Rust errmsgs)
                max_per_sub += 10
                if all(ptr[s] >= len(by_sub[s]) for s in subs):
                    break
        assert len(picked) == n_per_kind, f"Only found {len(picked)}/{n_per_kind} for kind={kind}"
        test_set.extend(picked)

    # Train items = all remaining unique items whose raw string is NOT in test_raws
    train_items = [
        {"kind": it["kind"], "raw": it["raw"], "label": it["label"], "source_file": it["source_file"]}
        for k in ("function", "errmsg", "comment")
        for it in unique_items[k]
        if it["raw"] not in test_raws
    ]
    return test_set, train_items


def redact_repo_strict(src_repo: Path, dst_repo: Path, heldout_items: List[Dict[str, Any]], skip_dirs: Set[str]) -> Dict[str, int]:
    """Copy source files into `dst_repo`, scrubbing EVERY held-out function (word boundary) and
    every held-out errmsg/comment (exact + whitespace-flexible), then programmatically verify 0 leaks."""
    if dst_repo.exists():
        shutil.rmtree(dst_repo)
    dst_repo.mkdir(parents=True)

    code_exts = {
        ".c", ".h", ".cc", ".cpp", ".hpp", ".py", ".go", ".rs",
        ".ts", ".tsx", ".js", ".jsx", ".java", ".kt", ".rb", ".sql", ".sh",
    }
    fn_raws = sorted({e["raw"].strip() for e in heldout_items if e.get("kind") == "function" and len(e["raw"].strip()) >= 3}, key=len, reverse=True)
    str_raws = sorted({e["raw"].strip() for e in heldout_items if e.get("kind") != "function" and len(e["raw"].strip()) >= 6}, key=len, reverse=True)

    fn_set = set(fn_raws)
    ident_re = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")

    # Anchor-indexed exact + whitespace-flexible string patterns for O(1) prefiltering
    str_by_anchor: Dict[str, List[Tuple[str, re.Pattern]]] = defaultdict(list)
    str_fallback: List[Tuple[str, re.Pattern]] = []
    for s in str_raws:
        toks = sorted(set(re.findall(r"[A-Za-z0-9_]{5,}", s)), key=len, reverse=True)
        wp = re.compile(r"\s+".join(re.escape(tok) for tok in s.split()))
        if toks:
            str_by_anchor[toks[0]].append((s, wp))
        else:
            str_fallback.append((s, wp))

    def _fn_repl(m: re.Match) -> str:
        return " " if m.group(0) in fn_set else m.group(0)

    copied = scrubbed_files = fn_hits = str_hits = 0
    for dp, dns, fns in os.walk(src_repo):
        dns[:] = [d for d in dns if d not in skip_dirs and not d.startswith(".")]
        for fn in fns:
            fp = Path(dp) / fn
            if fp.suffix.lower() not in code_exts:
                continue
            rel = fp.relative_to(src_repo)
            out_fp = dst_repo / rel
            out_fp.parent.mkdir(parents=True, exist_ok=True)
            txt = fp.read_text(encoding="utf-8", errors="ignore")
            h1 = h2 = 0
            # Fast identifier scan: only run replacement if file contains any held-out function identifier
            fwords = set(ident_re.findall(txt))
            if fn_set and (fwords & fn_set):
                before_n = sum(1 for m in ident_re.finditer(txt) if m.group(0) in fn_set)
                txt = ident_re.sub(_fn_repl, txt)
                h1 += before_n
            # Anchor-prefiltered literal + whitespace-flexible string scrub
            cands = list(str_fallback)
            for w in fwords:
                if w in str_by_anchor:
                    cands.extend(str_by_anchor[w])
            for s_lit, wp in cands:
                if s_lit in txt:
                    cnt = txt.count(s_lit)
                    txt = txt.replace(s_lit, " ")
                    h2 += cnt
                txt, n = wp.subn(" ", txt)
                h2 += n
            if h1 + h2 > 0:
                scrubbed_files += 1
                fn_hits += h1
                str_hits += h2
            out_fp.write_text(txt, encoding="utf-8")
            copied += 1

    # Strict programmatic leak verification (fast set + literal check)
    fn_leaks = str_leaks = 0
    for dp, _, fns in os.walk(dst_repo):
        for fn in fns:
            txt = (Path(dp) / fn).read_text(encoding="utf-8", errors="ignore")
            fwords = set(ident_re.findall(txt))
            if fn_set and (fwords & fn_set):
                fn_leaks += 1
            for w in fwords:
                if w in str_by_anchor:
                    for s_lit, _ in str_by_anchor[w]:
                        if s_lit in txt:
                            str_leaks += 1
                            break
            for s_lit, _ in str_fallback:
                if s_lit in txt:
                    str_leaks += 1
                    break
    assert fn_leaks == 0 and str_leaks == 0, f"LEAK DETECTED in {dst_repo}: fn={fn_leaks}, str={str_leaks}"
    return {
        "files_copied": copied,
        "scrubbed_files": scrubbed_files,
        "fn_hits": fn_hits,
        "str_hits": str_hits,
        "fn_leaks": fn_leaks,
        "str_leaks": str_leaks,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repos-dir", type=Path, default=Path("repos"), help="Dir with clones: postgres, cpython, prometheus, tokio")
    ap.add_argument("--data-dir", type=Path, default=Path("bench/locator/data"))
    ap.add_argument("--work-dir", type=Path, default=Path("bench/locator/work"))
    ap.add_argument("--existing-bench-data", type=Path, default=Path("bench/locator/data"))
    args = ap.parse_args()

    args.data_dir.mkdir(parents=True, exist_ok=True)
    args.work_dir.mkdir(parents=True, exist_ok=True)
    skip_dirs = {".git", "vendor", "node_modules", "target", "dist", "build", "testdata", "__pycache__", ".venv", "venv"}

    # 1. Build Prometheus (Go) frozen eval set (300 queries)
    prom_root = args.repos_dir / "prometheus"
    prom_files, prom_raw = extract_repo_items(prom_root, {".go"}, GO_FN_RE, GO_ERR_RE, GO_CMT_RE, to_prom_sub, skip_dirs)
    prom_test, prom_train = sample_frozen_test(prom_raw, n_per_kind=100, seed=20261207)
    prom_classes = sorted({f["label"] for f in prom_files})
    prom_test_json = json.dumps(prom_test, indent=2) + "\n"
    prom_sha = hashlib.sha256(prom_test_json.encode()).hexdigest()
    (args.data_dir / "prom_test.json").write_text(prom_test_json)
    (args.data_dir / "prom_files.json").write_text(json.dumps(prom_files))
    (args.data_dir / "prom_train_items.json").write_text(json.dumps(prom_train))
    prom_meta = {
        "repo": "prometheus/prometheus",
        "tag": "v3.2.1",
        "commit": git_head(prom_root),
        "language": "go",
        "num_classes": len(prom_classes),
        "classes": prom_classes,
        "num_files": len(prom_files),
        "num_test": len(prom_test),
        "num_train_items": len(prom_train),
        "test_by_kind": dict(Counter(e["kind"] for e in prom_test)),
        "test_sha256": prom_sha,
    }
    (args.data_dir / "prom_meta.json").write_text(json.dumps(prom_meta, indent=2) + "\n")
    print(f"Prometheus FROZEN: {len(prom_test)} queries across {len(prom_classes)} classes, sha256={prom_sha[:16]}", flush=True)

    # 2. Build Tokio (Rust) frozen eval set (300 queries)
    tok_root = args.repos_dir / "tokio"
    tok_files, tok_raw = extract_repo_items(tok_root, {".rs"}, RS_FN_RE, RS_ERR_RE, RS_CMT_RE, to_tokio_sub, skip_dirs)
    tok_test, tok_train = sample_frozen_test(tok_raw, n_per_kind=100, seed=20261208)
    tok_classes = sorted({f["label"] for f in tok_files})
    tok_test_json = json.dumps(tok_test, indent=2) + "\n"
    tok_sha = hashlib.sha256(tok_test_json.encode()).hexdigest()
    (args.data_dir / "tokio_test.json").write_text(tok_test_json)
    (args.data_dir / "tokio_files.json").write_text(json.dumps(tok_files))
    (args.data_dir / "tokio_train_items.json").write_text(json.dumps(tok_train))
    tok_meta = {
        "repo": "tokio-rs/tokio",
        "tag": "tokio-1.44.1",
        "commit": git_head(tok_root),
        "language": "rust",
        "num_classes": len(tok_classes),
        "classes": tok_classes,
        "num_files": len(tok_files),
        "num_test": len(tok_test),
        "num_train_items": len(tok_train),
        "test_by_kind": dict(Counter(e["kind"] for e in tok_test)),
        "test_sha256": tok_sha,
    }
    (args.data_dir / "tokio_meta.json").write_text(json.dumps(tok_meta, indent=2) + "\n")
    print(f"Tokio FROZEN: {len(tok_test)} queries across {len(tok_classes)} classes, sha256={tok_sha[:16]}", flush=True)

    # 3. Copy existing PG + CPython frozen data into data_dir for self-containment
    for fname in ("pg_dev.json", "pg_test29.json", "pg_test218.json", "pg_meta.json", "pg_realistic_nl.json", "cpy_test.json", "cpy_meta.json"):
        src = args.existing_bench_data / fname
        if src.exists() and src.resolve() != (args.data_dir / fname).resolve():
            shutil.copy2(src, args.data_dir / fname)
    for fname in ("pg_files.json", "pg_train_items.json", "cpy_files.json", "cpy_train_items.json"):
        src = args.existing_bench_data / fname
        if src.exists() and src.resolve() != (args.data_dir / fname).resolve():
            shutil.copy2(src, args.data_dir / fname)

    # 4. Build strictly redacted copies of all 4 EVAL repos
    pg_held = (
        json.loads((args.data_dir / "pg_dev.json").read_text())
        + json.loads((args.data_dir / "pg_test29.json").read_text())
        + json.loads((args.data_dir / "pg_test218.json").read_text())
    )
    cpy_held = json.loads((args.data_dir / "cpy_test.json").read_text())

    stats = {
        "postgres": redact_repo_strict(args.repos_dir / "postgres", args.work_dir / "postgres_redacted", pg_held, skip_dirs),
        "cpython": redact_repo_strict(args.repos_dir / "cpython", args.work_dir / "cpython_redacted", cpy_held, skip_dirs),
        "prometheus": redact_repo_strict(prom_root, args.work_dir / "prometheus_redacted", prom_test, skip_dirs),
        "tokio": redact_repo_strict(tok_root, args.work_dir / "tokio_redacted", tok_test, skip_dirs),
    }
    (args.work_dir / "redaction_audit.json").write_text(json.dumps(stats, indent=2) + "\n")
    print("Redaction audit (ALL 4 EVAL REPOS, 0 leaks verified):", json.dumps(stats, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
