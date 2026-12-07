"""Self-supervised localization queries mined from a repository, with strict leave-one-out redaction.

Used by:
  * `graft compile --train` (per-repo listwise reranker fine-tuning, warm-started from the general reranker)
  * `scripts/mine_general_reranker_data.py` style multi-repo mining of the general reranker dataset

Every mined query is a literal that occurs in exactly one class of the repo: a function / method name,
an error-message string, or a source comment. Before any retrieval index is built for packet mining, every
sampled literal is stripped from a temporary mirror of the repo (`redacted_mirror`), so the Stage-1 scores
and evidence snippets the reranker trains on look exactly like those of a genuinely unseen query.
"""
from __future__ import annotations

import random
import re
import shutil
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Set, Tuple

_ERR_RE = re.compile(
    r"""(?:throw\s+new\s+\w*Error|raise\s+\w*(?:Error|Exception)|errmsg\w*|errdetail\w*|elog|PyErr_(?:SetString|Format)|"""
    r"""errors\.New|fmt\.Errorf|errors\.Wrapf?|level\.Error|slog\.Error|panic!|expect|assert!|assert_eq!|io::Error::new|"""
    r"""ERR_raise\w*|die|error|warning|serverLog)\s*\([^"'\n`]{0,35}["'`]([^"'`\n]{16,120})["'`]""",
    re.IGNORECASE,
)
_CMT_SLASH = re.compile(r"^\s*///?\s+([A-Z][A-Za-z0-9_ ,.;:()'/`-]{24,120})$", re.M)
_CMT_BLOCK = re.compile(r"/\*\s*\n\s*\*\s*([A-Z][^\n]{24,120})")
_CMT_HASH = re.compile(r"^\s*#\s+([A-Z][A-Za-z0-9_ ,.;:()'/`-]{24,120})$", re.M)
_CMT_PYDOC = re.compile(r'^\s+"""([A-Z][^"\n]{24,120})', re.M)
_FN_RE = re.compile(
    r"(?:^\s*(?:async\s+)?def\s+([A-Za-z_][A-Za-z0-9_]{4,})\s*\(|"
    r"^\s*(?:pub(?:\([^)]*\))?\s+)?(?:async\s+)?(?:unsafe\s+)?fn\s+([A-Za-z_][A-Za-z0-9_]{4,})\s*[<(]|"
    r"^func\s+(?:\([^)]*\)\s*)?([A-Za-z_][A-Za-z0-9_]{4,})\s*\(|"
    r"^\s*(?:export\s+)?(?:default\s+)?(?:async\s+)?function\s+([A-Za-z_][A-Za-z0-9_]{4,})\s*[<(]|"
    r"^(?:static\s+|extern\s+|inline\s+)?[A-Za-z_][A-Za-z0-9_*\s]*\n([A-Za-z_][A-Za-z0-9_]{5,})\s*\()",
    re.M,
)
_BAD_CMT = (
    "copyright", "licensed", "spdx", "todo", "fixme", "note:", "see ", "http", "this file",
    "generated", "do not edit", "portions copyright", "permission",
)
_BAD_FN = {
    "main", "init", "default", "clone", "drop", "from", "into", "test", "setup", "teardown",
    "render", "close", "reset", "clear", "string", "error",
}
_WORD_RE = re.compile(r"[A-Za-z0-9_]+")
_C_EXT = {".c", ".h", ".cc", ".cpp", ".hpp", ".cxx", ".go", ".rs", ".js", ".jsx", ".ts", ".tsx", ".java", ".kt", ".swift"}


def extract_queries(root: Path, files_by_cls: Dict[int, Sequence[str]]) -> List[Dict[str, Any]]:
    """Extract unique-class (function / errmsg / comment) literals from every file of every class."""
    raw_items: List[Dict[str, Any]] = []
    for c_idx, flist in files_by_cls.items():
        for rel in flist:
            p = root / rel
            try:
                txt = p.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            ext = p.suffix.lower()
            for m in _FN_RE.finditer(txt):
                fn = next((g for g in m.groups() if g), None)
                if fn and fn.lower() not in _BAD_FN and not fn.startswith(("Test", "test_", "Benchmark", "Example")):
                    raw_items.append({"kind": "function", "raw": fn, "cls": int(c_idx), "file": rel})
            for m in _ERR_RE.finditer(txt):
                s = m.group(1).strip()
                if 16 <= len(s) <= 120 and not s.startswith("%"):
                    raw_items.append({"kind": "errmsg", "raw": s, "cls": int(c_idx), "file": rel})
            if ext == ".py":
                cres: Tuple[re.Pattern, ...] = (_CMT_PYDOC, _CMT_HASH)
            elif ext in (".c", ".h", ".cc", ".cpp", ".hpp"):
                cres = (_CMT_BLOCK, _CMT_SLASH)
            elif ext in _C_EXT:
                cres = (_CMT_SLASH, _CMT_BLOCK)
            else:
                cres = (_CMT_HASH,)
            for cre in cres:
                for m in cre.finditer(txt):
                    s = m.group(1).strip(" *")
                    if 24 <= len(s) <= 120 and not any(s.lower().startswith(b) for b in _BAD_CMT):
                        raw_items.append({"kind": "comment", "raw": s, "cls": int(c_idx), "file": rel})

    raw_to_cls: Dict[str, Set[int]] = defaultdict(set)
    for it in raw_items:
        raw_to_cls[it["raw"]].add(it["cls"])
    seen: Set[str] = set()
    uniq: List[Dict[str, Any]] = []
    for it in raw_items:
        r = it["raw"]
        if r not in seen and len(raw_to_cls[r]) == 1:
            seen.add(r)
            uniq.append(it)
    return uniq


def sample_balanced(items: Sequence[Dict[str, Any]], n: int, *, seed: int = 42) -> List[Dict[str, Any]]:
    """Round-robin sample ~n/3 items per kind, stratified across classes."""
    rng = random.Random(seed)
    by_kind: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for it in items:
        by_kind[it["kind"]].append(it)
    picked: List[Dict[str, Any]] = []
    per_k = max(1, n // 3)
    for kind in ("function", "errmsg", "comment"):
        by_c: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
        for it in by_kind.get(kind, []):
            by_c[it["cls"]].append(it)
        for c in by_c:
            rng.shuffle(by_c[c])
        ptr = {c: 0 for c in by_c}
        chosen: List[Dict[str, Any]] = []
        while len(chosen) < per_k:
            prog = False
            for c in sorted(by_c):
                if ptr[c] < len(by_c[c]) and len(chosen) < per_k:
                    chosen.append(by_c[c][ptr[c]])
                    ptr[c] += 1
                    prog = True
            if not prog:
                break
        picked.extend(chosen)
    rng.shuffle(picked)
    return picked


def redacted_mirror(root: Path, rel_files: Iterable[str], literals: Iterable[str], out_root: Path) -> Path:
    """Copy `rel_files` of `root` into `out_root` with every literal in `literals` removed.

    Identifiers are removed on word boundaries; multi-word strings by exact substring. Returns `out_root`.
    """
    if out_root.exists():
        shutil.rmtree(out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    id_set: Set[str] = set()
    str_lits: List[str] = []
    for lit in literals:
        if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", lit):
            id_set.add(lit)
        elif lit.strip():
            str_lits.append(lit)
    # Prefilter multi-word literals by their longest word: a file can only contain the literal if it
    # contains that word, so each file checks only the handful of literals whose key word it has.
    by_word: Dict[str, List[str]] = defaultdict(list)
    for lit in sorted(str_lits, key=len, reverse=True):
        words = _WORD_RE.findall(lit)
        key = max(words, key=len) if words else lit[:8]
        by_word[key].append(lit)
    id_re = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]{3,}\b") if id_set else None

    for rel in rel_files:
        src = root / rel
        dst = out_root / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        try:
            txt = src.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        # Identifiers first, then strings, then identifiers again: removing one literal can splice
        # another literal together (e.g. "unrecognized foo state" -> "unrecognized   state").
        for pass_i in range(3):
            if id_re is not None and pass_i != 1:
                txt = id_re.sub(lambda m: " " if m.group(0) in id_set else m.group(0), txt)
            if by_word and pass_i == 1:
                present = set(_WORD_RE.findall(txt)) & by_word.keys()
                for w in present:
                    for lit in by_word[w]:
                        for _ in range(4):
                            if lit not in txt:
                                break
                            txt = txt.replace(lit, " ")
        dst.write_text(txt, encoding="utf-8")
    return out_root


def count_leaks(mirror_root: Path, rel_files: Iterable[str], literals: Iterable[str]) -> int:
    """Return how many literals still occur verbatim anywhere in the mirror (0 = clean)."""
    ids: Set[str] = set()
    by_word: Dict[str, List[str]] = defaultdict(list)
    for lit in {l for l in literals if l}:
        if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", lit):
            ids.add(lit)
        else:
            words = _WORD_RE.findall(lit)
            by_word[max(words, key=len) if words else lit[:8]].append(lit)
    found: Set[str] = set()
    for rel in rel_files:
        try:
            txt = (mirror_root / rel).read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        toks = set(_WORD_RE.findall(txt))
        found |= ids & toks
        for w in toks & by_word.keys():
            for lit in by_word[w]:
                if lit not in found and lit in txt:
                    found.add(lit)
    return len(found)
