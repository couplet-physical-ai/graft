"""Fast repository SLOC & structure scanner for Graft.

Walks any local repository (respecting standard ignore patterns), counts real non-blank
source lines of code (SLOC), extracts symbols/routes/entrypoints/patterns per module,
and builds compact training examples for zero-backprop specialist compilation.
"""
from __future__ import annotations

import os
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Sequence, Set, Tuple

CODE_EXTENSIONS: Dict[str, str] = {
    ".py": "python",
    ".ts": "typescript",
    ".tsx": "typescript",
    ".js": "javascript",
    ".jsx": "javascript",
    ".rs": "rust",
    ".go": "go",
    ".c": "c",
    ".h": "c",
    ".cc": "cpp",
    ".cpp": "cpp",
    ".hpp": "cpp",
    ".java": "java",
    ".kt": "kotlin",
    ".swift": "swift",
    ".rb": "ruby",
    ".sql": "sql",
    ".sh": "shell",
    ".toml": "toml",
    ".yaml": "yaml",
    ".yml": "yaml",
    ".json": "json",
    ".md": "markdown",
}

SKIP_DIRS: Set[str] = {
    ".git",
    ".hg",
    ".svn",
    ".venv",
    "venv",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    "node_modules",
    "dist",
    "build",
    "target",
    ".next",
    ".nuxt",
    ".tox",
    ".eggs",
    "vendor",
    ".idea",
    ".vscode",
    "coverage",
    "htmlcov",
}

_SYMBOL_PATTERNS = (
    re.compile(r"^\s*(?:async\s+)?def\s+([A-Za-z_][A-Za-z0-9_]*)\s*\("),
    re.compile(r"^\s*(?:export\s+)?(?:abstract\s+)?class\s+([A-Za-z_][A-Za-z0-9_]*)\b"),
    re.compile(r"^\s*(?:export\s+)?(?:default\s+)?(?:async\s+)?function\s+([A-Za-z_][A-Za-z0-9_]*)\s*[<(]"),
    re.compile(r"^\s*export\s+(?:const|let|type|interface|enum)\s+([A-Za-z_][A-Za-z0-9_]*)\b"),
    re.compile(r"^\s*(?:pub\s+)?(?:async\s+)?fn\s+([A-Za-z_][A-Za-z0-9_]*)\s*[<(]"),
    re.compile(r"^\s*func\s+(?:\([^)]*\)\s*)?([A-Za-z_][A-Za-z0-9_]*)\s*\("),
    re.compile(r"^\s*(?:pub\s+)?(?:struct|enum|trait)\s+([A-Za-z_][A-Za-z0-9_]*)\b"),
    # C / C++ top-level function definitions (column 0, PostgreSQL / K&R / GNU style)
    re.compile(r"^(?:static\s+|inline\s+|extern\s+)*(?:[A-Za-z_][A-Za-z0-9_*\s]{0,40}\s+\*?)?([A-Za-z_][A-Za-z0-9_]{3,})\s*\([^;{}]*\)\s*(?:\{|$)"),
)

_C_MULTILINE_FUNC_RE = re.compile(
    r"^(?:static\s+|extern\s+|inline\s+|PyAPI_FUNC\([^)]+\)\s+)?[A-Za-z_][A-Za-z0-9_*\s]*\n([A-Za-z_][A-Za-z0-9_]{4,})\s*\(",
    re.M,
)

_C_BLOCK_CMT_RE = re.compile(r"/\*\s*\n\s*\*\s*([A-Za-z][^\n]{20,120})")
_PY_DOC_RE = re.compile(r'^\s+"""([A-Za-z][^"\n]{20,120})', re.M)
_ERRMSG_RE = re.compile(
    r"""(?:throw\s+new\s+\w*Error|raise\s+\w*(?:Error|Exception)|errmsg\w*|errdetail\w*|elog|PyErr_(?:SetString|Format)|logger\.(?:error|warn|warning)|console\.error)\s*\([^"'\n`]{0,30}["'`]([^"'`\n]{10,120})["'`]""",
    re.IGNORECASE,
)

_BAD_COMMENTS = (
    "copyright",
    "spdx-license",
    "licensed under",
    "all rights reserved",
    "identification",
    "portions copyright",
    "permission to use",
    "this file is",
)

_ROUTE_RE = re.compile(
    r"""(?:@(?:app|router)\.(?:get|post|put|patch|delete|websocket)|route\s*\()\s*\(?\s*["']([^"']+)["']""",
    re.IGNORECASE,
)


@dataclass
class FileEntry:
    rel_path: str
    language: str
    sloc: int
    total_lines: int
    size_bytes: int
    symbols: List[str] = field(default_factory=list)
    routes: List[str] = field(default_factory=list)
    errmsgs: List[str] = field(default_factory=list)
    comments: List[str] = field(default_factory=list)
    summary: str = ""
    snippet: str = ""


@dataclass
class RepoScan:
    repo_name: str
    root_path: str
    file_count: int
    total_sloc: int
    total_lines: int
    total_bytes: int
    scan_ms: float
    languages: Dict[str, int]
    files: List[FileEntry]

    @property
    def ksloc(self) -> float:
        return self.total_sloc / 1000.0

    @property
    def estimated_prompt_tokens(self) -> int:
        # Standard ~3.7 chars/token estimate for source code when pasted into a frontier prompt
        return max(128, int(self.total_bytes / 3.7))

    def to_summary_dict(self) -> Dict[str, object]:
        return {
            "repo_name": self.repo_name,
            "root_path": self.root_path,
            "file_count": self.file_count,
            "total_sloc": self.total_sloc,
            "total_lines": self.total_lines,
            "total_bytes": self.total_bytes,
            "ksloc": round(self.ksloc, 3),
            "scan_ms": round(self.scan_ms, 2),
            "estimated_prompt_tokens": self.estimated_prompt_tokens,
            "languages": self.languages,
        }


def _is_comment_line(stripped: str, lang: str) -> bool:
    if not stripped:
        return True
    if lang in ("python", "ruby", "shell", "yaml", "toml"):
        return stripped.startswith("#")
    if lang in ("typescript", "javascript", "rust", "go", "c", "cpp", "java", "kotlin", "swift"):
        return stripped.startswith("//") or stripped.startswith("/*") or stripped.startswith("*")
    if lang == "sql":
        return stripped.startswith("--")
    return False


def scan_repo(
    repo_path: str | os.PathLike[str],
    max_file_bytes: int = 512_000,
    include_docs: bool = True,
) -> RepoScan:
    """Scan a repository directory and return exact files, SLOC, symbols, routes, and timing."""
    t0 = time.perf_counter()
    root = Path(repo_path).resolve()
    if not root.exists():
        raise FileNotFoundError(f"Repository path does not exist: {root}")
    if not root.is_dir():
        raise NotADirectoryError(f"Expected a directory path, got file: {root}")

    entries: List[FileEntry] = []
    lang_sloc: Dict[str, int] = {}
    total_sloc = 0
    total_lines = 0
    total_bytes = 0

    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(
            d for d in dirnames if d not in SKIP_DIRS and not d.startswith(".")
        )
        for fname in sorted(filenames):
            fpath = Path(dirpath) / fname
            ext = fpath.suffix.lower()
            if ext not in CODE_EXTENSIONS:
                continue
            lang = CODE_EXTENSIONS[ext]
            if not include_docs and lang == "markdown":
                continue
            try:
                st = fpath.stat()
            except OSError:
                continue
            if st.st_size == 0 or st.st_size > max_file_bytes:
                continue
            try:
                raw_text = fpath.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue

            lines = raw_text.splitlines()
            sloc = 0
            symbols: List[str] = []
            seen_syms: Set[str] = set()
            routes: List[str] = []
            errmsgs: List[str] = []
            comments: List[str] = []
            first_doc_line = ""
            _bad_syms = {"if", "for", "while", "switch", "return", "sizeof", "else", "catch", "goto", "case"}

            for line in lines:
                stripped = line.strip()
                if not _is_comment_line(stripped, lang):
                    sloc += 1
                if not first_doc_line and len(stripped) > 12:
                    if stripped.startswith(('"""', "'''", "# ", "// ", "/// ", "* ")):
                        cand = stripped.lstrip("#/\"'* ").rstrip("\"'* ").strip()
                        if len(cand) >= 10 and not any(b in cand.lower() for b in _BAD_COMMENTS):
                            first_doc_line = cand[:140]
                for pat in _SYMBOL_PATTERNS:
                    m = pat.match(line)
                    if m:
                        sym = m.group(1)
                        if sym not in _bad_syms and sym not in seen_syms:
                            seen_syms.add(sym)
                            symbols.append(sym)
                        break
                rm = _ROUTE_RE.search(line)
                if rm:
                    route = rm.group(1)
                    if route not in routes:
                        routes.append(route)
                em = _ERRMSG_RE.search(line)
                if em:
                    msg = em.group(1).strip()
                    if msg and not msg.startswith("%") and msg not in errmsgs and len(errmsgs) < 64:
                        errmsgs.append(msg)

            # Multiline C/C++ function definitions & rich comments/docstrings
            if lang in ("c", "cpp"):
                for m in _C_MULTILINE_FUNC_RE.finditer(raw_text):
                    sym = m.group(1)
                    if sym not in _bad_syms and sym not in seen_syms:
                        seen_syms.add(sym)
                        symbols.append(sym)
                seen_c: Set[str] = set()
                for m in _C_BLOCK_CMT_RE.finditer(raw_text):
                    c = m.group(1).strip(" *")
                    low = c.lower()
                    if len(c) >= 22 and c not in seen_c and not any(b in low for b in _BAD_COMMENTS):
                        if not re.match(r"^[a-zA-Z0-9_.-]+\.[ch]\b", c):
                            seen_c.add(c)
                            comments.append(c)
            elif lang == "python":
                seen_c = set()
                for m in _PY_DOC_RE.finditer(raw_text):
                    c = m.group(1).strip()
                    low = c.lower()
                    if len(c) >= 20 and c not in seen_c and not any(b in low for b in _BAD_COMMENTS):
                        seen_c.add(c)
                        comments.append(c)

            rel = fpath.relative_to(root).as_posix()
            snippet = " ".join(
                ln.strip() for ln in lines[:24] if ln.strip()
            )[:320]
            entries.append(
                FileEntry(
                    rel_path=rel,
                    language=lang,
                    sloc=sloc,
                    total_lines=len(lines),
                    size_bytes=st.st_size,
                    symbols=symbols[:512],
                    routes=routes[:32],
                    errmsgs=errmsgs[:128],
                    comments=comments[:256],
                    summary=first_doc_line,
                    snippet=snippet,
                )
            )
            total_sloc += sloc
            total_lines += len(lines)
            total_bytes += st.st_size
            lang_sloc[lang] = lang_sloc.get(lang, 0) + sloc

    scan_ms = (time.perf_counter() - t0) * 1000.0
    return RepoScan(
        repo_name=root.name,
        root_path=str(root),
        file_count=len(entries),
        total_sloc=total_sloc,
        total_lines=total_lines,
        total_bytes=total_bytes,
        scan_ms=scan_ms,
        languages=dict(sorted(lang_sloc.items(), key=lambda kv: (-kv[1], kv[0]))),
        files=entries,
    )


def _humanize_ident(ident: str) -> str:
    """Turn snake_case / camelCase / kebab-case identifiers into readable words for natural-language queries."""
    s = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", ident)
    s = re.sub(r"[_\-/.]+", " ", s)
    return " ".join(s.lower().split())


def _subsystem_key(rel_path: str, depth: int = 2) -> str:
    parts = rel_path.split("/")
    if len(parts) <= 1:
        return parts[0]
    dir_parts = parts[:-1]
    return "/".join(dir_parts[: max(1, depth)])


def _auto_subsystem_key(
    rel_path: str,
    *,
    depth: int = 2,
    split_dirs: Set[str] | None = None,
    collapsed_prefixes: Set[str] | None = None,
) -> str:
    parts = rel_path.split("/")
    if len(parts) <= 1:
        return parts[0]
    dir_parts = parts[:-1]
    if collapsed_prefixes and dir_parts[0] in collapsed_prefixes:
        return dir_parts[0]
    base = "/".join(dir_parts[: max(1, depth)])
    if split_dirs and base in split_dirs and len(dir_parts) > depth:
        return "/".join(dir_parts[: depth + 1])
    return base


def _resolve_auto_subsystem_layout(candidates: Sequence[FileEntry], max_classes: int) -> Tuple[int, Set[str], Set[str]]:
    """Choose balanced directory grouping automatically for large repos.

    1. Starts at depth=2 (e.g., `src/backend`, `src/bin`, `contrib/pgcrypto`).
    2. If depth=2 exceeds `max_classes`, collapses any top-level directory that fans out into
       many tiny plugin/extension subdirectories (e.g., `contrib/*` with 50+ small extensions)
       back to depth=1 (`contrib`) so major core subsystems are never crowded out.
    3. Splits any mega-directory holding >=20% of code files (e.g., `src/backend` in PostgreSQL)
       one level deeper (`src/backend/access`, `src/backend/executor`, ...) while staying within `max_classes`.
    """
    depth = 2
    by_d2: Dict[str, int] = {}
    children_of_d1: Dict[str, Set[str]] = {}
    for f in candidates:
        parts = f.rel_path.split("/")
        if len(parts) > 1:
            d1 = parts[0]
            d2 = "/".join(parts[:-1][:2])
            by_d2[d2] = by_d2.get(d2, 0) + 1
            children_of_d1.setdefault(d1, set()).add(d2)
        else:
            by_d2[parts[0]] = by_d2.get(parts[0], 0) + 1

    collapsed_prefixes: Set[str] = set()
    # Collapse high-fanout plugin directories if needed to make room for splitting mega-directories
    for d1, kids in sorted(children_of_d1.items(), key=lambda kv: -len(kv[1])):
        if len(kids) >= 24:
            # Check average files per child; plugin dirs have many tiny children
            avg_files = sum(by_d2[k] for k in kids) / max(1, len(kids))
            if avg_files < 20.0:
                collapsed_prefixes.add(d1)

    # Recompute group counts after collapsing plugin prefixes
    eff_counts: Dict[str, int] = {}
    for f in candidates:
        k = _auto_subsystem_key(f.rel_path, depth=depth, collapsed_prefixes=collapsed_prefixes)
        eff_counts[k] = eff_counts.get(k, 0) + 1

    total = max(1, len(candidates))
    split_dirs: Set[str] = set()
    cur_groups = len(eff_counts)
    for d2, cnt in sorted(eff_counts.items(), key=lambda kv: -kv[1]):
        if d2 in collapsed_prefixes or "/" not in d2:
            continue
        if cnt / total >= 0.18:
            sub_set = {
                "/".join(f.rel_path.split("/")[:-1][: depth + 1])
                for f in candidates
                if _auto_subsystem_key(f.rel_path, depth=depth, collapsed_prefixes=collapsed_prefixes) == d2
                and len(f.rel_path.split("/")[:-1]) > depth
            }
            if len(sub_set) >= 2 and (cur_groups - 1 + len(sub_set)) <= max_classes:
                split_dirs.add(d2)
                cur_groups = cur_groups - 1 + len(sub_set)
    return depth, split_dirs, collapsed_prefixes


def build_repo_training_examples(
    scan: RepoScan,
    max_classes: int = 64,
    *,
    group_by: str = "auto",
    subsystem_depth: int = 2,
    max_views_per_class: int = 8192,
) -> Tuple[List[str], List[Dict[str, str]], Dict[str, Dict[str, object]]]:
    """Generate format-matched support examples from a scanned repository.

    Modes:
      - `group_by="auto"` (default): uses file-level classes for repos up to `max_classes` code files,
        and automatically switches to directory subsystem grouping for larger repos (covering 100% of
        the repository instead of truncating to 32 files).
      - `group_by="file"`: indexes up to `max_classes` highest-signal source files.
      - `group_by="subsystem"`: groups all source files by directory prefix (up to `subsystem_depth`),
        covering 100% of a large repository with up to `max_classes` subsystem classes.

    Every view places the discriminative content cleanly to align with retrieval embedding encoders
    and lexical BM25 tokenization.
    """
    code_files = [f for f in scan.files if f.language not in ("json", "markdown", "yaml", "toml")]
    candidates = code_files if len(code_files) >= 2 else list(scan.files)
    if not candidates:
        raise ValueError(f"No supported source files found under {scan.root_path}")

    resolved_group_by = group_by
    split_dirs: Set[str] = set()
    collapsed_prefixes: Set[str] = set()
    eff_depth = subsystem_depth
    if group_by == "auto":
        if len(candidates) > max_classes:
            resolved_group_by = "subsystem"
            eff_depth, split_dirs, collapsed_prefixes = _resolve_auto_subsystem_layout(candidates, max_classes)
        else:
            resolved_group_by = "file"

    if resolved_group_by == "subsystem":
        grouped: Dict[str, List[FileEntry]] = {}
        for f in candidates:
            key = _auto_subsystem_key(
                f.rel_path,
                depth=eff_depth,
                split_dirs=split_dirs,
                collapsed_prefixes=collapsed_prefixes,
            )
            grouped.setdefault(key, []).append(f)
        ranked_groups = sorted(
            grouped.items(),
            key=lambda kv: (sum(x.sloc + len(x.symbols) * 12 for x in kv[1]), kv[0]),
            reverse=True,
        )[:max_classes]
        selected_groups = sorted(ranked_groups, key=lambda kv: kv[0])
        classes = [k for k, _ in selected_groups]
        support: List[Dict[str, str]] = []
        class_meta: Dict[str, Dict[str, object]] = {}

        for sub, flist in selected_groups:
            all_syms: List[Tuple[str, str]] = []
            seen_s: Set[str] = set()
            all_routes: List[str] = []
            all_errs: List[Tuple[str, str]] = []
            seen_e: Set[str] = set()
            all_cmts: List[Tuple[str, str]] = []
            seen_c: Set[str] = set()
            all_docs: List[str] = []
            for f in flist:
                file_label = f.rel_path
                for s in f.symbols:
                    if s not in seen_s:
                        seen_s.add(s)
                        all_syms.append((s, file_label))
                for r in f.routes:
                    if r not in all_routes:
                        all_routes.append(r)
                for e in f.errmsgs:
                    if e not in seen_e:
                        seen_e.add(e)
                        all_errs.append((e, file_label))
                for c in f.comments:
                    if c not in seen_c:
                        seen_c.add(c)
                        all_cmts.append((c, file_label))
                if f.summary and f.summary not in all_docs:
                    all_docs.append(f.summary)

            class_meta[sub] = {
                "file_count": len(flist),
                "sloc": sum(f.sloc for f in flist),
                "symbols": [s for s, _ in all_syms[:12]],
                "routes": all_routes[:8],
                "summary": all_docs[0] if all_docs else "",
            }

            # Keep clean symmetric views matching natural query forms (symbols, errmsgs, comments, stems).
            # Attach source `file` metadata so `--train` can train a joint hierarchical file + subsystem head!
            # Keep raw symbols unmodified so query & support distributions match cleanly!
            views: List[Tuple[str, str]] = [
                (f"{sub} {_humanize_ident(sub)}", ""),
            ]
            for f in flist[: min(128, max(8, max_views_per_class // 24))]:
                stem = Path(f.rel_path).stem
                views.append((stem, f.rel_path))
            for s, fp_s in all_syms:
                views.append((s, fp_s))
            for r in all_routes[:32]:
                views.append((r, ""))
            for e, fp_e in all_errs:
                views.append((e, fp_e))
            for c, fp_c in all_cmts:
                views.append((c, fp_c))
            for d in all_docs[:64]:
                views.append((d, ""))

            if len(views) > max_views_per_class:
                step = len(views) / float(max_views_per_class)
                views = [views[int(i * step)] for i in range(max_views_per_class)]
            for q, fp_q in views:
                rec: Dict[str, str] = {"query": q, "label": sub}
                if fp_q:
                    rec["file"] = fp_q
                support.append(rec)

        return classes, support, class_meta

    ranked = sorted(
        candidates,
        key=lambda f: (len(f.symbols) * 12 + len(f.routes) * 20 + f.sloc, f.rel_path),
        reverse=True,
    )[:max_classes]
    selected = sorted(ranked, key=lambda f: f.rel_path)

    classes = [f.rel_path for f in selected]
    support = []
    class_meta = {}

    for f in selected:
        stem = Path(f.rel_path).stem
        sym_str = ", ".join(f.symbols[:10]) if f.symbols else stem
        route_str = ", ".join(f.routes[:6])
        class_meta[f.rel_path] = {
            "language": f.language,
            "sloc": f.sloc,
            "symbols": f.symbols[:12],
            "routes": f.routes[:8],
            "summary": f.summary,
        }

        views = [
            f"Where is {f.rel_path} ({_humanize_ident(stem)}) implemented?",
            f"Which {f.language} file handles {_humanize_ident(stem)}?",
        ]
        # Individual short views (content at end for causal last-token pooling)
        for s in f.symbols[:8]:
            views.append(f"Where is {s} defined?")
            views.append(f"Which file handles {_humanize_ident(s)}?")
        if f.symbols:
            views.append(f"Which file defines {sym_str}?")
        for r in f.routes[:4]:
            views.append(f"Which file handles API route {r}?")
        if f.routes:
            views.append(f"Which file handles routes {route_str}?")
        for e in f.errmsgs[:4]:
            views.append(f"Where is this error raised: {e}")
        if f.summary:
            views.append(f"Which file is responsible for: {f.summary}")
        if f.snippet:
            views.append(f"Which {f.language} file contains: {f.snippet[:200]}")

        for q in views[:max_views_per_class]:
            support.append({"query": q, "label": f.rel_path})

    return classes, support, class_meta
