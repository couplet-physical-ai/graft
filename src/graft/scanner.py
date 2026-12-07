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
_SLASH_CMT_RE = re.compile(r"^\s*///?\s+([A-Z][A-Za-z0-9_ ,.;:()'/`-]{22,120})$", re.M)
_ERRMSG_RE = re.compile(
    r"""(?:throw\s+new\s+\w*Error|raise\s+\w*(?:Error|Exception)|errmsg\w*|errdetail\w*|elog|PyErr_(?:SetString|Format)|errors\.New|fmt\.Errorf|errors\.Wrapf?|level\.Error|slog\.Error|http\.Error|panic!|expect|assert!|assert_eq!|io::Error::new|logger\.(?:error|warn|warning)|console\.error)\s*\([^"'\n`]{0,30}["'`]([^"'`\n]{10,120})["'`]""",
    re.IGNORECASE,
)
_INCLUDE_OR_IMPORT_RE = re.compile(
    r"""(?:^\s*#\s*include\s+["<]([^">]+)[">]|^\s*(?:from\s+([A-Za-z0-9_.]+)\s+import|import\s+([A-Za-z0-9_.]+))|^\s*use\s+([A-Za-z0-9_:]+))""",
    re.M,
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
    imports: List[str] = field(default_factory=list)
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

            # Multiline C/C++ function definitions & rich comments/docstrings across C/Python/Go/Rust/TS/JS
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
            elif lang in ("go", "rust", "typescript", "javascript", "java", "kotlin", "swift"):
                seen_c = set()
                for m in _SLASH_CMT_RE.finditer(raw_text):
                    c = m.group(1).strip()
                    low = c.lower()
                    if len(c) >= 24 and c not in seen_c and not any(b in low for b in _BAD_COMMENTS):
                        seen_c.add(c)
                        comments.append(c)

            imports: List[str] = []
            seen_imp: Set[str] = set()
            for m in _INCLUDE_OR_IMPORT_RE.finditer(raw_text):
                imp = next((g for g in m.groups() if g), None)
                if imp and imp not in seen_imp:
                    seen_imp.add(imp)
                    imports.append(imp)
                    if len(imports) >= 24:
                        break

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
                    imports=imports,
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


AUTO_FILE_LEVEL_MAX_FILES = 64

_NO_SPLIT_DIR_NAMES: Set[str] = {
    "test", "tests", "testdata", "fixtures", "examples", "benches",
    "doc", "docs", "documentation", "include", "headers",
}


def partition_auto_subsystems(
    candidates: Sequence[FileEntry],
    max_classes: int = 96,
    *,
    split_factor: float = 2.0,
    min_child_files: int = 3,
    max_depth: int = 4,
) -> Dict[str, List[FileEntry]]:
    """Directory-tree partition covering 100% of files with <= `max_classes` classes.

    0.1.2 default (chosen on DEV splits of PostgreSQL, CPython, Prometheus and Tokio, see bench/locator):
      1. Start from the natural depth-2 directories (`src/backend`, `Lib/asyncio`, `tokio/src`, ...);
         files directly under a top-level dir stay in that dir, root files go to `root`. A top-level
         directory that fans out into >= 24 child dirs averaging < 20 files (plugin umbrellas such as
         `contrib/`, `discovery/`) stays one class.
      2. Refine top-down: repeatedly split the largest group holding more than `split_factor` x the mean
         class size (files / `max_classes`) one directory level deeper (down to `max_depth`). Its direct
         files keep the parent name; child dirs with < `min_child_files` files go to `<parent>/other`.
         Test / doc / header umbrellas (`tests`, `docs`, `include`, ...) are never split.
      3. If more than `max_classes` groups remain, the lowest-mass tail is rolled into `other`.
    No file is ever dropped (0.1.1 silently dropped every group past the 64th).
    """
    from collections import defaultdict

    files = list(candidates)
    n_files = len(files)
    max_classes = max(2, int(max_classes))

    kids_of: Dict[str, Set[str]] = defaultdict(set)
    cnt2: Dict[str, int] = defaultdict(int)
    for f in files:
        dparts = f.rel_path.split("/")[:-1]
        if len(dparts) >= 2:
            kids_of[dparts[0]].add(dparts[1])
            cnt2["/".join(dparts[:2])] += 1
    collapsed = {
        d for d, ks in kids_of.items()
        if len(ks) >= 24 and sum(cnt2[f"{d}/{k}"] for k in ks) / len(ks) < 20
    }

    groups: Dict[Tuple[str, ...], List[FileEntry]] = defaultdict(list)
    for f in files:
        dparts = f.rel_path.split("/")[:-1]
        key = (dparts[0],) if dparts and dparts[0] in collapsed else tuple(dparts[:2])
        groups[key].append(f)
    fixed: Set[Tuple[str, ...]] = {g for g in groups if g and g[0] in collapsed}

    split_at = split_factor * n_files / float(max_classes)
    while True:
        best: Tuple[str, ...] | None = None
        for g, fl in groups.items():
            if g in fixed or len(g) < 2 or len(g) >= max_depth or g[-1].lower() in _NO_SPLIT_DIR_NAMES:
                continue
            if len(fl) < split_at:
                continue
            if best is None or len(fl) > len(groups[best]):
                best = g
        if best is None:
            break
        sub: Dict[Tuple[str, ...], List[FileEntry]] = defaultdict(list)
        direct: List[FileEntry] = []
        for f in groups[best]:
            dp = tuple(f.rel_path.split("/")[:-1])
            (sub[dp[: len(best) + 1]] if len(dp) > len(best) else direct).append(f)
        big = {k: v for k, v in sub.items() if len(v) >= min_child_files}
        small = [f for k, v in sub.items() if len(v) < min_child_files for f in v]
        n_new = len(big) + (1 if direct else 0) + (1 if small else 0)
        if len(big) < 2 or len(groups) - 1 + n_new > max_classes:
            fixed.add(best)
            continue
        del groups[best]
        groups.update(big)
        if direct:
            groups[best] = direct
            fixed.add(best)
        if small:
            groups[best + ("other",)] = small
            fixed.add(best + ("other",))

    named: Dict[str, List[FileEntry]] = {("/".join(g) if g else "root"): fl for g, fl in groups.items()}
    if len(named) > max_classes:
        ranked = sorted(named.items(), key=lambda kv: (-sum(x.sloc + len(x.symbols) * 12 for x in kv[1]), kv[0]))
        named = dict(ranked[: max_classes - 1])
        named["other"] = [f for _, fl in ranked[max_classes - 1 :] for f in fl]
    return dict(sorted(named.items()))


def build_repo_training_examples(
    scan: RepoScan,
    max_classes: int = 96,
    *,
    group_by: str = "auto",
    subsystem_depth: int = 2,
    max_views_per_class: int = 8192,
) -> Tuple[List[str], List[Dict[str, str]], Dict[str, Dict[str, object]]]:
    """Generate format-matched support examples + structure-context views from a scanned repository.

    Modes:
      - `group_by="auto"` (default): uses file-level classes for repos up to `max_classes` code files,
        and automatically switches to adaptive recursive subsystem partitioning for larger repos
        (covering 100% of files cleanly without dropping tail subsystems).
      - `group_by="file"`: indexes up to `max_classes` highest-signal source files.
      - `group_by="subsystem"`: groups all source files by directory prefix (up to `subsystem_depth`),
        rolling any overflow past `max_classes` into `other` so zero files are dropped.
    """
    code_files = [f for f in scan.files if f.language not in ("json", "markdown", "yaml", "toml")]
    candidates = code_files if len(code_files) >= 2 else list(scan.files)
    if not candidates:
        raise ValueError(f"No supported source files found under {scan.root_path}")

    resolved_group_by = group_by
    if group_by == "auto":
        # File-level classes only for small repos (<= 64 files, unchanged from 0.1.1); larger repos use the
        # directory-tree partition with up to `max_classes` (default 96) classes.
        resolved_group_by = "subsystem" if len(candidates) > min(max_classes, AUTO_FILE_LEVEL_MAX_FILES) else "file"

    if resolved_group_by == "subsystem":
        if group_by == "auto":
            grouped = partition_auto_subsystems(candidates, max_classes=max_classes)
        else:
            raw_grouped: Dict[str, List[FileEntry]] = {}
            for f in candidates:
                key = _subsystem_key(f.rel_path, depth=subsystem_depth)
                raw_grouped.setdefault(key, []).append(f)
            if len(raw_grouped) > max_classes:
                ranked = sorted(
                    raw_grouped.items(),
                    key=lambda kv: (sum(x.sloc + len(x.symbols) * 12 for x in kv[1]), kv[0]),
                    reverse=True,
                )
                grouped = dict(ranked[: max_classes - 1])
                grouped["other"] = [f for _, fl in ranked[max_classes - 1 :] for f in fl]
            else:
                grouped = raw_grouped

        selected_groups = sorted(grouped.items(), key=lambda kv: kv[0])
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
            file_profiles: List[Tuple[str, str]] = []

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
                # Round 2 `e1` structure-context file profile: filename stem + top symbols + imports + summary
                stem = Path(f.rel_path).stem
                prof_parts = [stem]
                if f.summary:
                    prof_parts.append(f.summary[:90])
                if f.symbols:
                    prof_parts.append(" ".join(f.symbols[:6]))
                if f.imports:
                    prof_parts.append(" ".join(Path(imp).stem for imp in f.imports[:5]))
                if len(prof_parts) >= 2:
                    file_profiles.append((" ".join(prof_parts)[:220], file_label))

            class_meta[sub] = {
                "file_count": len(flist),
                "sloc": sum(f.sloc for f in flist),
                "symbols": [s for s, _ in all_syms[:12]],
                "routes": all_routes[:8],
                "summary": all_docs[0] if all_docs else "",
                "files": [f.rel_path for f in flist],
            }

            # Keep clean symmetric views matching natural query forms + `e1` structure file profiles
            views: List[Tuple[str, str]] = [
                (f"{sub} {_humanize_ident(sub)}", ""),
            ]
            for f in flist[: min(128, max(8, max_views_per_class // 24))]:
                stem = Path(f.rel_path).stem
                views.append((stem, f.rel_path))
            for prof_txt, fp_p in file_profiles[: min(160, max(16, max_views_per_class // 16))]:
                views.append((prof_txt, fp_p))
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
