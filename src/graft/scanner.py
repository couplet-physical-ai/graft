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
    re.compile(r"^\s*class\s+([A-Za-z_][A-Za-z0-9_]*)\b"),
    re.compile(r"^\s*(?:export\s+)?(?:async\s+)?function\s+([A-Za-z_][A-Za-z0-9_]*)\s*\("),
    re.compile(r"^\s*(?:pub\s+)?(?:async\s+)?fn\s+([A-Za-z_][A-Za-z0-9_]*)\s*[<(]"),
    re.compile(r"^\s*func\s+(?:\([^)]*\)\s*)?([A-Za-z_][A-Za-z0-9_]*)\s*\("),
    re.compile(r"^\s*(?:pub\s+)?struct\s+([A-Za-z_][A-Za-z0-9_]*)\b"),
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
            routes: List[str] = []
            first_doc_line = ""

            for line in lines:
                stripped = line.strip()
                if not _is_comment_line(stripped, lang):
                    sloc += 1
                if not first_doc_line and len(stripped) > 12:
                    if stripped.startswith(('"""', "'''", "# ", "// ", "/// ")):
                        cand = stripped.lstrip("#/\"' ").rstrip("\"' ").strip()
                        if len(cand) >= 8:
                            first_doc_line = cand[:140]
                for pat in _SYMBOL_PATTERNS:
                    m = pat.match(line)
                    if m:
                        sym = m.group(1)
                        if sym not in symbols:
                            symbols.append(sym)
                        break
                rm = _ROUTE_RE.search(line)
                if rm:
                    route = rm.group(1)
                    if route not in routes:
                        routes.append(route)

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
                    symbols=symbols[:24],
                    routes=routes[:12],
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


def build_repo_training_examples(
    scan: RepoScan,
    max_classes: int = 32,
) -> Tuple[List[str], List[Dict[str, str]], Dict[str, Dict[str, object]]]:
    """Generate clean structured support examples from a scanned repository.

    Selects the highest-signal source modules (up to `max_classes`) as routing/localization
    targets and synthesizes multiple complementary views per file (path, symbols, routes,
    doc summary, code snippet) so the closed-form Ridge compiler learns sharp semantic +
    structural boundaries with zero gradient steps.
    """
    # Prioritize code files by SLOC + symbol richness; fall back to markdown/config if needed
    code_files = [f for f in scan.files if f.language not in ("json", "markdown", "yaml", "toml")]
    candidates = code_files if len(code_files) >= 2 else list(scan.files)
    if not candidates:
        raise ValueError(f"No supported source files found under {scan.root_path}")

    ranked = sorted(
        candidates,
        key=lambda f: (len(f.symbols) * 12 + len(f.routes) * 20 + f.sloc, f.rel_path),
        reverse=True,
    )[:max_classes]
    # Keep deterministic alphabetical class order
    selected = sorted(ranked, key=lambda f: f.rel_path)

    classes = [f.rel_path for f in selected]
    support: List[Dict[str, str]] = []
    class_meta: Dict[str, Dict[str, object]] = {}

    for f in selected:
        stem = Path(f.rel_path).stem
        sym_str = ", ".join(f.symbols[:12]) if f.symbols else stem
        route_str = ", ".join(f.routes[:8])
        class_meta[f.rel_path] = {
            "language": f.language,
            "sloc": f.sloc,
            "symbols": f.symbols[:12],
            "routes": f.routes[:8],
            "summary": f.summary,
        }

        # Multi-view support examples per module for clean ridge generalization
        support.append({
            "query": f"Where is {f.rel_path} implemented? Module {stem} ({f.language}) defines {sym_str}.",
            "label": f.rel_path,
        })
        if f.symbols:
            support.append({
                "query": f"Which file defines functions or classes {sym_str}? ({f.language} module {stem})",
                "label": f.rel_path,
            })
        if f.routes:
            support.append({
                "query": f"Which file handles API routes {route_str} in {scan.repo_name}?",
                "label": f.rel_path,
            })
        if f.summary:
            support.append({
                "query": f"Find the module responsible for: {f.summary}",
                "label": f.rel_path,
            })
        if f.snippet:
            support.append({
                "query": f"Code context in {f.language}: {f.snippet}",
                "label": f.rel_path,
            })

    return classes, support, class_meta
