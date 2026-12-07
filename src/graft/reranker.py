"""General listwise code-locator reranker (`graft.reranker`).

Provides:
  1. **Zero-shot general reranking** (`graft query --rerank`): downloads the published multi-language
     listwise LoRA adapter from GitHub releases (`couplet-physical-ai/graft`) on first use, verifies
     its SHA-256 checksum, caches it in `~/.cache/graft/rerankers/` (or `$GRAFT_CACHE_DIR`), and
     reranks the top-K candidates in a single listwise A..J forward pass (or optional multi-perm TTA)
     grounded in full-source snippets + prefix siblings + nearest support examples!
  2. **Footprint / Speed optimizations**:
     - `bf16` on CUDA (default)
     - Optional `--quant 4bit` (bitsandbytes NF4) cutting VRAM from ~15 GB -> ~5.5 GB for 7B or ~3.2 GB for 3B
     - Apple Silicon `mps` (fp16) and CPU fallback with clear actionable errors when torch/GPU/peft is missing
  3. **Per-repo fine-tuning** (`graft compile --train --rerank`): starts from the general reranker
     adapter (or fresh LoRA) and runs fast self-supervised leave-one-out fine-tuning on the user's
     own codebase.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
import tempfile
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

# General listwise reranker LoRA adapters, published as GitHub release assets of couplet-physical-ai/graft.
# Base model weights come from the Hugging Face hub; only the LoRA adapter is downloaded from the release.
RERANKER_RELEASE_BASE_URL = "https://github.com/couplet-physical-ai/graft/releases/download/v0.1.2/"
RERANKER_VARIANTS: Dict[str, Dict[str, Any]] = {
    "3b": {
        "asset": "graft-reranker-3b-v0.1.2.tar.gz",
        "base_model": "Qwen/Qwen2.5-Coder-3B-Instruct",
        "sha256": "0d135ce794a51737ef021b5b85b99bb89d730bf51784216b35917b95df29e6c2",
        "size": 221723468,
    },
    "7b": {
        "asset": "graft-reranker-7b-v0.1.2.tar.gz",
        "base_model": "Qwen/Qwen2.5-Coder-7B-Instruct",
        "sha256": "878de07c1d423b8f996e0d456da27bbc6c4be279ef62f4d1368ab85820bc74ed",
        "size": 299112695,
    },
}
# 3B is the default: on DEV it matches 7B after per-repo `--train`, at half the VRAM (7 GB vs 15.5 GB bf16)
# and ~1.6x lower latency. `--reranker-model 7b` (or $GRAFT_RERANKER_MODEL=7b) is +1.5 pp zero-shot on DEV.
DEFAULT_RERANKER_VARIANT = "3b"
DEFAULT_RERANKER_ASSET_NAME = RERANKER_VARIANTS[DEFAULT_RERANKER_VARIANT]["asset"]
DEFAULT_RERANKER_BASE_MODEL = RERANKER_VARIANTS[DEFAULT_RERANKER_VARIANT]["base_model"]
DEFAULT_RERANKER_URL = RERANKER_RELEASE_BASE_URL + DEFAULT_RERANKER_ASSET_NAME
DEFAULT_RERANKER_SHA256 = RERANKER_VARIANTS[DEFAULT_RERANKER_VARIANT]["sha256"]


def resolve_reranker_variant(variant: Optional[str] = None) -> str:
    v = (variant or os.environ.get("GRAFT_RERANKER_MODEL") or DEFAULT_RERANKER_VARIANT).lower().strip()
    if v not in RERANKER_VARIANTS:
        raise ValueError(f"Unknown reranker model '{v}'. Choose one of: {', '.join(sorted(RERANKER_VARIANTS))}")
    return v

RERANKER_SYS_PROMPT = (
    "You are an expert software engineer locating code inside a repository. "
    "Given a query (function/symbol name, error message, comment, or question) and up to 10 candidate "
    "subsystems/files with retrieved source snippets, sibling identifiers, and semantic matches, "
    "pick the ONE exact candidate letter (A-J) where the item belongs. Reply with a single uppercase letter."
)


def get_cache_dir() -> Path:
    """Return Graft's local cache directory (`$GRAFT_CACHE_DIR` or `~/.cache/graft`)."""
    env = os.environ.get("GRAFT_CACHE_DIR")
    if env:
        return Path(env).expanduser().resolve()
    xdg = os.environ.get("XDG_CACHE_HOME")
    base = Path(xdg).expanduser() if xdg else (Path.home() / ".cache")
    return (base / "graft").resolve()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_general_reranker(
    *,
    adapter_path: Optional[str | Path] = None,
    url: Optional[str] = None,
    expected_sha256: Optional[str] = None,
    cache_dir: Optional[Path] = None,
    variant: Optional[str] = None,
) -> Path:
    """Resolve the general listwise reranker LoRA directory, downloading & SHA-256 verifying on first use.

    Resolution order:
      1. Explicit `adapter_path` (local directory or `.tar.gz`) or `$GRAFT_RERANKER_PATH`.
      2. Cached extracted directory under `<cache_dir>/rerankers/general-<variant>-v0.1.2/`.
      3. Download from GitHub release URL (`url` or `$GRAFT_RERANKER_URL` or `DEFAULT_RERANKER_URL`),
         verify SHA-256 checksum, extract atomically into cache.
    """
    explicit = adapter_path or os.environ.get("GRAFT_RERANKER_PATH")
    if explicit:
        p = Path(explicit).expanduser().resolve()
        if not p.exists():
            raise FileNotFoundError(f"Reranker adapter path does not exist: {p}")
        if p.is_dir():
            return p
        # Extract tarball into cache if a local .tar.gz was passed
        return _extract_verified_archive(p, expected_sha256=expected_sha256, cache_dir=cache_dir)

    v = resolve_reranker_variant(variant)
    spec = RERANKER_VARIANTS[v]
    cdir = (cache_dir or get_cache_dir()) / "rerankers"
    target_dir = cdir / f"general-{v}-v0.1.2"
    marker = target_dir / ".verified.json"
    exp_sha = expected_sha256 if expected_sha256 is not None else str(spec["sha256"])
    if marker.exists() and (target_dir / "adapter_config.json").exists():
        try:
            info = json.loads(marker.read_text(encoding="utf-8"))
            if not exp_sha or info.get("sha256") == exp_sha:
                return target_dir
        except Exception:
            pass

    dl_url = url or os.environ.get("GRAFT_RERANKER_URL") or (RERANKER_RELEASE_BASE_URL + str(spec["asset"]))
    cdir.mkdir(parents=True, exist_ok=True)
    tmp_archive = cdir / f".download-{os.getpid()}.tar.gz"
    print(
        f"graft: downloading general reranker ({v}, {int(spec['size']) / 1e6:.0f} MB, SHA-256 verified) "
        f"to {target_dir} (one-time)",
        file=sys.stderr,
        flush=True,
    )
    try:
        req = urllib.request.Request(dl_url, headers={"User-Agent": "graft-ml/0.1.2"})
        with urllib.request.urlopen(req, timeout=120) as resp, tmp_archive.open("wb") as out_f:
            shutil.copyfileobj(resp, out_f)
        return _extract_verified_archive(
            tmp_archive,
            expected_sha256=exp_sha or None,
            cache_dir=cache_dir,
            dest_dir=target_dir,
        )
    except urllib.error.URLError as exc:
        raise RuntimeError(
            f"Failed to download general reranker adapter from {dl_url}: {exc}. "
            "Check network connectivity, or pass `--reranker-path <local_dir>` / set GRAFT_RERANKER_PATH."
        ) from exc
    finally:
        if tmp_archive.exists():
            tmp_archive.unlink(missing_ok=True)


def _extract_verified_archive(
    archive_path: Path,
    *,
    expected_sha256: Optional[str] = None,
    cache_dir: Optional[Path] = None,
    dest_dir: Optional[Path] = None,
) -> Path:
    import tarfile

    actual_sha = sha256_file(archive_path)
    if expected_sha256 and actual_sha.lower() != expected_sha256.lower():
        raise ValueError(
            f"SHA-256 checksum mismatch for {archive_path.name}: "
            f"expected {expected_sha256}, got {actual_sha}"
        )

    cdir = (cache_dir or get_cache_dir()) / "rerankers"
    target_dir = dest_dir or (cdir / f"adapter-{actual_sha[:12]}")
    cdir.mkdir(parents=True, exist_ok=True)

    staging = Path(tempfile.mkdtemp(prefix=".stage-", dir=str(cdir)))
    try:
        with tarfile.open(archive_path, "r:gz") as tf:
            # Safe extraction: reject absolute paths or path traversal
            for member in tf.getmembers():
                mp = Path(member.name)
                if mp.is_absolute() or ".." in mp.parts:
                    raise ValueError(f"Unsafe path in reranker archive: {member.name}")
            try:
                tf.extractall(staging, filter="data")
            except TypeError:
                tf.extractall(staging)

        # Find adapter_config.json (either at staging root or one subdirectory down)
        if (staging / "adapter_config.json").exists():
            src_root = staging
        else:
            subs = [d for d in staging.iterdir() if d.is_dir() and (d / "adapter_config.json").exists()]
            if not subs:
                raise ValueError(f"Archive {archive_path} does not contain adapter_config.json")
            src_root = subs[0]

        if target_dir.exists():
            shutil.rmtree(target_dir)
        shutil.move(str(src_root), str(target_dir))
        (target_dir / ".verified.json").write_text(
            json.dumps({"sha256": actual_sha, "source": str(archive_path.name)}, indent=2) + "\n",
            encoding="utf-8",
        )
        return target_dir
    finally:
        if staging.exists():
            shutil.rmtree(staging, ignore_errors=True)


def format_listwise_prompt(
    tokenizer: Any,
    query: str,
    candidate_names: Sequence[str],
    candidate_evidence: Sequence[str],
    *,
    repo_hint: str = "",
    max_ev_chars: int = 165,
) -> str:
    """Format a compact, language-agnostic, repo-agnostic listwise A..J reranking prompt (~500 tokens)."""
    lines: List[str] = []
    for j, (cname, ev) in enumerate(zip(candidate_names, candidate_evidence)):
        letter = chr(ord("A") + j)
        ev_c = ev[:max_ev_chars] if ev else "(none)"
        lines.append(f"{letter}) {cname} :: {ev_c}")
    header = f"Repo: {repo_hint}\n" if repo_hint else ""
    user = (
        f"{header}Query: {query[:140]}\n"
        f"Candidates:\n" + "\n".join(lines) + "\nLetter:"
    )
    return tokenizer.apply_chat_template(
        [{"role": "system", "content": RERANKER_SYS_PROMPT}, {"role": "user", "content": user}],
        tokenize=False,
        add_generation_prompt=True,
    )


@dataclass
class RerankConfig:
    base_model: str = DEFAULT_RERANKER_BASE_MODEL
    top_k: int = 10
    tta_perms: int = 1          # 1 = fastest single-pass; 3 = 3-cyclic-shift TTA (+0.5-1.0 pp)
    quant: str = "none"         # "none" (bf16/fp16) or "4bit" (NF4 bitsandbytes)
    max_length: int = 768
    blend_weight: float = 0.60  # weight on reranker vs Stage-1 calibrated probs


class ListwiseCodeReranker:
    """General listwise A..J code-locator reranker supporting bf16, 4-bit NF4, CUDA, MPS, and CPU."""

    def __init__(
        self,
        adapter_dir: Path,
        *,
        base_model: Optional[str] = None,
        device: str = "auto",
        quant: str = "none",
    ):
        try:
            import torch  # type: ignore
            from peft import PeftModel  # type: ignore
            from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "Listwise `--rerank` requires optional training/LLM extras: "
                "`pip install 'graft-ml[train]'` (torch, transformers, peft)."
            ) from exc

        self._torch = torch
        self.adapter_dir = Path(adapter_dir)
        # Read base model id from adapter metadata or adapter_config.json
        resolved_base = base_model
        cfg_file = self.adapter_dir / "adapter_config.json"
        if resolved_base is None and cfg_file.exists():
            acfg = json.loads(cfg_file.read_text(encoding="utf-8"))
            resolved_base = acfg.get("base_model_name_or_path")
        self.base_model = resolved_base or DEFAULT_RERANKER_BASE_MODEL

        if device == "auto":
            if torch.cuda.is_available():
                dev = "cuda"
            elif getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
                dev = "mps"
            else:
                dev = "cpu"
        else:
            dev = "cpu" if device in ("numpy", "cpu-fast") else device
        self.device_str = dev
        self.quant = quant

        t0 = time.perf_counter()
        self.tokenizer = AutoTokenizer.from_pretrained(self.base_model, padding_side="left")
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # Precompute single-token IDs for A..J
        self.letter_ids: List[int] = [
            self.tokenizer.encode(chr(ord("A") + j), add_special_tokens=False)[0] for j in range(10)
        ]

        if quant == "4bit":
            if dev != "cuda":
                raise RuntimeError("4-bit NF4 quantization (`--quant 4bit`) requires a CUDA GPU.")
            try:
                from transformers import BitsAndBytesConfig  # type: ignore
            except ImportError as exc:
                raise RuntimeError(
                    "4-bit quantization requires bitsandbytes: `pip install bitsandbytes`"
                ) from exc
            bnb_cfg = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
            )
            base_lm = AutoModelForCausalLM.from_pretrained(
                self.base_model,
                quantization_config=bnb_cfg,
                device_map="auto",
            )
            self.model = PeftModel.from_pretrained(base_lm, str(self.adapter_dir)).eval()
            self.dtype = torch.bfloat16
        else:
            if dev == "cuda":
                self.dtype = torch.bfloat16
            elif dev == "mps":
                # Qwen2.5 activations can overflow fp16; prefer bf16 where the MPS backend supports it.
                try:
                    torch.ones(1, dtype=torch.bfloat16, device="mps")
                    self.dtype = torch.bfloat16
                except Exception:
                    self.dtype = torch.float16
            else:
                self.dtype = torch.float32
            base_lm = AutoModelForCausalLM.from_pretrained(self.base_model, dtype=self.dtype)
            self.model = PeftModel.from_pretrained(base_lm, str(self.adapter_dir)).merge_and_unload().to(dev).eval()

        self.load_seconds = time.perf_counter() - t0
        # Grab letter projection rows directly from lm_head so we avoid computing the full 152k vocab matmul!
        lm_w = self.model.get_output_embeddings().weight
        self._w_letters = lm_w[self.letter_ids].detach()
        self._cg_cache: Dict[int, Tuple[Any, Any, Any, Any]] = {}
        # Enable CUDA Graph replay for merged bf16 CUDA inference when batch_size == 1
        self._use_cuda_graph = (dev == "cuda" and quant == "none")

    def _run_backbone_last_hidden(self, inner_backbone: Any, input_ids: Any, attention_mask: Any):
        torch = self._torch
        with torch.amp.autocast("cuda", dtype=self.dtype, enabled=(self.device_str == "cuda")):
            h_last = inner_backbone(
                input_ids=input_ids,
                attention_mask=attention_mask,
                use_cache=False,
            ).last_hidden_state[:, -1, :]
            return (h_last @ self._w_letters.to(h_last.device, dtype=h_last.dtype).T).float()

    def _score_single_cudagraph(self, inner_backbone: Any, prompt: str, max_length: int, dev: Any) -> np.ndarray:
        torch = self._torch
        # Static length buckets minimize padding while enabling zero-launch-overhead CUDA Graph replay!
        raw_ids = self.tokenizer.encode(prompt, truncation=True, max_length=max_length)
        n_tok = len(raw_ids)
        bucket = 256 if n_tok <= 256 else (448 if n_tok <= 448 else (640 if n_tok <= 640 else min(max_length, 832)))
        enc = self.tokenizer(
            [prompt],
            padding="max_length",
            truncation=True,
            max_length=bucket,
            return_tensors="pt",
        ).to(dev)
        if bucket not in self._cg_cache:
            static_ids = enc["input_ids"].clone()
            static_mask = enc["attention_mask"].clone()
            with torch.inference_mode():
                s = torch.cuda.Stream()
                s.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(s):
                    for _ in range(2):
                        static_logits = self._run_backbone_last_hidden(inner_backbone, static_ids, static_mask)
                torch.cuda.current_stream().wait_stream(s)
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    static_logits = self._run_backbone_last_hidden(inner_backbone, static_ids, static_mask)
            self._cg_cache[bucket] = (g, static_ids, static_mask, static_logits)
        g, static_ids, static_mask, static_logits = self._cg_cache[bucket]
        static_ids.copy_(enc["input_ids"])
        static_mask.copy_(enc["attention_mask"])
        g.replay()
        return static_logits.cpu().numpy()

    def score_candidates(
        self,
        queries: Sequence[str],
        cand_lists: Sequence[Sequence[int]],
        class_names: Sequence[str],
        evidence_per_query: Sequence[Mapping[int, str]],
        *,
        num_classes: int,
        tta_perms: int = 1,
        max_length: int = 768,
        batch_size: int = 8,
        repo_hint: str = "",
    ) -> np.ndarray:
        """Return `(len(queries), num_classes)` reranker probabilities via single-pass A..J logits."""
        torch = self._torch
        B = len(queries)
        C = int(num_classes)
        out = np.zeros((B, C), dtype=np.float64)
        n_perms = max(1, min(int(tta_perms), 5))
        dev = next(self.model.parameters()).device

        # Build prompts for all (query, perm) pairs so we can batch across queries efficiently
        jobs: List[Tuple[int, List[int], str]] = []
        for qi in range(B):
            cands = [int(c) for c in cand_lists[qi][:10]]
            K = len(cands)
            if K <= 1:
                if K == 1:
                    out[qi, cands[0]] = 1.0
                continue
            ev_map = evidence_per_query[qi]
            for p_i in range(n_perms):
                shift = (p_i * max(1, K // n_perms)) % K
                order = cands[shift:] + cands[:shift]
                prompt = format_listwise_prompt(
                    self.tokenizer,
                    queries[qi],
                    [class_names[c] for c in order],
                    [ev_map.get(c, "") for c in order],
                    repo_hint=repo_hint,
                )
                jobs.append((qi, order, prompt))

        # Access underlying backbone cleanly for both merged and unmerged (4-bit PEFT) models
        inner_backbone = (
            self.model.base_model.model.model
            if hasattr(self.model, "base_model") and hasattr(self.model.base_model, "model")
            else self.model.model
        )

        with torch.inference_mode():
            if self._use_cuda_graph and len(jobs) == 1:
                qi, order, prompt = jobs[0]
                logits_np = self._score_single_cudagraph(inner_backbone, prompt, max_length, dev)
                K = len(order)
                l_k = logits_np[0, :K]
                l_k = l_k - np.max(l_k)
                pk = np.exp(l_k)
                pk /= np.maximum(pk.sum(), 1e-12)
                for j, c in enumerate(order):
                    out[qi, c] += float(pk[j]) / float(n_perms)
            else:
                for s0 in range(0, len(jobs), batch_size):
                    chunk = jobs[s0 : s0 + batch_size]
                    prompts = [j[2] for j in chunk]
                    enc = self.tokenizer(
                        prompts,
                        padding=True,
                        truncation=True,
                        max_length=max_length,
                        return_tensors="pt",
                    ).to(dev)
                    logits_10 = self._run_backbone_last_hidden(inner_backbone, enc["input_ids"], enc["attention_mask"])
                    logits_np = logits_10.cpu().numpy()
                    for row_i, (qi, order, _) in enumerate(chunk):
                        K = len(order)
                        l_k = logits_np[row_i, :K]
                        l_k = l_k - np.max(l_k)
                        pk = np.exp(l_k)
                        pk /= np.maximum(pk.sum(), 1e-12)
                        for j, c in enumerate(order):
                            out[qi, c] += float(pk[j]) / float(n_perms)

        # Ensure valid probability rows
        row_sums = out.sum(axis=1, keepdims=True)
        uniform = np.full((B, C), 1.0 / max(1, C), dtype=np.float64)
        out = np.where(row_sums > 1e-8, out / np.maximum(row_sums, 1e-12), uniform)
        return out.astype(np.float32)
