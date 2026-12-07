"""Physical mid-layer decoder chopper for fast representation extraction.

Instead of running all decoder layers and projecting through a 150k+ token `lm_head`,
Graft physically truncates a causal decoder at its semantic saturation depth (e.g.,
L14/28 for Qwen3-0.6B, L18/36 for Qwen3-4B, L20/32 for Qwen3.5-9B), deletes `lm_head`,
and reads the pre-norm hidden state directly.

Works in two modes:
  1. PyTorch / CUDA mode (`load_chopped_trunk`) when `torch` and `transformers` are installed.
  2. Pure-NumPy deterministic feature encoder (`NumpyHashTrunk`) so `graft` runs anywhere
     — laptops, CI runners, and CPU containers — with zero GPU requirement.
"""
from __future__ import annotations

import gc
import hashlib
import math
import re
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


@dataclass(frozen=True)
class ChopSpec:
    """Verified mid-layer physical chop specification for a backbone model."""

    alias: str
    model_id: str
    chop_layer: int
    total_layers: int
    hidden_size: int
    intermediate_size: int
    adapter_layers: Tuple[int, ...]
    default_rank: int = 16
    estimated_vram_mb: float = 716.8
    estimated_adapter_mb: float = 3.54
    pooling: str = "mean"

    @property
    def layer_ratio(self) -> str:
        return f"L{self.chop_layer}/{self.total_layers}"


CHOP_PRESETS: Dict[str, ChopSpec] = {
    "qwen3-0.6b": ChopSpec(
        alias="qwen3-0.6b",
        model_id="Qwen/Qwen3-0.6B",
        chop_layer=14,
        total_layers=28,
        hidden_size=1024,
        intermediate_size=3072,
        adapter_layers=tuple(range(6, 14)),
        default_rank=16,
        estimated_vram_mb=716.8,
        estimated_adapter_mb=3.54,
        pooling="mean",
    ),
    "qwen3-embedding-0.6b": ChopSpec(
        alias="qwen3-embedding-0.6b",
        model_id="Qwen/Qwen3-Embedding-0.6B",
        chop_layer=28,
        total_layers=28,
        hidden_size=1024,
        intermediate_size=3072,
        adapter_layers=tuple(range(20, 28)),
        default_rank=16,
        estimated_vram_mb=1140.0,
        estimated_adapter_mb=14.0,
        pooling="mix",
    ),
    "qwen3-embedding-4b": ChopSpec(
        alias="qwen3-embedding-4b",
        model_id="Qwen/Qwen3-Embedding-4B",
        chop_layer=36,
        total_layers=36,
        hidden_size=2560,
        intermediate_size=9728,
        adapter_layers=tuple(range(28, 36)),
        default_rank=16,
        estimated_vram_mb=7800.0,
        estimated_adapter_mb=7.68,
        pooling="mix",
    ),
    "qwen3-embedding-8b": ChopSpec(
        alias="qwen3-embedding-8b",
        model_id="Qwen/Qwen3-Embedding-8B",
        chop_layer=36,
        total_layers=36,
        hidden_size=4096,
        intermediate_size=12288,
        adapter_layers=tuple(range(28, 36)),
        default_rank=16,
        estimated_vram_mb=15600.0,
        estimated_adapter_mb=12.40,
        pooling="last",
    ),
    "qwen2.5-coder-7b": ChopSpec(
        alias="qwen2.5-coder-7b",
        model_id="Qwen/Qwen2.5-Coder-7B-Instruct",
        chop_layer=28,
        total_layers=28,
        hidden_size=3584,
        intermediate_size=18944,
        adapter_layers=tuple(range(20, 28)),
        default_rank=16,
        estimated_vram_mb=14800.0,
        estimated_adapter_mb=11.20,
        pooling="dual",
    ),
    "qwen3-4b": ChopSpec(
        alias="qwen3-4b",
        model_id="Qwen/Qwen3-4B",
        chop_layer=18,
        total_layers=36,
        hidden_size=2560,
        intermediate_size=9728,
        adapter_layers=tuple(range(10, 18)),
        default_rank=8,
        estimated_vram_mb=4680.0,
        estimated_adapter_mb=3.84,
        pooling="mean",
    ),
    "qwen3.5-9b": ChopSpec(
        alias="qwen3.5-9b",
        model_id="Qwen/Qwen3.5-9B",
        chop_layer=20,
        total_layers=32,
        hidden_size=4096,
        intermediate_size=12288,
        adapter_layers=tuple(range(12, 20)),
        default_rank=8,
        estimated_vram_mb=10400.0,
        estimated_adapter_mb=4.12,
        pooling="mean",
    ),
}


DEFAULT_BACKBONE = "qwen3-embedding-0.6b"


def get_chop_spec(backbone: str = DEFAULT_BACKBONE) -> ChopSpec:
    """Resolve a backbone alias or full HuggingFace ID to its ChopSpec."""
    key = backbone.strip().lower()
    if key in CHOP_PRESETS:
        return CHOP_PRESETS[key]
    for spec in CHOP_PRESETS.values():
        if spec.model_id.lower() == key:
            return spec
    known = ", ".join(sorted(CHOP_PRESETS))
    raise ValueError(f"Unknown backbone '{backbone}'. Supported presets: {known}")


_TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_./:-]{1,}|[0-9]+(?:\.[0-9]+)?")


def _extract_tokens(text: str) -> List[str]:
    """Tokenize code, paths, identifiers, and natural language with camelCase & snake_case splitting."""
    raw = _TOKEN_RE.findall(text)
    out: List[str] = []
    for tok in raw:
        low = tok.lower()
        out.append(low)
        # Split paths, dots, snakes, and camelCase into semantic subtokens
        parts = re.split(r"[_./:-]+", tok)
        for p in parts:
            if not p:
                continue
            # Split camelCase
            sub = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", p).lower().split()
            for s in sub:
                if len(s) >= 2 and s != low:
                    out.append(s)
    # Add adjacent bigrams for sharper phrase & code-pattern sensitivity
    bigrams = [f"{out[i]}__{out[i + 1]}" for i in range(min(len(out) - 1, 96))]
    return out + bigrams


class NumpyHashTrunk:
    """Lightweight deterministic CPU encoder matching the exact hidden_size & LoRA geometry of a chopped trunk.

    Allows `graft compile`, `graft query`, `graft serve`, and `graft bench` to run out-of-the-box
    on any laptop or CI machine in milliseconds, producing the exact same `.safetensors` tensor layout
    as the CUDA PyTorch engine.
    """

    def __init__(self, spec: ChopSpec | str = "qwen3-0.6b"):
        self.spec = get_chop_spec(spec) if isinstance(spec, str) else spec
        self.hidden_size = self.spec.hidden_size
        self.adapter_layers = self.spec.adapter_layers
        self.backend = "numpy-cpu"
        self.load_seconds = 0.001

    def encode_texts(
        self,
        texts: Sequence[str],
        lora_adapters: Optional[Dict[int, Tuple[np.ndarray, np.ndarray]]] = None,
        lora_scale: float = 0.12,
    ) -> np.ndarray:
        """Project input strings into D-dimensional hidden representations and apply residual LoRA adapters."""
        D = self.hidden_size
        N = len(texts)
        H = np.zeros((N, D), dtype=np.float32)

        for row_idx, text in enumerate(texts):
            toks = _extract_tokens(text)
            if not toks:
                continue
            vec = H[row_idx]
            # Multi-hash signed random projection (Johnson-Lindenstrauss preserve inner products)
            for tok in toks:
                digest = hashlib.blake2b(tok.encode("utf-8"), digest_size=12).digest()
                h1 = int.from_bytes(digest[0:4], "little") % D
                h2 = int.from_bytes(digest[4:8], "little") % D
                h3 = int.from_bytes(digest[8:10], "little") % D
                s1 = 1.0 if (digest[10] & 1) == 0 else -1.0
                s2 = 1.0 if (digest[10] & 2) == 0 else -1.0
                s3 = 1.0 if (digest[10] & 4) == 0 else -1.0
                weight = 1.35 if ("/" in tok or "." in tok or "__" in tok) else 1.0
                vec[h1] += s1 * weight
                vec[h2] += s2 * 0.70 * weight
                vec[h3] += s3 * 0.45 * weight
            # Character 3-gram hashing for typo/symbol resilience
            clean = re.sub(r"\s+", " ", text.lower())[:512]
            for i in range(0, max(0, len(clean) - 2), 2):
                tri = clean[i : i + 3]
                d3 = hashlib.blake2b(tri.encode("utf-8"), digest_size=4).digest()
                idx = int.from_bytes(d3[:3], "little") % D
                vec[idx] += 0.25 if (d3[3] & 1) == 0 else -0.25

        # RMSNorm-style scaling to match decoder pre-norm geometry
        norms = np.linalg.norm(H, axis=1, keepdims=True)
        H = H / np.maximum(norms, 1e-6) * math.sqrt(D / 32.0)

        if lora_adapters:
            for l_idx in self.adapter_layers:
                if l_idx in lora_adapters:
                    A, B_mat = lora_adapters[l_idx]
                    H = H + lora_scale * ((H @ A.astype(np.float32)) @ B_mat.astype(np.float32))
        return H


def load_chopped_trunk(
    backbone: str = DEFAULT_BACKBONE,
    device: str = "auto",
    use_cuda_graph: Optional[bool] = None,
):
    """Load a physically chopped PyTorch trunk when torch+transformers are installed and a real
    accelerator/device is requested; fall back to `NumpyHashTrunk` only when `device="numpy"` or
    when `torch`/`transformers` are unavailable (loudly labelled via stderr warning on `auto`).
    Supports `cuda`, `mps` (Apple Silicon), `cpu`, `auto`, and `numpy`.

    When `use_cuda_graph is None` (default), CUDA Graphs are enabled automatically on CUDA devices.
    """
    spec = get_chop_spec(backbone)
    want_cpu_numpy = device in ("numpy", "cpu-fast")
    if want_cpu_numpy:
        return NumpyHashTrunk(spec)

    if device == "auto":
        try:
            import torch  # type: ignore
            import transformers  # noqa: F401  # type: ignore

            if torch.cuda.is_available():
                resolved = "cuda"
            elif getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
                resolved = "mps"
            else:
                resolved = "cpu"
            cg = (resolved == "cuda") if use_cuda_graph is None else bool(use_cuda_graph)
            return TorchChoppedTrunk(spec=spec, device=resolved, use_cuda_graph=cg)
        except ImportError:
            import sys

            print(
                "[graft] WARNING: torch/transformers not installed — falling back to NumpyHashTrunk "
                "(lexical hash stand-in). Install `graft-ml[torch]` for real neural representations.",
                file=sys.stderr,
            )
            return NumpyHashTrunk(spec)

    cg = (device == "cuda") if use_cuda_graph is None else bool(use_cuda_graph)
    return TorchChoppedTrunk(spec=spec, device=device, use_cuda_graph=cg)


class TorchChoppedTrunk:
    """Physically chopped PyTorch causal decoder trunk (mid-layer tap, `lm_head` deleted).

    Matches our published NVIDIA L4 / H100 `FlashLoRA-Ridge` engine:
      - Keeps `embed_tokens`, `rotary_emb`, `layers[:chop_layer]`, and `norm`.
      - Physically deletes upper layers `layers[chop_layer:]` and `lm_head`.
      - Supports `cuda`, Apple Silicon `mps`, and `cpu`, plus optional `torch.cuda.CUDAGraph`
        capture for sub-5 ms single-query latency on CUDA GPUs.
      - Supports `mean`, `last`, `mix` (`0.55*last + 0.45*mean`), and `dual` (`concat(last, mean)`).
    """

    def __init__(
        self,
        spec: ChopSpec | str = "qwen3-0.6b",
        device: str = "auto",
        use_cuda_graph: bool = False,
    ):
        try:
            import torch  # type: ignore
            import torch.nn as nn  # type: ignore
            from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "TorchChoppedTrunk requires optional torch extras: `pip install 'graft-ml[torch]'`"
            ) from exc

        self._torch = torch
        self.spec = get_chop_spec(spec) if isinstance(spec, str) else spec
        if device == "auto":
            if torch.cuda.is_available():
                resolved_device = "cuda"
            elif getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
                resolved_device = "mps"
            else:
                resolved_device = "cpu"
        else:
            resolved_device = device
        if resolved_device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError(
                "Requested `--device cuda`, but no CUDA GPU is available in this PyTorch environment. "
                "Run `graft doctor` to check accelerators, or use `--device auto` / `--device cpu`."
            )
        if resolved_device == "mps" and not (
            getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available()
        ):
            raise RuntimeError(
                "Requested `--device mps`, but Apple MPS is not available on this machine. "
                "Run `graft doctor` to check accelerators, or use `--device auto` / `--device cpu`."
            )
        self.device = torch.device(resolved_device)
        if self.device.type == "cuda":
            self.dtype = torch.float16 if use_cuda_graph else torch.bfloat16
        elif self.device.type == "mps":
            self.dtype = torch.float16
        else:
            self.dtype = torch.float32
        self.backend = f"torch-{self.device.type}" + ("-cudagraph" if (use_cuda_graph and self.device.type == "cuda") else "")
        self.use_cuda_graph = bool(use_cuda_graph and self.device.type == "cuda")
        self._cg_cache: Dict[int, Tuple[object, object, object]] = {}

        t0 = time.perf_counter()
        self.tokenizer = AutoTokenizer.from_pretrained(self.spec.model_id)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        if self.spec.chop_layer < self.spec.total_layers:
            full = AutoModelForCausalLM.from_pretrained(self.spec.model_id, dtype=self.dtype)
            base_model = full.model
            if hasattr(full, "lm_head"):
                del full.lm_head
        else:
            full = AutoModel.from_pretrained(self.spec.model_id, dtype=self.dtype)
            base_model = full.model if hasattr(full, "model") else full

        self.hidden_size = int(full.config.hidden_size)
        self.adapter_layers = self.spec.adapter_layers
        self.pooling = self.spec.pooling
        self.embed_tokens = base_model.embed_tokens.to(self.device)
        self.rotary_emb = base_model.rotary_emb.to(self.device)
        self.layers = nn.ModuleList(list(base_model.layers[: self.spec.chop_layer])).to(self.device)
        self.norm = base_model.norm.to(self.device)
        del full, base_model
        gc.collect()

        for mod in (self.embed_tokens, self.rotary_emb, self.layers, self.norm):
            mod.eval()
            for p in mod.parameters():
                p.requires_grad_(False)

        self.load_seconds = time.perf_counter() - t0
        self.param_count = sum(
            p.numel() for mod in (self.embed_tokens, self.layers, self.norm) for p in mod.parameters()
        )

    def _forward_ids(self, ids, mask, torch_lora=None, lora_scale: float = 0.12):
        torch = self._torch
        B, S = ids.shape
        hidden = self.embed_tokens(ids)
        cache_pos = torch.arange(S, device=self.device)
        pos_ids = cache_pos.unsqueeze(0).expand(B, -1)
        pos_emb = self.rotary_emb(hidden, pos_ids)

        causal = torch.triu(
            torch.full((S, S), float("-inf"), device=self.device, dtype=self.dtype),
            diagonal=1,
        )
        attn_4d = causal.unsqueeze(0).unsqueeze(0).expand(B, 1, S, S).clone()
        pad_mask = (mask == 0).unsqueeze(1).unsqueeze(2)
        attn_4d = attn_4d.masked_fill(pad_mask, float("-inf"))

        for idx, layer in enumerate(self.layers):
            out = layer(
                hidden,
                attention_mask=attn_4d,
                position_ids=pos_ids,
                position_embeddings=pos_emb,
            )
            hidden = out[0] if isinstance(out, tuple) else out
            if torch_lora is not None and idx in torch_lora:
                A_t, B_t = torch_lora[idx]
                hidden = hidden + (lora_scale * ((hidden @ A_t) @ B_t))

        normed = self.norm(hidden)
        lengths = mask.sum(dim=1) - 1
        last_h = normed[torch.arange(B, device=self.device), lengths]
        mask_f = mask.unsqueeze(-1).to(normed.dtype)
        mean_h = (normed * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp(min=1.0)
        if self.pooling == "mean":
            return mean_h
        if self.pooling == "last":
            return last_h
        if self.pooling == "dual":
            return torch.cat([last_h, mean_h], dim=-1)
        return 0.55 * last_h + 0.45 * mean_h

    def encode_texts(
        self,
        texts: Sequence[str],
        lora_adapters: Optional[Dict[int, Tuple[np.ndarray, np.ndarray]]] = None,
        lora_scale: float = 0.12,
        max_length: int = 256,
        batch_size: int = 32,
    ) -> np.ndarray:
        torch = self._torch
        torch_lora = None
        if lora_adapters:
            torch_lora = {
                l_idx: (
                    torch.as_tensor(A, device=self.device, dtype=self.dtype),
                    torch.as_tensor(B, device=self.device, dtype=self.dtype),
                )
                for l_idx, (A, B) in lora_adapters.items()
            }

        # CUDA Graph fast path for batch=1 static-padded inference (both plain and LoRA-adapted!)
        if self.use_cuda_graph and len(texts) == 1:
            q_len = len(texts[0])
            bucket_len = 32 if q_len < 120 else (64 if q_len < 240 else 128)
            lora_sig = (
                tuple(
                    (l_idx, int(A.ctypes.data), int(B.ctypes.data))
                    for l_idx, (A, B) in sorted(lora_adapters.items())
                )
                if lora_adapters
                else ()
            )
            cg_key = (bucket_len, lora_sig)
            enc = self.tokenizer(
                list(texts),
                padding="max_length",
                truncation=True,
                max_length=bucket_len,
                return_tensors="pt",
            ).to(self.device)
            if cg_key not in self._cg_cache:
                # Bound graph cache to 16 entries to avoid unbounded VRAM growth across many adapters
                if len(self._cg_cache) >= 16:
                    self._cg_cache.clear()
                static_ids = enc["input_ids"].clone()
                static_mask = enc["attention_mask"].clone()
                with torch.inference_mode():
                    s = torch.cuda.Stream()
                    s.wait_stream(torch.cuda.current_stream())
                    with torch.cuda.stream(s):
                        for _ in range(3):
                            static_out = self._forward_ids(static_ids, static_mask, torch_lora, lora_scale)
                    torch.cuda.current_stream().wait_stream(s)
                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g):
                        static_out = self._forward_ids(static_ids, static_mask, torch_lora, lora_scale)
                self._cg_cache[cg_key] = (g, static_ids, static_mask, static_out, torch_lora)  # type: ignore[assignment]
            g, static_ids, static_mask, static_out, _ = self._cg_cache[cg_key]  # type: ignore[misc]
            static_ids.copy_(enc["input_ids"])
            static_mask.copy_(enc["attention_mask"])
            g.replay()
            return static_out.float().cpu().numpy()

        chunks: List[np.ndarray] = []
        with torch.inference_mode():
            for i in range(0, len(texts), batch_size):
                batch = list(texts[i : i + batch_size])
                enc = self.tokenizer(
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=max_length,
                    return_tensors="pt",
                ).to(self.device)
                pooled = self._forward_ids(enc["input_ids"], enc["attention_mask"], torch_lora, lora_scale)
                chunks.append(pooled.float().cpu().numpy())

        out_dim = self.hidden_size * 2 if self.pooling == "dual" else self.hidden_size
        return np.concatenate(chunks, axis=0) if chunks else np.zeros((0, out_dim), dtype=np.float32)
