#!/usr/bin/env python3
"""Per-tier single-query latency (p50/p95) and peak VRAM through the real AdapterRuntime (what `graft query` runs)."""
from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--queries", required=True, help="JSON list of items with 'raw'")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--rerank", action="store_true")
    ap.add_argument("--reranker-path", default=None)
    ap.add_argument("--quant", default="none")
    ap.add_argument("--tta-perms", type=int, default=1)
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--label", default="")
    a = ap.parse_args()

    from graft.runtime import AdapterRuntime

    try:
        import torch  # type: ignore

        has_cuda = torch.cuda.is_available()
    except ImportError:
        torch = None
        has_cuda = False
    rt = AdapterRuntime(device=a.device)
    ad = rt.load_adapter(a.adapter)
    qs = [it["raw"] for it in json.loads(Path(a.queries).read_text())][: a.n + 5]
    kw = dict(rerank=a.rerank, reranker_path=a.reranker_path, quant=a.quant, tta_perms=a.tta_perms)
    t_first = time.perf_counter()
    rt.query(qs[0], adapter_id=ad.adapter_id, **kw)
    first_s = time.perf_counter() - t_first
    for q in qs[1:5]:
        rt.query(q, adapter_id=ad.adapter_id, **kw)
    if has_cuda:
        torch.cuda.reset_peak_memory_stats()
    lats = []
    for q in qs[5:]:
        if has_cuda:
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        rt.query(q, adapter_id=ad.adapter_id, **kw)
        if has_cuda:
            torch.cuda.synchronize()
        lats.append((time.perf_counter() - t0) * 1000.0)
    lats.sort()
    out = {
        "label": a.label,
        "device": a.device,
        "rerank": a.rerank,
        "quant": a.quant,
        "tta_perms": a.tta_perms,
        "n": len(lats),
        "p50_ms": round(statistics.median(lats), 2),
        "p95_ms": round(lats[int(0.95 * (len(lats) - 1))], 2),
        "first_query_s": round(first_s, 2),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1024**3, 2) if has_cuda else None,
    }
    print(json.dumps(out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
