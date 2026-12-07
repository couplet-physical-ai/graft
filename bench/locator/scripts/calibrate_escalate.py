#!/usr/bin/env python3
"""Calibrate the `escalate` confidence threshold on DEV predictions saved by eval_cli.py.

Picks the smallest threshold whose accepted (non-escalated) Top-1 reaches the target selective accuracy.
DEV only: never run on TEST predictions.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_cli import to_pg_29  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", type=Path, required=True)
    ap.add_argument("--items", type=Path, required=True)
    ap.add_argument("--label-key", default="label_29")
    ap.add_argument("--target", type=float, default=90.0)
    a = ap.parse_args()
    preds = json.loads(a.preds.read_text())
    items = json.loads(a.items.read_text())
    rows = []
    for it, pr in zip(items, preds):
        top = to_pg_29(pr["top_k"][0]["label"])
        rows.append((float(pr["top_k"][0]["score"]), top == it[a.label_key]))
    best = None
    print(f"{'thr':>5} {'cov%':>6} {'sel%':>6}")
    for t100 in range(10, 96, 5):
        t = t100 / 100.0
        acc = [ok for c, ok in rows if c >= t]
        cov = 100.0 * len(acc) / len(rows)
        sel = 100.0 * sum(acc) / max(1, len(acc))
        print(f"{t:5.2f} {cov:6.1f} {sel:6.1f}")
        if best is None and sel >= a.target:
            best = (t, cov, sel)
    print("chosen:", best)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
