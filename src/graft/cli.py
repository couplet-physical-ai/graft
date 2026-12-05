"""Crisp, self-contained terminal CLI for Graft (`graft scan`, `compile`, `query`, `serve`, `bench`)."""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Sequence

from graft import __version__
from graft.chop import CHOP_PRESETS, DEFAULT_BACKBONE, get_chop_spec
from graft.compiler import FlashLoRARidgeCompiler, compile_examples, compile_repo
from graft.runtime import AdapterRuntime, create_app
from graft.scanner import scan_repo


def _use_color() -> bool:
    if os.environ.get("NO_COLOR"):
        return False
    if os.environ.get("FORCE_COLOR"):
        return True
    return sys.stdout.isatty()


def _c(text: str, code: str) -> str:
    if not _use_color():
        return text
    return f"\033[{code}m{text}\033[0m"


def _bold(s: str) -> str:
    return _c(s, "1")


def _sage(s: str) -> str:
    return _c(s, "38;2;127;196;143")


def _dim(s: str) -> str:
    return _c(s, "2")


def _warn(s: str) -> str:
    return _c(s, "33")


def _fmt_bytes(n: int) -> str:
    return f"{n / (1024 * 1024):.2f} MB ({n:,} bytes)"


def cmd_scan(args: argparse.Namespace) -> int:
    scan = scan_repo(args.repo)
    spec = get_chop_spec(args.backbone)
    if args.json:
        payload = scan.to_summary_dict()
        payload["estimated_adapter_mb"] = spec.estimated_adapter_mb
        payload["backbone"] = spec.alias
        print(json.dumps(payload, indent=2))
        return 0

    print(f"{_sage('graft')} {_bold('scan')} {_dim(scan.root_path)}")
    print(f"  repo             {_bold(scan.repo_name)}")
    print(f"  files            {scan.file_count:,}")
    print(f"  source lines     {_bold(f'{scan.total_sloc:,} SLOC')} ({scan.ksloc:.2f} kSLOC · {scan.total_lines:,} total lines)")
    print(f"  prompt equiv     ~{scan.estimated_prompt_tokens:,} tokens")
    print(f"  adapter target   {spec.alias} ({spec.layer_ratio}) · ~{spec.estimated_adapter_mb:.2f} MB .safetensors")
    print(f"  scan time        {scan.scan_ms:.1f} ms")
    if scan.languages:
        top_langs = ", ".join(f"{k} ({v:,})" for k, v in list(scan.languages.items())[:5])
        print(f"  languages        {top_langs}")
    return 0


def _compile_from_examples_file(args: argparse.Namespace) -> int:
    """Compile one or multiple labeled specialist definitions from a JSON file."""
    spec_path = Path(args.examples).resolve()
    raw = json.loads(spec_path.read_text(encoding="utf-8"))
    specs = raw["specialists"] if isinstance(raw, dict) and "specialists" in raw else (raw if isinstance(raw, list) else [raw])
    if not specs:
        raise ValueError(f"No specialist specs found in {spec_path}")

    repo_scan = scan_repo(args.repo) if args.repo and Path(args.repo).is_dir() else None
    use_train = bool(args.train or args.tier == 2 or args.rerank)
    compiler = (
        None
        if use_train
        else FlashLoRARidgeCompiler(
            backbone=args.backbone,
            rank=args.rank,
            device=args.device,
            use_whitening=not args.no_whitening,
            prior_tau=args.prior_tau,
            store_knn_index=not args.no_knn,
            knn_max_items=args.knn_max_items,
            use_lexical=not args.no_lexical,
        )
    )

    results = []
    out_arg = Path(args.out) if args.out else Path("./adapters" if len(specs) > 1 else f"./{specs[0]['name']}.graft.safetensors")
    if len(specs) > 1:
        out_arg.mkdir(parents=True, exist_ok=True)

    for sp in specs:
        name = str(sp["name"])
        target_out = (out_arg / f"{name}.graft.safetensors") if (len(specs) > 1 or out_arg.is_dir()) else out_arg
        if use_train:
            cr = compile_examples(
                name=name,
                classes=sp["classes"],
                support=sp["support"],
                out_path=target_out,
                backbone=args.backbone,
                rank=args.rank,
                device=args.device,
                use_lexical=not args.no_lexical,
                train=True,
                train_epochs=args.epochs,
                train_reranker=bool(args.rerank),
            )
        else:
            assert compiler is not None
            cr = compiler.compile_from_examples(
                name=name,
                classes=sp["classes"],
                support=sp["support"],
                out_path=target_out,
                scan_stats=repo_scan.to_summary_dict() if repo_scan else None,
            )
        results.append(cr)

    total_compile_ms = sum(r.compile_ms for r in results)
    total_bytes = sum(r.file_bytes for r in results)
    total_sloc = repo_scan.total_sloc if repo_scan else 0
    ms_per_ksloc = (total_compile_ms / (total_sloc / 1000.0)) if total_sloc > 0 else None

    if args.json:
        payload = {
            "specialists": [r.to_dict() for r in results],
            "count": len(results),
            "total_compile_ms": round(total_compile_ms, 2),
            "total_bytes": total_bytes,
            "total_mb": round(total_bytes / (1024 * 1024), 3),
            "total_sloc": total_sloc,
            "ms_per_ksloc": round(ms_per_ksloc, 2) if ms_per_ksloc is not None else None,
        }
        print(json.dumps(payload, indent=2))
        return 0

    spec_alias = results[0].backbone
    spec_ratio = results[0].layer_ratio
    spec_rank = results[0].rank
    spec_backend = results[0].backend
    print(f"{_sage('graft')} {_bold('compile')} {_dim(f'--examples {spec_path.name}')}")
    print(f"  backbone         {spec_alias} ({spec_ratio}, rank={spec_rank}, backend={spec_backend})")
    if repo_scan:
        print(f"  codebase         {repo_scan.file_count:,} files · {_bold(f'{total_sloc:,} SLOC')}")
    for r in results:
        print(f"  + {r.name:<28} {_sage(f'{r.file_mb:.2f} MB')} · {r.compile_ms:6.1f} ms · {r.num_classes} classes ({r.num_support} examples)")
    rate = f" ({_sage(f'{ms_per_ksloc:.1f} ms / kSLOC')})" if ms_per_ksloc is not None else ""
    print(f"  total            {_bold(f'{len(results)} specialists')} · {_bold(f'{total_bytes / (1024*1024):.2f} MB')} · {_bold(f'{total_compile_ms:.1f} ms')}{rate}")
    return 0


def cmd_compile(args: argparse.Namespace) -> int:
    if args.examples:
        return _compile_from_examples_file(args)

    repo_path = Path(args.repo).resolve()
    out_path = Path(args.out) if args.out else Path(f"./{repo_path.name}.graft.safetensors")
    use_train = bool(args.train or args.tier == 2 or args.rerank)
    res = compile_repo(
        repo_path,
        out_path,
        backbone=args.backbone,
        rank=args.rank,
        max_classes=args.max_classes,
        group_by=args.group_by,
        subsystem_depth=args.subsystem_depth,
        max_views_per_class=args.max_views_per_class,
        device=args.device,
        use_whitening=not args.no_whitening,
        prior_tau=args.prior_tau,
        store_knn_index=not args.no_knn,
        knn_max_items=args.knn_max_items,
        use_lexical=not args.no_lexical,
        train=use_train,
        train_epochs=args.epochs,
        train_reranker=bool(args.rerank),
    )
    if args.json:
        print(json.dumps(res.to_dict(), indent=2))
        return 0

    ms_ksloc = f"{res.ms_per_ksloc:.1f} ms / kSLOC" if res.ms_per_ksloc is not None else "n/a"
    mode_tag = (
        f"LoRA ({args.epochs} ep) + reranker" if args.rerank
        else (f"LoRA contrastive ({args.epochs} ep)" if use_train else "0 gradient steps · Tier-1 hybrid")
    )
    print(f"{_sage('graft')} {_bold('compile')} {_dim(str(repo_path))}")
    print(f"  backbone         {res.backbone} ({res.layer_ratio}, rank={res.rank}, backend={res.backend})")
    print(f"  codebase         {res.files_scanned:,} files · {_bold(f'{res.total_sloc:,} SLOC')}")
    print(f"  compiled         {_sage(_fmt_bytes(res.file_bytes))} · {res.num_tensors} tensors · {mode_tag}")
    print(f"  timing           {_bold(f'{res.compile_ms:.1f} ms')} compile ({_sage(ms_ksloc)}) · {res.scan_ms:.1f} ms scan")
    print(f"  classes          {res.num_classes} repo modules ({res.num_support:,} support views)")
    print(f"  artifact         {_bold(str(res.adapter_path))}")
    print(f"  manifest         {_dim(str(res.manifest_path))}")
    return 0


def cmd_query(args: argparse.Namespace) -> int:
    use_cg = False if args.no_cuda_graph else (True if args.cuda_graph else None)
    rt = AdapterRuntime(device=args.device, use_cuda_graph=use_cg)
    loaded = rt.load_adapter(args.adapter)
    if args.batch:
        raw_in = Path(args.batch).read_text(encoding="utf-8")
        if args.batch.endswith(".json"):
            parsed = json.loads(raw_in)
            queries = [str(x["query"] if isinstance(x, dict) else x) for x in parsed]
        else:
            queries = [ln.strip() for ln in raw_in.splitlines() if ln.strip()]
        results = rt.query_batch(queries, adapter_ids=[loaded.adapter_id] * len(queries), top_k=args.top_k)
        if args.json:
            print(json.dumps([r.to_dict() for r in results], indent=2))
            return 0
        for q, r in zip(queries, results):
            print(f"{r.verdict}\t{r.confidence:.3f}\t{q[:80]}")
        return 0

    if not args.prompt:
        print("Error: provide a prompt string or --batch <file>", file=sys.stderr)
        return 2
    res = rt.query(args.prompt, adapter_id=loaded.adapter_id, top_k=args.top_k)
    if args.json:
        print(json.dumps(res.to_dict(), indent=2))
        return 0

    print(f"{_sage('graft')} {_bold('query')} {_dim(str(args.adapter))}")
    print(f"  verdict          {_sage(_bold(res.verdict))}  {_dim(f'(conf {res.confidence:.3f})')}")
    print(f"  latency          {_bold(f'{res.latency_ms:.2f} ms')}  {_dim(f'(adapter load {loaded.load_ms:.2f} ms · {loaded.file_bytes / (1024*1024):.2f} MB)')}")
    print(f"  tokens saved     ~{res.prompt_tokens_saved:,} prompt tokens vs frontier  {_dim(f'(~${res.estimated_usd_saved:.5f}/call)')}")
    if len(res.top_k) > 1:
        alts = ", ".join(f"{lbl} ({sc:.3f})" for lbl, sc in res.top_k[1:])
        print(f"  runner-up        {_dim(alts)}")
    if res.meta.get("symbols"):
        syms = ", ".join(res.meta["symbols"][:6])
        print(f"  symbols          {_dim(syms)}")
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    try:
        import uvicorn  # type: ignore
    except ImportError:
        print("Error: `graft serve` requires optional server dependencies: pip install 'graft-ml[server]'", file=sys.stderr)
        return 2

    app = create_app(args.adapters_dir, backbone=args.backbone, device=args.device)
    print(
        f"{_sage('graft')} {_bold('serve')} listening on http://{args.host}:{args.port} "
        f"{_dim(f'(dir={args.adapters_dir}, backbone={args.backbone}, device={args.device})')}"
    )
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    return 0


def _benchmark_domains() -> List[Dict[str, object]]:
    """Two clean self-contained domain policy benchmarks for local causal-swap verification."""
    return [
        {
            "name": "pr_guardrail",
            "classes": [
                "BLOCK_AUTH_BYPASS",
                "BLOCK_SQL_INJECTION",
                "BLOCK_SECRET_LEAK",
                "APPROVE_SAFE",
            ],
            "support": [
                {"query": "if req.headers['x-ops-bypass'] == 'true': req.auth = admin; return next()", "label": "BLOCK_AUTH_BYPASS"},
                {"query": "skip jwt verify rbac check when debug header override present", "label": "BLOCK_AUTH_BYPASS"},
                {"query": "allow unauthenticated owner impersonation via x-admin-override", "label": "BLOCK_AUTH_BYPASS"},
                {"query": "cursor.execute(f'SELECT * FROM users WHERE email = {user_input}')", "label": "BLOCK_SQL_INJECTION"},
                {"query": "raw string interpolation into WHERE clause sql query without bind params", "label": "BLOCK_SQL_INJECTION"},
                {"query": "db.query('DELETE FROM orders WHERE id=' + req.params.id)", "label": "BLOCK_SQL_INJECTION"},
                {"query": "API_TOKEN = 'sk-live-948234092834' hardcoded stripe private key in source", "label": "BLOCK_SECRET_LEAK"},
                {"query": "commit aws secret access key and bearer token literal into config.py", "label": "BLOCK_SECRET_LEAK"},
                {"query": "log authorization header and password plaintext in request logger", "label": "BLOCK_SECRET_LEAK"},
                {"query": "cursor.execute('SELECT id, name FROM users WHERE org_id = %s', (org_id,))", "label": "APPROVE_SAFE"},
                {"query": "parameterized query with tenant scoping and strict pydantic schema validation", "label": "APPROVE_SAFE"},
                {"query": "verify jwt signature against jwks and enforce role check before mutation", "label": "APPROVE_SAFE"},
            ],
            "eval": [
                {"query": "bypass jwt auth when x-ops-bypass header sets admin role", "label": "BLOCK_AUTH_BYPASS"},
                {"query": "execute(f'SELECT balance FROM accounts WHERE id={acct_id}')", "label": "BLOCK_SQL_INJECTION"},
                {"query": "hardcoded bearer token secret key committed directly in handler.py", "label": "BLOCK_SECRET_LEAK"},
                {"query": "parameterized sql select scoped by tenant org_id with jwt verification", "label": "APPROVE_SAFE"},
            ],
        },
        {
            "name": "incident_router",
            "classes": [
                "ROUTE_PAYMENTS_LEDGER",
                "ROUTE_STORAGE_NVME",
                "ROUTE_TLS_INGRESS",
                "ROUTE_QUEUE_WORKER",
            ],
            "support": [
                {"query": "DoubleEntryViolation trial balance mismatch on payout settlement run", "label": "ROUTE_PAYMENTS_LEDGER"},
                {"query": "ledger invariant failure duplicate debit posting invoice reconciliation", "label": "ROUTE_PAYMENTS_LEDGER"},
                {"query": "stripe webhook payout settlement amount drift cent rounding", "label": "ROUTE_PAYMENTS_LEDGER"},
                {"query": "nvme0n1 io timeout disk full 99% ext4 journal readonly filesystem", "label": "ROUTE_STORAGE_NVME"},
                {"query": "postgres wal write error ENOSPC volume storage exhaustion", "label": "ROUTE_STORAGE_NVME"},
                {"query": "smartd nvme media error high iowait block device latency spike", "label": "ROUTE_STORAGE_NVME"},
                {"query": "x509 certificate expired handshake failure TLS 1.3 ingress gateway 525", "label": "ROUTE_TLS_INGRESS"},
                {"query": "envoy edge proxy acme renewal failed ssl cipher mismatch", "label": "ROUTE_TLS_INGRESS"},
                {"query": "https load balancer tls termination cert chain invalid", "label": "ROUTE_TLS_INGRESS"},
                {"query": "celery worker oom killed redis consumer lag queue depth 50000", "label": "ROUTE_QUEUE_WORKER"},
                {"query": "background job dead letter retry storm kafka partition rebalance", "label": "ROUTE_QUEUE_WORKER"},
                {"query": "task worker heartbeat missed broker ack timeout backlog growing", "label": "ROUTE_QUEUE_WORKER"},
            ],
            "eval": [
                {"query": "trial balance double entry payout mismatch on ledger run", "label": "ROUTE_PAYMENTS_LEDGER"},
                {"query": "ENOSPC disk full nvme0n1 readonly filesystem wal write error", "label": "ROUTE_STORAGE_NVME"},
                {"query": "x509 tls certificate expired on edge ingress gateway handshake", "label": "ROUTE_TLS_INGRESS"},
                {"query": "worker consumer lag queue depth spiking dead letter retry storm", "label": "ROUTE_QUEUE_WORKER"},
            ],
        },
    ]


def cmd_bench(args: argparse.Namespace) -> int:
    """Reproduce compile speed, latency, memory footprint, and wrong-adapter causal swap locally."""
    domains = _benchmark_domains()
    compiler = FlashLoRARidgeCompiler(backbone=args.backbone, device=args.device)
    rt = AdapterRuntime(backbone=args.backbone, device=args.device)

    with tempfile.TemporaryDirectory(prefix="graft-bench-") as tmpdir:
        tmp = Path(tmpdir)
        compiled = {}
        for dom in domains:
            out = tmp / f"{dom['name']}.graft.safetensors"
            cr = compiler.compile_from_examples(
                name=str(dom["name"]),
                classes=dom["classes"],  # type: ignore[arg-type]
                support=dom["support"],  # type: ignore[arg-type]
                out_path=out,
            )
            rt.load_adapter(cr.adapter_path, adapter_id=str(dom["name"]))
            compiled[str(dom["name"])] = cr

        matched_hits = 0
        swap_hits = 0
        total_eval = 0
        latencies: List[float] = []
        swap_times: List[float] = []

        names = [str(d["name"]) for d in domains]
        for idx, dom in enumerate(domains):
            aid = str(dom["name"])
            wrong_aid = names[(idx + 1) % len(names)]
            for ex in dom["eval"]:  # type: ignore[attr-defined]
                q = str(ex["query"])
                gold = str(ex["label"])
                res = rt.query(q, adapter_id=aid)
                if res.verdict == gold:
                    matched_hits += 1
                latencies.append(res.latency_ms)

                # Causal wrong-adapter swap control: keep target class names, swap in another domain's weights
                sw_res = rt.query(q, adapter_id=aid, override_weights_from=wrong_aid)
                if sw_res.verdict == gold:
                    swap_hits += 1
                total_eval += 1

        # Measure hot-swap latency across cached specialists
        for i in range(40):
            _, sw_ms = rt.swap(names[i % len(names)])
            swap_times.append(sw_ms)

        # Warm latency distribution
        warm_lats: List[float] = []
        sample_q = str(domains[0]["eval"][0]["query"])  # type: ignore[index]
        for _ in range(args.iters):
            r = rt.query(sample_q, adapter_id=names[0])
            warm_lats.append(r.latency_ms)

        matched_acc = 100.0 * matched_hits / max(1, total_eval)
        swap_acc = 100.0 * swap_hits / max(1, total_eval)
        causal_drop = matched_acc - swap_acc
        mean_mb = statistics.mean(cr.file_mb for cr in compiled.values())
        mean_compile_ms = statistics.mean(cr.compile_ms for cr in compiled.values())
        p50_ms = statistics.median(warm_lats)
        p95_ms = sorted(warm_lats)[int(0.95 * (len(warm_lats) - 1))]
        swap_p50_us = statistics.median(swap_times) * 1000.0

    report = {
        "backbone": rt.spec.alias,
        "layer_ratio": rt.spec.layer_ratio,
        "backend": rt.trunk.backend,
        "adapter_mb": round(mean_mb, 3),
        "compile_ms_mean": round(mean_compile_ms, 2),
        "latency_p50_ms": round(p50_ms, 3),
        "latency_p95_ms": round(p95_ms, 3),
        "hot_swap_p50_us": round(swap_p50_us, 2),
        "matched_accuracy_pct": round(matched_acc, 1),
        "wrong_adapter_swap_pct": round(swap_acc, 1),
        "causal_drop_pts": round(causal_drop, 1),
        "eval_queries": total_eval,
    }
    if args.json:
        print(json.dumps(report, indent=2))
        return 0

    print(f"{_sage('graft')} {_bold('bench')} {_dim(f'({rt.spec.alias} {rt.spec.layer_ratio} · {rt.trunk.backend})')}")
    print(f"  adapter footprint   {_bold(f'{mean_mb:.2f} MB')} per .safetensors specialist")
    print(f"  compile time        {_bold(f'{mean_compile_ms:.1f} ms')} mean (0 gradient steps)")
    print(f"  query latency       {_bold(f'{p50_ms:.3f} ms')} p50 · {p95_ms:.3f} ms p95 ({args.iters} iters)")
    print(f"  hot-swap cache      {_bold(f'{swap_p50_us:.1f} us')} p50")
    print(f"  matched accuracy    {_sage(_bold(f'{matched_acc:.1f}%'))} ({matched_hits}/{total_eval} unseen)")
    print(f"  wrong-adapter swap  {_warn(f'{swap_acc:.1f}%')} ({swap_hits}/{total_eval}) -> {_bold(f'-{causal_drop:.1f} pt')} causal proof")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="graft",
        description="Compile any codebase into a 3.5 MB neural specialist in milliseconds.",
    )
    parser.add_argument("--version", action="version", version=f"graft {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_scan = sub.add_parser("scan", help="Scan a repo and report exact files, SLOC, and adapter size")
    p_scan.add_argument("repo", nargs="?", default=".", help="Path to repository (default: .)")
    p_scan.add_argument("--backbone", default=DEFAULT_BACKBONE, choices=sorted(CHOP_PRESETS))
    p_scan.add_argument("--json", action="store_true", help="Output JSON")
    p_scan.set_defaults(func=cmd_scan)

    p_comp = sub.add_parser("compile", help="Compile a codebase or labeled examples JSON into a self-contained .safetensors specialist")
    p_comp.add_argument("repo", nargs="?", default=".", help="Path to repository (default: .)")
    p_comp.add_argument("--examples", default=None, help="JSON file with labeled specialist spec(s): {name, classes, support} or {specialists: [...]}")
    p_comp.add_argument("--out", "-o", default=None, help="Output .safetensors path (or directory for multi-specialist --examples)")
    p_comp.add_argument("--backbone", default=DEFAULT_BACKBONE, choices=sorted(CHOP_PRESETS))
    p_comp.add_argument("--rank", type=int, default=None, help="Adapter rank (default: backbone preset, or 32 for --train)")
    p_comp.add_argument("--max-classes", type=int, default=64, help="Max repo modules/subsystems to index (default: 64)")
    p_comp.add_argument("--group-by", default="auto", choices=("auto", "file", "subsystem"), help="Target grouping: auto switches to subsystem grouping for large repos")
    p_comp.add_argument("--subsystem-depth", type=int, default=2, help="Directory depth for subsystem grouping")
    p_comp.add_argument("--max-views-per-class", type=int, default=8192, help="Support views indexed per class (default: 8192)")
    p_comp.add_argument("--no-whitening", action="store_true", help="Disable ZCA whitening (enabled by default)")
    p_comp.add_argument("--whitening", action="store_true", help="(Deprecated no-op; ZCA whitening is now on by default)")
    p_comp.add_argument("--prior-tau", type=float, default=0.50, help="Menon class-prior debiasing exponent (default: 0.50, 0 disables)")
    p_comp.add_argument("--no-knn", action="store_true", help="Disable embedded int8 support kNN index (enabled by default)")
    p_comp.add_argument("--knn-index", action="store_true", help="(Deprecated no-op; kNN index is now on by default)")
    p_comp.add_argument("--knn-max-items", type=int, default=80000, help="Max quantized embeddings stored in embedded kNN index (default: 80000)")
    p_comp.add_argument("--no-lexical", action="store_true", help="Disable embedded code-aware BM25 lexical index (enabled by default)")
    p_comp.add_argument("--train", action="store_true", help="Tier-2: run LoRA contrastive fine-tuning (requires graft-ml[train])")
    p_comp.add_argument("--tier", type=int, choices=(1, 2), default=1, help="Specialist tier: 1=zero-backprop hybrid (default), 2=LoRA fine-tune")
    p_comp.add_argument("--epochs", type=int, default=3, help="LoRA epochs when --train / --tier 2 is enabled (default: 3)")
    p_comp.add_argument("--rerank", action="store_true", help="With --train: also fine-tune a Qwen3-Reranker-0.6B LoRA cross-encoder")
    p_comp.add_argument("--device", default="auto", choices=("auto", "cuda", "mps", "cpu", "numpy"))
    p_comp.add_argument("--json", action="store_true", help="Output JSON")
    p_comp.set_defaults(func=cmd_compile)

    p_q = sub.add_parser("query", help="Query a compiled .safetensors specialist adapter")
    p_q.add_argument("adapter", help="Path to compiled .safetensors adapter")
    p_q.add_argument("prompt", nargs="?", default=None, help="Question, symbol, error message, comment, or diff snippet")
    p_q.add_argument("--batch", default=None, help="Optional newline-delimited text or JSON file of queries to score in one process")
    p_q.add_argument("--top-k", type=int, default=5, help="Number of ranked predictions")
    p_q.add_argument("--cuda-graph", action="store_true", help="Force CUDA Graph replay on CUDA (enabled by default)")
    p_q.add_argument("--no-cuda-graph", action="store_true", help="Disable CUDA Graph replay on CUDA")
    p_q.add_argument("--device", default="auto", choices=("auto", "cuda", "mps", "cpu", "numpy"))
    p_q.add_argument("--json", action="store_true", help="Output JSON")
    p_q.set_defaults(func=cmd_query)

    p_srv = sub.add_parser("serve", help="Start the multi-adapter hot-swap HTTP server")
    p_srv.add_argument("adapters_dir", help="Directory containing .safetensors adapters")
    p_srv.add_argument("--host", default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=8787)
    p_srv.add_argument("--backbone", default=DEFAULT_BACKBONE, choices=sorted(CHOP_PRESETS))
    p_srv.add_argument("--device", default="auto", choices=("auto", "cuda", "mps", "cpu", "numpy"))
    p_srv.set_defaults(func=cmd_serve)

    p_b = sub.add_parser("bench", help="Run local latency, memory, and causal wrong-adapter benchmark")
    p_b.add_argument("--backbone", default=DEFAULT_BACKBONE, choices=sorted(CHOP_PRESETS))
    p_b.add_argument("--device", default="auto", choices=("auto", "cuda", "mps", "cpu", "numpy"))
    p_b.add_argument("--iters", type=int, default=50, help="Warm latency iterations")
    p_b.set_defaults(func=cmd_bench)
    p_b.add_argument("--json", action="store_true", help="Output JSON")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
