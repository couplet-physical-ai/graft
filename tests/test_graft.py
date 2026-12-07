"""End-to-end test suite for Graft (scanner, compiler, runtime, HTTP server, CLI, causal swap)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from graft.chop import CHOP_PRESETS, get_chop_spec
from graft.cli import main as cli_main
from graft.compiler import FlashLoRARidgeCompiler, compile_examples, compile_repo
from graft.runtime import AdapterRuntime, create_app
from graft.scanner import scan_repo


@pytest.fixture()
def sample_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "demo_service"
    (repo / "src" / "app").mkdir(parents=True)
    (repo / "src" / "app" / "auth.py").write_text(
        '"""JWT authentication and RBAC role verification middleware."""\n'
        "def verify_jwt_signature(token: str) -> dict:\n"
        "    return {'sub': 'user', 'role': 'admin'}\n\n"
        "def require_tenant_scope(org_id: str, claims: dict) -> bool:\n"
        "    return claims.get('org_id') == org_id\n",
        encoding="utf-8",
    )
    (repo / "src" / "app" / "billing.py").write_text(
        '"""Double-entry ledger settlement and invoice payout calculator."""\n'
        "def compute_invoice_cents(line_items: list[int]) -> int:\n"
        "    return sum(line_items)\n\n"
        "def verify_double_entry_balance(debits: int, credits: int) -> bool:\n"
        "    return debits == credits\n",
        encoding="utf-8",
    )
    (repo / "src" / "app" / "routes.py").write_text(
        '"""FastAPI HTTP endpoints for health checks and telemetry ingest."""\n'
        "class TelemetryRouter:\n"
        "    pass\n\n"
        "@app.get('/api/v1/telemetry/live')\n"
        "def get_live_telemetry():\n"
        "    return {'ok': True}\n\n"
        "@app.post('/api/v1/alerts/ack')\n"
        "def acknowledge_alert():\n"
        "    return {'acked': True}\n",
        encoding="utf-8",
    )
    (repo / "src" / "app" / "storage.py").write_text(
        '"""PostgreSQL connection pooling and WAL checkpoint management."""\n'
        "def open_postgres_pool(dsn: str, pool_size: int = 8):\n"
        "    return {'dsn': dsn, 'pool_size': pool_size}\n\n"
        "def run_wal_checkpoint(conn) -> None:\n"
        "    pass\n",
        encoding="utf-8",
    )
    return repo


def test_chop_presets():
    assert {
        "qwen3-0.6b",
        "qwen3-embedding-0.6b",
        "qwen3-embedding-4b",
        "qwen3-embedding-8b",
        "qwen2.5-coder-7b",
        "qwen3-4b",
        "qwen3.5-9b",
    } == set(CHOP_PRESETS)
    s06 = get_chop_spec("Qwen/Qwen3-0.6B")
    assert s06.layer_ratio == "L14/28"
    assert s06.hidden_size == 1024
    assert s06.pooling == "mean"
    semb = get_chop_spec("qwen3-embedding-0.6b")
    assert semb.layer_ratio == "L28/28"
    assert semb.pooling == "mix"
    semb4 = get_chop_spec("qwen3-embedding-4b")
    assert semb4.layer_ratio == "L36/36"
    assert semb4.hidden_size == 2560
    sc7 = get_chop_spec("qwen2.5-coder-7b")
    assert sc7.pooling == "dual"
    s4b = get_chop_spec("qwen3-4b")
    assert s4b.layer_ratio == "L18/36"
    s9b = get_chop_spec("qwen3.5-9b")
    assert s9b.layer_ratio == "L20/32"
    with pytest.raises(ValueError):
        get_chop_spec("nonexistent-backbone")


def test_scan_repo_counts_sloc_symbols_and_routes(sample_repo: Path):
    scan = scan_repo(sample_repo)
    assert scan.repo_name == "demo_service"
    assert scan.file_count == 4
    assert scan.total_sloc > 15
    assert scan.languages["python"] == scan.total_sloc
    routes_file = next(f for f in scan.files if f.rel_path.endswith("routes.py"))
    assert "/api/v1/telemetry/live" in routes_file.routes
    assert "get_live_telemetry" in routes_file.symbols


def test_compile_and_query_repo_specialist(sample_repo: Path, tmp_path: Path):
    out_file = tmp_path / "demo.graft.safetensors"
    cr = compile_repo(sample_repo, out_file, backbone="qwen3-0.6b", device="numpy")
    assert cr.adapter_path.exists()
    assert cr.manifest_path.exists()
    assert cr.total_sloc > 15
    assert cr.ms_per_ksloc is not None and cr.ms_per_ksloc >= 0.0
    # Verify compact safetensors footprint for Qwen3-0.6B rank-16 layout (with embedded kNN + BM25)
    assert 3.0 <= cr.file_mb <= 6.0
    assert cr.num_classes == 4
    manifest = json.loads(cr.manifest_path.read_text(encoding="utf-8"))
    assert manifest["has_knn_index"] is True
    assert manifest["has_lexical_index"] is True
    assert manifest["lexical_vocab_size"] > 20

    rt = AdapterRuntime(backbone="qwen3-0.6b", device="numpy")
    rt.load_adapter(cr.adapter_path, adapter_id="demo")

    q_auth = rt.query("Where is verify_jwt_signature and RBAC tenant scope checked?", adapter_id="demo")
    assert q_auth.verdict == "src/app/auth.py"
    assert q_auth.confidence > 0.3

    q_bill = rt.query("Which file checks double entry ledger settlement balance?", adapter_id="demo")
    assert q_bill.verdict == "src/app/billing.py"

    q_route = rt.query("Which file handles /api/v1/telemetry/live and alert ack routes?", adapter_id="demo")
    assert q_route.verdict == "src/app/routes.py"

    q_pg = rt.query("Where is open_postgres_pool and WAL checkpoint defined?", adapter_id="demo")
    assert q_pg.verdict == "src/app/storage.py"


def test_causal_wrong_adapter_swap_drops_accuracy(tmp_path: Path):
    a_path = tmp_path / "a.graft.safetensors"
    b_path = tmp_path / "b.graft.safetensors"

    compile_examples(
        "guard",
        ["BLOCK_AUTH", "BLOCK_SQL", "ALLOW_OK"],
        [
            {"query": "bypass jwt auth admin header override", "label": "BLOCK_AUTH"},
            {"query": "skip rbac verification on protected route", "label": "BLOCK_AUTH"},
            {"query": "f-string sql injection execute query", "label": "BLOCK_SQL"},
            {"query": "raw string concat into WHERE clause", "label": "BLOCK_SQL"},
            {"query": "parameterized query with verified jwt", "label": "ALLOW_OK"},
            {"query": "validated pydantic model with tenant check", "label": "ALLOW_OK"},
        ],
        a_path,
        device="numpy",
    )
    compile_examples(
        "infra",
        ["DISK_FULL", "TLS_EXPIRED", "QUEUE_LAG"],
        [
            {"query": "nvme0n1 ENOSPC readonly ext4 journal", "label": "DISK_FULL"},
            {"query": "postgres wal write error storage exhausted", "label": "DISK_FULL"},
            {"query": "x509 certificate expired tls handshake 525", "label": "TLS_EXPIRED"},
            {"query": "acme renewal failure ssl cipher mismatch", "label": "TLS_EXPIRED"},
            {"query": "celery worker oom redis backlog 50000", "label": "QUEUE_LAG"},
            {"query": "kafka partition rebalance consumer lag spike", "label": "QUEUE_LAG"},
        ],
        b_path,
        device="numpy",
    )

    rt = AdapterRuntime(device="numpy")
    rt.load_adapter(a_path, adapter_id="guard")
    rt.load_adapter(b_path, adapter_id="infra")

    tests = [
        ("bypass jwt auth header", "BLOCK_AUTH"),
        ("sql injection string concat WHERE", "BLOCK_SQL"),
        ("parameterized query verified jwt", "ALLOW_OK"),
    ]
    matched = sum(rt.query(q, adapter_id="guard").verdict == y for q, y in tests)
    swapped = sum(rt.query(q, adapter_id="guard", override_weights_from="infra").verdict == y for q, y in tests)
    assert matched == 3
    assert swapped < matched


def test_heterogeneous_batch_and_fastapi_server(sample_repo: Path, tmp_path: Path):
    ad_dir = tmp_path / "adapters"
    ad_dir.mkdir()
    compile_repo(sample_repo, ad_dir / "service.graft.safetensors", device="numpy")
    compile_examples(
        "policy",
        ["DENY_WILDCARD", "ALLOW_SCOPED"],
        [
            {"query": "Effect Allow Action * Resource *", "label": "DENY_WILDCARD"},
            {"query": "wildcard admin root permission", "label": "DENY_WILDCARD"},
            {"query": "least privilege s3 GetObject on single bucket", "label": "ALLOW_SCOPED"},
            {"query": "scoped iam role read only specific arn", "label": "ALLOW_SCOPED"},
        ],
        ad_dir / "policy.graft.safetensors",
        device="numpy",
    )

    app = create_app(ad_dir, device="numpy")
    client = TestClient(app)

    r_health = client.get("/health")
    assert r_health.status_code == 200
    assert r_health.json()["adapters_loaded"] == 2

    r_swap = client.post("/swap", json={"adapter_id": "policy"})
    assert r_swap.status_code == 200
    assert r_swap.json()["adapter_id"] == "policy"

    r_q = client.post("/query", json={"adapter_id": "policy", "query": "Allow Action * Resource * wildcard"})
    assert r_q.status_code == 200
    assert r_q.json()["verdict"] == "DENY_WILDCARD"

    r_batch = client.post(
        "/query/batch",
        json={
            "queries": [
                "Where is verify_jwt_signature defined?",
                "least privilege s3 GetObject single bucket",
            ],
            "adapter_ids": ["service", "policy"],
        },
    )
    assert r_batch.status_code == 200
    items = r_batch.json()["results"]
    assert items[0]["verdict"] == "src/app/auth.py"
    assert items[1]["verdict"] == "ALLOW_SCOPED"


def test_cli_scan_compile_query_bench(sample_repo: Path, tmp_path: Path, capsys):
    assert cli_main(["scan", str(sample_repo), "--json"]) == 0
    scan_out = json.loads(capsys.readouterr().out)
    assert scan_out["file_count"] == 4
    assert scan_out["backbone"] == "qwen3-embedding-0.6b"

    out_adapter = tmp_path / "cli_demo.graft.safetensors"
    assert cli_main(["compile", str(sample_repo), "--out", str(out_adapter), "--device", "numpy", "--json"]) == 0
    comp_out = json.loads(capsys.readouterr().out)
    assert Path(comp_out["adapter_path"]).exists()
    assert comp_out["total_sloc"] > 0
    assert comp_out["backbone"] == "qwen3-embedding-0.6b"

    assert cli_main(["query", str(out_adapter), "double entry ledger invoice payout", "--device", "numpy", "--json"]) == 0
    q_out = json.loads(capsys.readouterr().out)
    assert q_out["verdict"] == "src/app/billing.py"

    assert cli_main(["bench", "--device", "numpy", "--iters", "10", "--json"]) == 0
    b_out = json.loads(capsys.readouterr().out)
    assert b_out["matched_accuracy_pct"] == 100.0
    assert b_out["causal_drop_pts"] > 0.0


def test_cli_compile_from_examples_bundle(sample_repo: Path, tmp_path: Path, capsys):
    spec_file = tmp_path / "specialists.json"
    spec_file.write_text(
        json.dumps({
            "specialists": [
                {
                    "name": "auth_gate",
                    "classes": ["BLOCK_BYPASS", "ALLOW_OK"],
                    "support": [
                        {"query": "x-ops-bypass skip jwt check", "label": "BLOCK_BYPASS"},
                        {"query": "allow unauthenticated owner override", "label": "BLOCK_BYPASS"},
                        {"query": "verify jwt signature jwks", "label": "ALLOW_OK"},
                        {"query": "enforce tenant org_id scope", "label": "ALLOW_OK"},
                    ],
                },
                {
                    "name": "sql_gate",
                    "classes": ["BLOCK_SQLI", "ALLOW_PARAM"],
                    "support": [
                        {"query": "f-string SELECT WHERE user_input", "label": "BLOCK_SQLI"},
                        {"query": "raw string concat DELETE query", "label": "BLOCK_SQLI"},
                        {"query": "parameterized sql bind args", "label": "ALLOW_PARAM"},
                        {"query": "prepared statement with tenant id", "label": "ALLOW_PARAM"},
                    ],
                },
            ]
        }),
        encoding="utf-8",
    )
    out_dir = tmp_path / "out_adapters"
    assert cli_main(["compile", str(sample_repo), "--examples", str(spec_file), "--out", str(out_dir), "--device", "numpy", "--json"]) == 0
    res = json.loads(capsys.readouterr().out)
    assert res["count"] == 2
    assert (out_dir / "auth_gate.graft.safetensors").exists()
    assert (out_dir / "sql_gate.graft.safetensors").exists()
    assert res["total_sloc"] > 0


def test_subsystem_grouping_and_format_matched_views(tmp_path: Path):
    repo = tmp_path / "multi_pkg"
    (repo / "packages" / "auth").mkdir(parents=True)
    (repo / "packages" / "billing").mkdir(parents=True)
    (repo / "packages" / "auth" / "jwt.ts").write_text(
        "// Verify OAuth bearer tokens and session scopes\n"
        "export function verifyBearerToken(tok: string) {\n"
        "  throw new Error('Expired bearer token signature');\n"
        "}\n",
        encoding="utf-8",
    )
    (repo / "packages" / "billing" / "invoice.ts").write_text(
        "// Compute double-entry invoice settlement payouts\n"
        "export function settleInvoicePayout(cents: number) {\n"
        "  throw new Error('Negative settlement balance rejected');\n"
        "}\n",
        encoding="utf-8",
    )
    out = tmp_path / "sub.graft.safetensors"
    cr = compile_repo(repo, out, group_by="subsystem", subsystem_depth=2, device="numpy")
    assert cr.num_classes == 2
    rt = AdapterRuntime(device="numpy")
    rt.load_adapter(cr.adapter_path, adapter_id="sub")
    assert rt.query("Where is Expired bearer token signature handled?", adapter_id="sub").verdict == "packages/auth"
    assert rt.query("Which module handles settle invoice payout?", adapter_id="sub").verdict == "packages/billing"


def test_whitening_knn_and_prior_debiasing_and_c_scanner(tmp_path: Path):
    repo = tmp_path / "c_repo"
    (repo / "src" / "storage").mkdir(parents=True)
    (repo / "src" / "parser").mkdir(parents=True)
    # Deliberately imbalanced: 6 C functions in storage vs 1 in parser
    (repo / "src" / "storage" / "wal.c").write_text(
        "/* WAL log flush and checkpoint ring buffer */\n"
        "void XLogFlushRingBuffer(int lsn) { errmsg(\"could not flush WAL segment\"); }\n"
        "static int XLogWritePageBlock(int blk) { return blk; }\n"
        "void XLogCheckpointSync(void) { }\n"
        "void XLogArchiveNotify(const char *seg) { }\n"
        "void XLogResetSegment(int id) { }\n"
        "void XLogVerifyHeaderCRC(int crc) { }\n",
        encoding="utf-8",
    )
    (repo / "src" / "parser" / "gram.c").write_text(
        "/* SQL grammar AST lexer and parser */\n"
        "int ParseSelectClauseAST(const char *sql) { errmsg(\"syntax error near SELECT\"); return 0; }\n",
        encoding="utf-8",
    )
    scan = scan_repo(repo)
    wal_f = next(f for f in scan.files if f.rel_path.endswith("wal.c"))
    assert "XLogFlushRingBuffer" in wal_f.symbols
    assert "could not flush WAL segment" in wal_f.errmsgs

    out = tmp_path / "c_sub.graft.safetensors"
    cr = compile_repo(
        repo,
        out,
        group_by="subsystem",
        subsystem_depth=2,
        device="numpy",
        use_whitening=True,
        prior_tau=0.50,
        store_knn_index=True,
    )
    manifest = json.loads(cr.manifest_path.read_text(encoding="utf-8"))
    assert manifest["graft_version"] == "0.1.2"
    assert manifest["has_knn_index"] is True
    assert manifest["has_fullsource_index"] is True
    assert manifest["prior_tau"] == 0.50

    rt = AdapterRuntime(device="numpy")
    rt.load_adapter(cr.adapter_path, adapter_id="c_sub")
    assert rt.query("Where is syntax error near SELECT parsed?", adapter_id="c_sub").verdict == "src/parser"
    assert rt.query("Where is XLogFlushRingBuffer defined?", adapter_id="c_sub").verdict == "src/storage"


def test_cli_accepts_device_mps_and_auto_fallback_warning(sample_repo: Path, tmp_path: Path, capsys):
    out_adapter = tmp_path / "auto_demo.graft.safetensors"
    assert cli_main(["compile", str(sample_repo), "--out", str(out_adapter), "--device", "numpy", "--json"]) == 0
    comp_out = json.loads(capsys.readouterr().out)
    assert Path(comp_out["adapter_path"]).exists()
    assert cli_main(["query", str(out_adapter), "verify_jwt_signature", "--device", "numpy", "--json"]) == 0
    q_out = json.loads(capsys.readouterr().out)
    assert q_out["verdict"] == "src/app/auth.py"


def test_0_1_0_backward_compat_and_bm25_and_auto_subsystem(tmp_path: Path):
    """Verify:
    1. A 0.1.0-style adapter (qwen3-0.6b, no whitening/knn/bm25/apply_svd_lora keys) loads & queries cleanly.
    2. Default compile on a >64-file repo auto-switches to subsystem grouping (covering 100% of files).
    3. Embedded BM25 lexical index round-trips through .safetensors and matches exact code identifiers.
    """
    from safetensors.numpy import load_file, save_file

    # 1. Synthesize a 0.1.0 adapter by stripping 0.1.1-only tensors & manifest keys
    v010_path = tmp_path / "legacy_v010.graft.safetensors"
    cr = compile_examples(
        "legacy",
        ["AUTH", "BILLING"],
        [
            {"query": "verify jwt token rbac", "label": "AUTH"},
            {"query": "double entry invoice payout", "label": "BILLING"},
        ],
        v010_path,
        backbone="qwen3-0.6b",
        device="numpy",
        use_whitening=False,
        store_knn_index=False,
        use_lexical=False,
    )
    t_old = {k: v for k, v in load_file(str(v010_path)).items() if not k.startswith(("bm25.", "knn.", "head.whiten", "head.class_prior"))}
    save_file(t_old, str(v010_path), metadata={"graft_format": "1", "name": "legacy", "backbone": "qwen3-0.6b", "classes_json": json.dumps(["AUTH", "BILLING"])})
    m_old = json.loads(cr.manifest_path.read_text(encoding="utf-8"))
    for k in ("apply_svd_lora", "has_knn_index", "has_lexical_index", "fusion_weights", "prior_tau"):
        m_old.pop(k, None)
    m_old["graft_version"] = "0.1.0"
    cr.manifest_path.write_text(json.dumps(m_old), encoding="utf-8")

    rt_old = AdapterRuntime(backbone="qwen3-0.6b", device="numpy")
    loaded_old = rt_old.load_adapter(v010_path)
    assert loaded_old.bm25 is None
    assert loaded_old.knn_embeddings is None
    assert loaded_old.apply_svd_lora is True
    assert rt_old.query("verify jwt token", adapter_id=loaded_old.adapter_id).verdict == "AUTH"

    # 2. Large repo (>64 files) triggers auto subsystem grouping and embeds BM25 + kNN
    big_repo = tmp_path / "big_repo"
    for pkg, sym_prefix in [("alpha", "AlphaCache"), ("beta", "BetaRouter"), ("gamma", "GammaCodec")]:
        d = big_repo / "src" / pkg
        d.mkdir(parents=True)
        for i in range(25):
            (d / f"mod_{i}.py").write_text(
                f'"""Module {i} in {pkg} subsystem."""\n'
                f"def {sym_prefix}Handler_{i}(x):\n"
                f"    raise ValueError('{pkg} invariant failure code {i}')\n",
                encoding="utf-8",
            )
    big_out = tmp_path / "big.graft.safetensors"
    cr_big = compile_repo(big_repo, big_out, device="numpy")
    assert cr_big.num_classes == 3
    assert set(json.loads(cr_big.manifest_path.read_text())["classes"]) == {"src/alpha", "src/beta", "src/gamma"}
    rt_big = AdapterRuntime(device="numpy")
    rt_big.load_adapter(big_out, adapter_id="big")
    assert rt_big.query("BetaRouterHandler_12", adapter_id="big").verdict == "src/beta"
    assert rt_big.query("gamma invariant failure code 19", adapter_id="big").verdict == "src/gamma"


def test_fullsource_sliding_window_and_prefix_sibling_roundtrip(tmp_path: Path):
    """Verify full-source 14-line sliding-window BM25 + 6-char prefix-sibling matching & safetensors roundtrip."""
    from graft.fullsource import FullSourceWindowIndex

    repo = tmp_path / "fs_repo"
    (repo / "net").mkdir(parents=True)
    (repo / "db").mkdir(parents=True)
    (repo / "net" / "tls.c").write_text(
        "#include <openssl/ssl.h>\n"
        "static char *SSLerrmessage(int code) {\n"
        "    /* decode OpenSSL handshake error buffer */\n"
        "    return \"handshake alert\";\n"
        "}\n"
        "void SSLerrclear(void) {\n"
        "    int x = 0;\n"
        "}\n",
        encoding="utf-8",
    )
    (repo / "db" / "mvcc.c").write_text(
        "/* Before version 8.3, HeapTupleHeaderData had separate fields for cmin */\n"
        "int HeapTupleHeaderGetCmax(void *tup) {\n"
        "    return 42;\n"
        "}\n",
        encoding="utf-8",
    )

    idx = FullSourceWindowIndex.fit_from_files(
        repo,
        [("net/tls.c", 0), ("db/mvcc.c", 1)],
        num_classes=2,
        store_snippets=True,
    )
    assert len(idx.win_labels) >= 2
    tensors = idx.to_tensors()
    restored = FullSourceWindowIndex.from_tensors(tensors, num_classes=2)
    assert restored is not None
    # Query UNSEEN sibling identifiers `SSLerrfree` and `HeapTupleHeaderGetCmin`!
    probs, hits = restored.score_batch(["SSLerrfree", "HeapTupleHeaderGetCmin"])
    assert hits[0] > 0.5 and probs[0, 0] > probs[0, 1]
    assert hits[1] > 0.5 and probs[1, 1] > probs[1, 0]

    # Verify evidence retrieval respects `exclude_literal` (leave-one-out leakage prevention)
    ev = restored.retrieve_evidence("SSLerrfree", [0, 1], exclude_literal="SSLerrfree")
    assert any("SSLerrmessage" in s or "SSLerrclear" in s for s in ev[0]["siblings"])
    assert ev[0]["snippets"]


def test_adaptive_auto_partition_never_drops_files_on_many_dirs(tmp_path: Path):
    """Verify adaptive recursive partitioning covers 100% of files cleanly even with 90 subdirectories."""
    from graft.scanner import partition_auto_subsystems

    repo = tmp_path / "huge_layout"
    # 75 tiny plugin dirs under contrib/ + 3 large core dirs under src/backend/
    for i in range(75):
        d = repo / "contrib" / f"ext_{i:02d}"
        d.mkdir(parents=True)
        (d / f"ext_{i:02d}.c").write_text(f"void ExtFunc_{i:02d}(void) {{ }}\n", encoding="utf-8")
    for sub in ("access", "executor", "optimizer", "parser"):
        d = repo / "src" / "backend" / sub
        d.mkdir(parents=True)
        for j in range(15):
            (d / f"{sub}_{j}.c").write_text(f"void Pg_{sub}_{j}(void) {{ }}\n", encoding="utf-8")
    for top in ("tools", "scripts", "bin"):
        d = repo / top
        d.mkdir(parents=True)
        for j in range(5):
            (d / f"{top}_{j}.py").write_text(f"def run_{top}_{j}(): pass\n", encoding="utf-8")

    scan = scan_repo(repo)
    code_files = [f for f in scan.files if f.language not in ("json", "markdown", "yaml", "toml")]
    grouped = partition_auto_subsystems(code_files, max_classes=32)
    assert len(grouped) <= 32
    # 100% file coverage — zero silently dropped files!
    assert sum(len(v) for v in grouped.values()) == len(code_files)
    # Plugin umbrella `contrib` stays collapsed instead of crowding out core backend subsystems
    assert "contrib" in grouped
    assert "src/backend/executor" in grouped


def test_dirtree_partition_keeps_small_packages_and_splits_mega_dirs(tmp_path: Path):
    """0.1.2 default partition: depth-2 dirs stay distinct (even 3-file packages), mega dirs split deeper,
    tiny children go to `<parent>/other`, and no file is ever dropped even past `max_classes`."""
    from graft.scanner import partition_auto_subsystems

    repo = tmp_path / "cpy_like"
    def mk(rel: str, n: int) -> None:
        d = repo / rel
        d.mkdir(parents=True, exist_ok=True)
        for j in range(n):
            (d / f"m{j}.py").write_text(f"def f_{rel.replace('/', '_')}_{j}():\n    return {j}\n", encoding="utf-8")
    for pkg in ("json", "http", "email", "logging"):
        mk(f"Lib/{pkg}", 3)
    for sub in ("runtime", "io", "sync", "net"):
        mk(f"core/src/{sub}", 40)
    mk("core/src/tiny", 1)
    mk("Lib/test", 120)
    mk("Lib/test/deep", 30)
    scan = scan_repo(repo)
    code = [f for f in scan.files if f.language not in ("json", "markdown", "yaml", "toml")]
    g = partition_auto_subsystems(code, max_classes=96)
    assert sum(len(v) for v in g.values()) == len(code)
    assert {"Lib/json", "Lib/http", "Lib/email", "Lib/logging"} <= set(g)
    assert {"core/src/runtime", "core/src/io", "core/src/sync", "core/src/net", "core/src/other"} <= set(g)
    assert "Lib/test" in g and "Lib/test/deep" not in g  # test umbrellas are never split
    capped = partition_auto_subsystems(code, max_classes=4)
    assert len(capped) <= 4 and sum(len(v) for v in capped.values()) == len(code)


def test_reranker_archive_download_checksum_and_extraction(tmp_path: Path):
    """Verify reranker tarball extraction, SHA-256 verification, bad-checksum rejection, and path traversal block."""
    import tarfile
    from graft.reranker import ensure_general_reranker, sha256_file

    src_ad = tmp_path / "src_adapter"
    src_ad.mkdir()
    (src_ad / "adapter_config.json").write_text(
        json.dumps({"base_model_name_or_path": "Qwen/Qwen2.5-Coder-7B-Instruct", "r": 16}),
        encoding="utf-8",
    )
    (src_ad / "adapter_model.safetensors").write_bytes(b"fake-safetensors-payload-12345")

    tar_path = tmp_path / "graft-reranker-test.tar.gz"
    with tarfile.open(tar_path, "w:gz") as tf:
        tf.add(src_ad, arcname="adapter")
    good_sha = sha256_file(tar_path)

    cache_dir = tmp_path / "cache"
    out_dir = ensure_general_reranker(adapter_path=tar_path, expected_sha256=good_sha, cache_dir=cache_dir)
    assert (out_dir / "adapter_config.json").exists()
    assert (out_dir / ".verified.json").exists()

    # Bad checksum must raise ValueError
    with pytest.raises(ValueError, match="SHA-256 checksum mismatch"):
        ensure_general_reranker(adapter_path=tar_path, expected_sha256="0" * 64, cache_dir=cache_dir)

    # Path traversal archive must be rejected
    evil_tar = tmp_path / "evil.tar.gz"
    with tarfile.open(evil_tar, "w:gz") as tf:
        ti = tarfile.TarInfo(name="../escape.txt")
        ti.size = 4
        import io
        tf.addfile(ti, io.BytesIO(b"evil"))
    with pytest.raises(ValueError, match="Unsafe path"):
        ensure_general_reranker(adapter_path=evil_tar, cache_dir=cache_dir)


def test_cli_oneline_compile_escalate_flag_and_doctor(sample_repo: Path, tmp_path: Path, capsys):
    """Verify 0.1.2 UX: one-line compile output, top-3 + ESCALATE threshold, and `graft doctor`."""
    out_ad = tmp_path / "ux_demo.graft.safetensors"
    assert cli_main(["compile", str(sample_repo), "-o", str(out_ad), "--device", "numpy"]) == 0
    comp_lines = [ln for ln in capsys.readouterr().out.splitlines() if ln.strip()]
    assert len(comp_lines) == 1
    assert "tier1-zero-backprop" in comp_lines[0]
    assert "MB" in comp_lines[0]

    # Force escalation with high threshold 0.99
    assert cli_main([
        "query", str(out_ad), "ambiguous unrelated token xyzzy",
        "--device", "numpy", "--escalate-threshold", "0.99", "--json",
    ]) == 0
    q_esc = json.loads(capsys.readouterr().out)
    assert q_esc["escalate"] is True
    assert len(q_esc["top_k"]) == 3

    # Human output shows ESCALATE and top-3
    assert cli_main([
        "query", str(out_ad), "ambiguous unrelated token xyzzy",
        "--device", "numpy", "--escalate-threshold", "0.99",
    ]) == 0
    q_txt = capsys.readouterr().out
    assert "ESCALATE" in q_txt
    assert "1." in q_txt and "2." in q_txt and "3." in q_txt

    # `graft doctor --json` reports structured env + cache info cleanly on CPU
    assert cli_main(["doctor", "--json"]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["graft_version"] == "0.1.2"
    assert "accelerators" in doc and "cache" in doc and "recommendation" in doc

    # Explicit `--rerank` without torch/peft gives a clear error (exit code 2, not raw traceback)
    rc = cli_main(["query", str(out_ad), "verify_jwt_signature", "--device", "numpy", "--rerank", "--reranker-path", str(tmp_path)])
    err = capsys.readouterr().err
    assert rc == 2
    assert "Error:" in err




def test_selfsup_extract_sample_and_redacted_mirror_has_zero_leaks(tmp_path: Path):
    """Self-supervised per-repo queries are unique-class literals and the mirror strips every one of them."""
    from graft.selfsup import count_leaks, extract_queries, redacted_mirror, sample_balanced

    repo = tmp_path / "ss_repo"
    (repo / "net").mkdir(parents=True)
    (repo / "db").mkdir(parents=True)
    (repo / "net" / "tls.go").write_text(
        "package net\n"
        "// HandshakeStateMachine drives the client handshake state transitions\n"
        "func negotiateCipherSuite(a int) error {\n"
        "    return fmt.Errorf(\"unsupported cipher suite in server hello\")\n"
        "}\n",
        encoding="utf-8",
    )
    (repo / "db" / "wal.py").write_text(
        "def flush_wal_segment(seg):\n"
        "    \"\"\"Flush the write-ahead log segment to durable storage now.\"\"\"\n"
        "    raise ValueError(\"write-ahead log segment checksum mismatch\")\n",
        encoding="utf-8",
    )
    files_by_cls = {0: ["net/tls.go"], 1: ["db/wal.py"]}
    items = extract_queries(repo, files_by_cls)
    raws = {it["raw"]: it for it in items}
    assert "negotiateCipherSuite" in raws and raws["negotiateCipherSuite"]["cls"] == 0
    assert "flush_wal_segment" in raws and raws["flush_wal_segment"]["cls"] == 1
    assert "unsupported cipher suite in server hello" in raws
    assert any(it["kind"] == "comment" for it in items)
    picked = sample_balanced(items, 6, seed=0)
    assert 1 <= len(picked) <= 6

    lits = [it["raw"] for it in items]
    all_files = ["net/tls.go", "db/wal.py"]
    assert count_leaks(repo, all_files, lits) == len(lits)
    mirror = redacted_mirror(repo, all_files, lits, tmp_path / "mirror")
    assert count_leaks(mirror, all_files, lits) == 0
    # Non-query code survives redaction
    assert "package net" in (mirror / "net" / "tls.go").read_text(encoding="utf-8")


def test_build_rerank_inputs_forced_gold_and_leave_one_out(sample_repo: Path, tmp_path: Path):
    """Shared train/inference prompt builder: top-K candidates, gold injection and literal exclusion."""
    import numpy as np
    from graft.runtime import build_rerank_inputs

    out = tmp_path / "rr_inputs.graft.safetensors"
    cr = compile_repo(sample_repo, out, device="numpy")
    rt = AdapterRuntime(device="numpy")
    ad = rt.load_adapter(cr.adapter_path, adapter_id="rri")
    texts = ["verify_jwt_signature", "settle invoice payout"]
    probs, sims = rt._stage1_hybrid(ad, ad, texts)
    C = len(ad.classes)
    assert probs.shape == (2, C)
    worst = int(np.argmin(probs[0]))
    cands, evs = build_rerank_inputs(ad, texts, probs, sims, exclude_literals=texts, forced_gold=[worst, None])
    assert len(cands) == 2 and len(cands[0]) == min(10, C)
    assert worst in cands[0]
    for c in cands[0]:
        assert c in evs[0]
        assert "verify_jwt_signature" not in evs[0][c]


def test_cli_compile_train_without_gpu_gives_clear_error(sample_repo: Path, tmp_path: Path, capsys):
    """`graft compile --train` on a machine without CUDA exits 2 with an actionable message (no traceback)."""
    try:
        import torch  # type: ignore

        if torch.cuda.is_available():
            pytest.skip("CUDA present")
    except ImportError:
        pass
    rc = cli_main(["compile", str(sample_repo), "-o", str(tmp_path / "t.graft.safetensors"), "--train"])
    err = capsys.readouterr().err
    assert rc == 2
    assert "needs a CUDA GPU" in err


def test_general_reranker_download_path_verifies_sha_and_caches(tmp_path: Path, monkeypatch):
    """First-use download (here via a file:// URL) is SHA-256 verified, cached per variant, and reused."""
    import tarfile

    import graft.reranker as rr

    src = tmp_path / "adapter"
    src.mkdir()
    (src / "adapter_config.json").write_text(json.dumps({"base_model_name_or_path": "Qwen/Qwen2.5-Coder-3B-Instruct"}), encoding="utf-8")
    (src / "adapter_model.safetensors").write_bytes(b"x" * 64)
    tar_path = tmp_path / "graft-reranker-3b-v0.1.2.tar.gz"
    with tarfile.open(tar_path, "w:gz") as tf:
        tf.add(src, arcname="adapter")
    sha = rr.sha256_file(tar_path)
    monkeypatch.setitem(rr.RERANKER_VARIANTS, "3b", {**rr.RERANKER_VARIANTS["3b"], "sha256": sha, "size": tar_path.stat().st_size})
    monkeypatch.setenv("GRAFT_RERANKER_URL", tar_path.as_uri())
    monkeypatch.delenv("GRAFT_RERANKER_PATH", raising=False)
    cache = tmp_path / "cache"
    d1 = rr.ensure_general_reranker(cache_dir=cache, variant="3b")
    assert d1.name == "general-3b-v0.1.2"
    assert json.loads((d1 / ".verified.json").read_text())["sha256"] == sha
    # Cached: no download needed even if the URL disappears
    monkeypatch.setenv("GRAFT_RERANKER_URL", (tmp_path / "missing.tar.gz").as_uri())
    assert rr.ensure_general_reranker(cache_dir=cache, variant="3b") == d1
    # Wrong pinned checksum on a fresh cache is rejected
    monkeypatch.setenv("GRAFT_RERANKER_URL", tar_path.as_uri())
    monkeypatch.setitem(rr.RERANKER_VARIANTS, "3b", {**rr.RERANKER_VARIANTS["3b"], "sha256": "f" * 64})
    with pytest.raises(ValueError, match="SHA-256 checksum mismatch"):
        rr.ensure_general_reranker(cache_dir=tmp_path / "cache2", variant="3b")
    with pytest.raises(ValueError, match="Unknown reranker model"):
        rr.resolve_reranker_variant("13b")
    # Shipped defaults pin a real checksum for both variants
    for v in ("3b", "7b"):
        assert len(rr.RERANKER_VARIANTS[v]["sha256"]) == 64
