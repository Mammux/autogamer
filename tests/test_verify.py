import os

import torch

from autogamer.cli import main
from autogamer.eval.evaluate import EvalConfig
from autogamer.html_report import generate_report
from autogamer.search import RunStore, SearchConfig, run_search
from autogamer.search.verify import verify_run
from autogamer.rules import BUILTINS
from autogamer.rules.program import program_hash


def _tiny(fidelity):
    return EvalConfig(
        fidelity=fidelity,
        rounds=2,
        seeds=1,
        games_anchor=4,
        games_ladder=4,
        games_gap=4,
        games_strong=4,
        use_solver=False,
        playouts=4,
        train_overrides={"games_per_round": 16, "updates_per_round": 2},
    )


def _tiny_search(**kw):
    base = dict(
        budget_seconds=60.0,
        seed=1,
        builtins=["tic_tac_toe"],
        seed_full_top=1,
        max_candidates=1,
        promote_threshold=0.0,
        promote_batch=1,
        min_full_seconds=0.0,
        initial_full_estimate=0.2,
        proxy_config=_tiny("proxy"),
        full_config=_tiny("full"),
    )
    base.update(kw)
    return SearchConfig(**base)


def _tiny_verify_cfg():
    return EvalConfig(
        fidelity="verified",
        rounds=2,
        seeds=1,
        games_anchor=4,
        games_ladder=4,
        games_gap=4,
        games_strong=4,
        use_solver=False,
        playouts=4,
        train_overrides={
            "games_per_round": 16,
            "updates_per_round": 2,
            "channels": 48,
            "emb": 48,
            "hidden": 96,
            "qk_dim": 24,
        },
    )


def test_search_auto_verifies_special_finalist(tmp_path):
    run_dir = str(tmp_path / "run-auto-verify")
    cfg = SearchConfig(
        budget_seconds=120.0,
        seed=1,
        builtins=["simple_chess"],
        seed_full_top=1,
        max_candidates=0,
        promote_threshold=0.0,
        promote_batch=1,
        min_full_seconds=0.0,
        initial_full_estimate=0.2,
        proxy_config=_tiny("proxy"),
        full_config=_tiny("full"),
        piece_proxy_config=_tiny("proxy"),
        piece_full_config=_tiny("full"),
        verify_special_top=1,
        verify_special_threshold=0.0,
        verify_special_config=_tiny_verify_cfg(),
        workers=1,
    )
    res = run_search(run_dir, cfg)
    assert res["auto_verified"]
    item = res["auto_verified"][0]
    chess_hash = program_hash(BUILTINS["simple_chess"])
    assert item["hash"] == chess_hash
    assert item["verified_score"] is not None and item["full_score"] is not None
    store = RunStore(run_dir)
    rec = store.record_for(chess_hash, fidelity="verified")
    store.close()
    assert rec is not None and rec["fidelity"] == "verified"
    assert rec["verification"]["verified_score"] == item["verified_score"]


def test_in_loop_confirmation_uses_verified_score(tmp_path):
    run_dir = str(tmp_path / "run-inloop")
    cfg = _tiny_search(
        max_candidates=1,
        confirm_in_loop=True,
        confirm_threshold=0.0,
        confirm_archive_top=1,
        confirm_config=_tiny_verify_cfg(),
        verify_top=0,
        verify_special_top=0,
    )
    res = run_search(run_dir, cfg)
    assert res["new_evaluations"]["confirm_queued"] >= 1
    assert res["new_evaluations"]["verified"] >= 1
    store = RunStore(run_dir)
    full = store.records(fidelity="full", valid_only=True)
    verified = store.records(fidelity="verified", valid_only=True)
    assert full and verified
    assert full[0]["confirmation"]["status"] == "confirmed"
    assert full[0]["confirmation"]["confirmed_score"] == verified[0]["score"]
    v = verified[0]
    assert v["confirmation"]["in_loop"] is True
    assert v["verification"]["in_loop"] is True
    assert v["verification"]["full_score"] == full[0]["score"]
    store.close()
    # final best uses the confirmed score, not the lucky raw full score
    assert res["best"] is not None
    assert res["best"]["score"] == verified[0]["score"]

    from autogamer.audit import audit_run, format_audit

    report = audit_run(run_dir)
    assert report["confirmation"]["status_counts"].get("confirmed", 0) >= 1
    assert report["confirmation"]["verified_pairs"] >= 1
    assert report["quality"]["confirmed_scores"]["count"] >= 1
    assert report["quality"]["top"][0]["score"] == round(verified[0]["score"], 4)
    text = format_audit(report)
    assert "Confirmed quality:" in text and "Confirmation:" in text


def test_in_loop_confirmation_failure_evicts_and_blocks_parent(
    tmp_path, monkeypatch
):
    import autogamer.search.loop as loop_mod
    from autogamer.rules.program import canonical_program, program_hash

    orig = loop_mod.evaluate_worker

    def fake_worker(payload):
        if payload["config"].get("fidelity") == "verified":
            prog = canonical_program(payload["program"])
            return {
                "program_hash": program_hash(prog),
                "valid": False,
                "errors": ["forced confirmation failure"],
                "fidelity": "verified",
                "score": 0.0,
                "interesting": False,
                "criteria": {},
                "descriptors": {},
                "training": {},
                "sample_games": [],
                "config": payload["config"],
                "program": prog,
                "summary": "forced failure",
                "duration_s": 0.0,
            }
        return orig(payload)

    monkeypatch.setattr(loop_mod, "evaluate_worker", fake_worker)
    run_dir = str(tmp_path / "run-inloop-fail")
    cfg = _tiny_search(
        max_candidates=0,
        confirm_in_loop=True,
        confirm_threshold=0.0,
        confirm_archive_top=1,
        confirm_config=_tiny_verify_cfg(),
        verify_top=0,
        verify_special_top=0,
    )
    res = run_search(run_dir, cfg)
    store = RunStore(run_dir)
    full = store.records(fidelity="full", valid_only=True)
    verified = store.records(fidelity="verified")
    assert full and full[0]["confirmation"]["status"] == "failed"
    assert verified and not verified[0]["valid"]
    store.close()
    # the failed high-scoring full never becomes an archive parent or final best
    assert res["archive_bins"] == 0
    assert res["best"] is None


def test_in_loop_confirmation_budget_guard_skips_expensive_special(tmp_path):
    run_dir = str(tmp_path / "run-inloop-budget")
    cfg = _tiny_search(
        builtins=["mini_go_7x7"],
        max_candidates=0,
        confirm_in_loop=True,
        confirm_threshold=0.0,
        confirm_archive_top=1,
        confirm_config=_tiny_verify_cfg(),
        verify_top=0,
        verify_special_top=0,
    )
    res = run_search(run_dir, cfg)
    # a reduced-profile Go confirmation is estimated as very expensive relative
    # to the remaining budget, so it must be deferred rather than run past budget
    assert res["new_evaluations"]["confirm_queued"] == 0
    assert res["new_evaluations"]["verified"] == 0
    assert res["archive_bins"] == 0
    assert res["best"] is None
    store = RunStore(run_dir)
    full = store.records(fidelity="full", valid_only=True)
    assert full and full[0]["confirmation"]["status"] == "unconfirmed"
    store.close()


def test_shared_cache_and_parallel_workers(tmp_path):
    cache_path = str(tmp_path / "cache" / "evals.sqlite")
    d1 = str(tmp_path / "run1")
    d2 = str(tmp_path / "run2")
    cfg = _tiny_search(cache_path=cache_path, max_candidates=2)
    r1 = run_search(d1, cfg)
    assert r1["new_evaluations"]["cache_hits"] == 0
    assert r1["total_full"] >= 1

    r2 = run_search(d2, cfg)
    assert r2["new_evaluations"]["cache_hits"] >= 2
    assert r2["total_full"] == r1["total_full"]
    assert r2["new_evaluations"]["proxy"] == r1["new_evaluations"]["proxy"]
    # full models were restored from the shared cache into the new run
    d2_models = os.path.join(d2, "models")
    assert os.path.isdir(d2_models)
    assert any(name.endswith(".pt") for name in os.listdir(d2_models))

    # one run with a real process pool exercises the parallel path
    d3 = str(tmp_path / "run-par")
    cfg_par = _tiny_search(
        seed=2,
        max_candidates=2,
        seed_full_top=1,
        workers=2,
    )
    res = run_search(d3, cfg_par)
    assert res["total_proxy"] >= 3
    assert res["total_full"] >= 1
    store = RunStore(d3)
    assert store.count("full") >= 1
    assert all(r["valid"] for r in store.records(fidelity="proxy", valid_only=True))
    store.close()


def test_verify_run_updates_show_and_report(tmp_path, capsys):
    run_dir = str(tmp_path / "run")
    run_search(run_dir, _tiny_search(max_candidates=1))
    store = RunStore(run_dir)
    full = store.records(fidelity="full", valid_only=True)
    assert len(full) >= 1
    n_top = min(2, len(full))
    store.close()

    result = verify_run(
        run_dir,
        top=n_top,
        cfg=_tiny_verify_cfg(),
        workers=1,
        cache_path=str(tmp_path / "cache.sqlite"),
    )
    assert len(result["records"]) == n_top
    meta = result["meta"]
    assert meta["ranking_holds"] in (True, False)
    assert meta["top_holds"] in (True, False)
    assert sorted(meta["full_order"]) == sorted(meta["verified_order"])
    for rec in result["records"]:
        assert rec["fidelity"] == "verified"
        v = rec["verification"]
        assert v["full_score"] == 0.0 or v["full_score"] > 0
        assert v["verified_rank"] is not None
        assert isinstance(v["delta"], float)

    store = RunStore(run_dir)
    assert store.count("verified") == n_top
    assert store.get_meta("verification")["ranking_holds"] == meta["ranking_holds"]
    store.close()

    rc = main(["show", run_dir])
    out = capsys.readouterr().out
    assert rc == 0
    assert "Verified finalists" in out
    assert "✓" in out
    assert "verification ranking holds:" in out

    rc = main(["show", run_dir, "--fidelity", "verified"])
    out_v = capsys.readouterr().out
    assert rc == 0
    assert "verified" in out_v

    report_path = generate_report(run_dir)
    text = open(report_path, encoding="utf-8").read()
    assert "Finalist verification" in text
    assert "Ranking holds:" in text
    assert "✓ Verified" in text
    assert "Deeper check" in text


def test_verify_cli_small_and_missing_run(tmp_path, capsys):
    run_dir = str(tmp_path / "run")
    run_search(run_dir, _tiny_search(max_candidates=0, seed_full_top=1))
    rc = main(
        [
            "verify",
            run_dir,
            "--top",
            "1",
            "--rounds",
            "2",
            "--seeds",
            "1",
            "--games",
            "4",
            "--workers",
            "1",
            "--no-cache",
        ]
    )
    out = capsys.readouterr()
    assert rc == 0
    assert "verified" in out.out.lower() or "ranking holds" in out.out.lower()
    store = RunStore(run_dir)
    assert store.count("verified") >= 1
    store.close()

    rc = main(["verify", str(tmp_path / "missing")])
    assert rc == 1
    assert "not found" in capsys.readouterr().err

    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    rc = main(["verify", str(empty_dir), "--no-cache"])
    assert rc == 1
    assert "no full evaluations" in capsys.readouterr().err
