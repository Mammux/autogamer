import copy

import numpy as np

from autogamer.rules import BUILTINS, build_program
from autogamer.rules.program import program_hash
from autogamer.rules.program_ops import (
    _op_goal,
    _op_macro_classic,
    _op_macro_pieces,
    _op_phases,
    propose_program_module_crossover,
)
from autogamer.rules.program_validate import structural_program_errors
from autogamer.rules.search_mutate import (
    propose_program_module_recombination,
    propose_program_mutation,
)
from autogamer.search.archive import descriptor
from autogamer.search.coverage import (
    EXPECTED_FEATURES,
    coverage_summary,
    feature_counts,
    record_features,
)
from autogamer.search import run_search
from tests.test_search import _tiny_search


def test_goal_and_phase_operators_cover_fine_grained_changes():
    rng = np.random.default_rng(11)
    goal = build_program(
        width=3, height=3, win_type="goal", goal_cells=[0], goal_mode="all",
        mode="place", max_turns=18,
    )
    variants = set()
    for _ in range(25):
        cand = _op_goal(copy.deepcopy(goal), rng)
        if cand is None:
            continue
        assert structural_program_errors(cand) == []
        spec = cand["players"][0]
        variants.add((tuple(spec["goal_cells"]), spec["goal_mode"], spec["k"]))
    assert len(variants) >= 3
    assert any(mode in ("any", "at_least") for _cells, mode, _k in variants)

    base = {
        "schema": "autogamer.rule-ir",
        "version": 2,
        "board": copy.deepcopy(BUILTINS["tic_tac_toe"]["board"]),
        "setup": copy.deepcopy(BUILTINS["tic_tac_toe"]["setup"]),
        "players": copy.deepcopy(BUILTINS["tic_tac_toe"]["players"]),
    }
    phase_counts = set()
    trigger_kinds = set()
    phase_objs = set()
    cur = copy.deepcopy(base)
    for _ in range(80):
        cand = _op_phases(copy.deepcopy(cur), rng)
        if cand is None:
            continue
        assert structural_program_errors(cand) == []
        phases = cand["setup"].get("phases") or []
        phase_counts.add(len(phases))
        if phases:
            adv = phases[0].get("advance") or {}
            trigger_kinds.update(adv.keys())
            phase_objs.add(
                tuple(
                    (cand["players"][0]["phase_objectives"][i].get("win_type"))
                    for i in range(len(phases))
                )
            )
            cur = {
                "schema": "autogamer.rule-ir",
                "version": 2,
                "board": copy.deepcopy(cand["board"]),
                "setup": copy.deepcopy(cand["setup"]),
                "players": copy.deepcopy(cand["players"]),
            }
    assert 3 in phase_counts or 4 in phase_counts
    assert "after_plies" in trigger_kinds or "on_capture" in trigger_kinds or "when" in trigger_kinds
    assert len(phase_objs) >= 2


def test_macro_operators_and_module_mutations():
    rng = np.random.default_rng(5)
    classic = {
        "schema": "autogamer.rule-ir",
        "version": 2,
        "board": copy.deepcopy(BUILTINS["tic_tac_toe"]["board"]),
        "setup": copy.deepcopy(BUILTINS["tic_tac_toe"]["setup"]),
        "players": copy.deepcopy(BUILTINS["tic_tac_toe"]["players"]),
    }
    pieces = copy.deepcopy(BUILTINS["simple_chess"])
    changed_classic = 0
    changed_pieces = 0
    for _ in range(20):
        c = _op_macro_classic(copy.deepcopy(classic), rng)
        if c is not None:
            assert structural_program_errors(c) == []
            assert program_hash(c) != program_hash(classic)
            changed_classic += 1
        p = _op_macro_pieces(copy.deepcopy(pieces), rng)
        if p is not None:
            assert structural_program_errors(p) == []
            assert program_hash(p) != program_hash(pieces)
            changed_pieces += 1
    assert changed_classic > 0 and changed_pieces > 0

    # Module-level mutation is wired through the public mutation API.
    out = propose_program_mutation(BUILTINS["tic_tac_toe"], rng, module_mutation_prob=1.0)
    assert out is not None
    cand, ops = out
    assert ops == ["module"]
    assert program_hash(cand) != program_hash(BUILTINS["tic_tac_toe"])
    assert structural_program_errors(cand) == []

    # Module crossover exchanges derived modules between programs.
    other = BUILTINS["flip_4x4"]
    crossed = propose_program_module_crossover(BUILTINS["tic_tac_toe"], other, rng)
    assert crossed is not None and structural_program_errors(crossed) == []
    assert program_hash(crossed) not in {
        program_hash(BUILTINS["tic_tac_toe"]),
        program_hash(other),
    }
    wrapped = propose_program_module_recombination(BUILTINS["tic_tac_toe"], other, rng)
    assert wrapped is not None and structural_program_errors(wrapped) == []


def test_coverage_extraction_report_and_search_coverage_selection(tmp_path):
    records = [
        {"program": p, "program_hash": n, "valid": True} for n, p in BUILTINS.items()
    ]
    summary = coverage_summary(records)
    assert summary["programs"] == len(BUILTINS)
    assert summary["distinct_features"] >= 15
    assert "family:classic" in summary["features"]
    assert "family:pieces" in summary["features"]
    assert "family:go" in summary["features"]
    assert "win:line" in summary["features"]
    assert "win:royal" in summary["features"]
    assert set(summary["features"]) <= set(summary["features"]) | EXPECTED_FEATURES
    counts, n = feature_counts(records)
    assert n == len(BUILTINS)
    assert counts["family:classic"] > 0

    goal_prog = build_program(
        width=3, height=3, win_type="goal", goal_cells=[0], goal_mode="any",
        mode="place", max_turns=18,
    )
    feats = record_features({"program": goal_prog, "program_hash": "x", "valid": True})
    assert {"win:goal", "goal_mode:any", "family:classic", "mode:place"} <= feats

    run_dir = str(tmp_path / "coverage-run")
    res = run_search(
        run_dir,
        _tiny_search(
            max_candidates=4,
            coverage_prob=1.0,
            module_mutation_prob=0.5,
            crossover_prob=1.0,
            module_crossover_prob=1.0,
        ),
    )
    assert res["coverage"]["programs"] >= 1
    assert res["coverage"]["features"]
    assert res["coverage_parents"] >= 1
    assert res["crossovers"] >= 1
