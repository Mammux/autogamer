import ast
import json
import os
import sqlite3
from pathlib import Path

import numpy as np
import pytest

from autogamer.engine import compile_rules, initial_state
from autogamer.legacy.importer import program_from_ruleset
from autogamer.legacy.migrate import import_ruleset_program, migrate_run
from autogamer.legacy.schema import Ruleset as LegacyRuleset, normalize as legacy_normalize
from autogamer.rules import BUILTINS, build_program, player_spec, with_player_specs
from autogamer.rules.builders import move_pattern, piece_def
from autogamer.rules.program import canonical_program, program_hash, program_json
from autogamer.rules.program_canonical import canonicalize_program
from autogamer.rules.program_modules import program_summary
from autogamer.rules.program_ops import random_program
from autogamer.rules.program_validate import (
    structural_program_errors,
    validate_program_playable,
)
from autogamer.search import RunStore


def test_program_symmetry_canonicalization():
    p1 = build_program(width=4, height=5, blocked=(0,), k=3, max_turns=40)
    p2 = build_program(width=4, height=5, blocked=(3,), k=3, max_turns=40)
    c1 = canonicalize_program(p1)
    c2 = canonicalize_program(p2)
    assert program_hash(c1) == program_hash(c2)
    assert program_json(c1) == program_json(c2)

    # Go and piece layouts preserve authored orientation
    go1 = BUILTINS["mini_go_7x7"]
    assert canonicalize_program(go1) == canonical_program(go1)
    chess = BUILTINS["simple_chess"]
    assert canonicalize_program(chess) == canonical_program(chess)


def test_program_builders_normalize_objective_fields():
    p_connect = build_program(
        width=5,
        height=5,
        win_type="connect",
        k=4,
        directions=("h",),
        group_diagonal=True,
        misere=True,
        max_turns=50,
    )
    spec = p_connect["players"][0]
    assert spec["k"] == 0 and spec["directions"] == [] and not spec["group_diagonal"] and not spec["misere"]

    p_expr = build_program(width=3, height=3, win_type="expr", k=5, expr={"op": "const", "value": False})
    spec = p_expr["players"][0]
    assert spec["k"] == 0 and spec["directions"] == [] and spec["expr"] == {"op": "const", "value": False}
    assert structural_program_errors(p_expr) == []

    base = build_program(width=5, height=5, mode="place", max_turns=50)
    asym = with_player_specs(
        base,
        player_spec(k=4, directions=("h",), placement="any"),
        player_spec(k=4, directions=("v",), placement="any"),
    )
    assert asym["players"][0]["directions"] == ["h"]
    assert asym["players"][1]["directions"] == ["v"]
    assert structural_program_errors(asym) == []


def test_program_structural_validation_errors():
    def go(**kw):
        defaults = dict(
            width=5,
            height=5,
            mode="go",
            placement=None,
            movement=None,
            capture=None,
            max_turns=50,
            repetition_limit=None,
        )
        defaults.update(kw)
        return build_program(**defaults)

    assert any("ko_rule" in e for e in structural_program_errors(go(ko_rule="bogus")))
    assert any("passes_to_end" in e for e in structural_program_errors(go(passes_to_end=0)))
    # max_turns too large for go (5x5*8=200)
    assert any("max_turns" in e for e in structural_program_errors(go(max_turns=3000)))
    assert any("komi" in e for e in structural_program_errors(go(komi=float("nan"))))

    # invalid asymmetric placement
    base = build_program(width=4, height=4, mode="place", max_turns=32)
    bad_place = with_player_specs(
        base,
        player_spec(k=3, directions=("h",), placement="any"),
        player_spec(k=3, directions=("h",), placement=None),
    )
    assert any("placement" in e for e in structural_program_errors(bad_place))
    bad_major = with_player_specs(
        build_program(width=3, height=3, win_type="majority", mode="place", max_turns=18),
        player_spec(win_type="majority", placement="any", misere=True),
        player_spec(win_type="majority", placement="any", misere=False),
    )
    assert any("misere" in e for e in structural_program_errors(bad_major))
    mixed = with_player_specs(
        base,
        player_spec(win_type="line", k=3, directions=("h",), placement="any"),
        player_spec(win_type="group", k=3, directions=(), placement="any"),
    )
    assert any("win_type" in e for e in structural_program_errors(mixed))

    # bad trigger effect/condition and bad action kind
    flip = canonical_program(BUILTINS["flip_4x4"])
    bad_trigger = json.loads(json.dumps(flip))
    bad_trigger["triggers"][0]["effects"][0]["effect"] = "not_a_real_effect"
    assert any("unsupported effect" in e for e in structural_program_errors(bad_trigger))
    bad_action = json.loads(json.dumps(flip))
    bad_action["actions"].append({"kind": "teleport"})
    assert any("action kind" in e for e in structural_program_errors(bad_action))

    # all builtins are structurally valid and playable
    for name, prog in BUILTINS.items():
        assert structural_program_errors(prog) == [], name
        ok, errs, _ = validate_program_playable(prog, playouts=6, seed=2)
        assert ok, (name, errs)


def test_random_programs_validate_and_compile():
    rng = np.random.default_rng(7)
    for _ in range(30):
        prog = random_program(rng)
        assert not structural_program_errors(prog)
        c = compile_rules(prog)
        assert initial_state(c) is not None


def test_legacy_importer_and_cli(tmp_path, capsys):
    from autogamer.cli import main

    legacy = legacy_normalize(
        LegacyRuleset(width=3, height=3, win_type="line", k=3, mode="place", max_turns=18)
    )
    # build a legacy dict by using old schema helpers
    from autogamer.legacy.schema import ruleset_to_dict

    legacy_dict = ruleset_to_dict(legacy)
    source = tmp_path / "old.json"
    source.write_text(json.dumps(legacy_dict))
    out = tmp_path / "new.json"
    rc = main(["import-ruleset", str(source), "--out", str(out)])
    assert rc == 0
    prog = json.loads(out.read_text())
    assert prog["schema"] == "autogamer.rule-ir"
    assert structural_program_errors(prog) == []
    assert program_hash(prog) == program_hash(canonicalize_program(program_from_ruleset(legacy)))
    capsys.readouterr()


def test_legacy_importer_handles_go_pieces_and_expr_programs():
    from autogamer.legacy.schema import (
        MovePattern,
        PieceDef,
        Ruleset as LegacyRuleset,
        normalize as legacy_normalize,
        ruleset_to_dict,
    )
    from autogamer.legacy.validate import validate_ruleset as legacy_validate
    from autogamer.rules.expr import call, canonical_expr, var

    expr = call("line", var("player"), 3, ["h", "v"])
    rs_expr = legacy_normalize(
        LegacyRuleset(
            width=3, height=3, win_type="expr", expr=expr, mode="place", max_turns=18
        )
    )
    prog_expr = import_ruleset_program(ruleset_to_dict(rs_expr))
    assert prog_expr["schema"] == "autogamer.rule-ir"
    assert prog_expr["players"][0]["win_type"] == "expr"
    assert prog_expr["players"][0]["expr"] == canonical_expr(expr)
    assert structural_program_errors(prog_expr) == []
    assert compile_rules(prog_expr).w == 3

    rs_go = legacy_normalize(
        LegacyRuleset(
            width=5,
            height=5,
            mode="go",
            komi=0.5,
            ko_rule="simple",
            allow_suicide=False,
            passes_to_end=2,
            max_turns=100,
            repetition_limit=None,
        )
    )
    prog_go = program_from_ruleset(rs_go)
    assert structural_program_errors(prog_go) == []
    assert prog_go["setup"]["mode"] == "go" and prog_go["setup"]["komi"] == 0.5
    assert compile_rules(prog_go).go_mode

    king = MovePattern(steps=((1, 0), (-1, 0), (0, 1), (0, -1)))
    rs_pieces = legacy_normalize(
        LegacyRuleset(
            width=4,
            height=4,
            mode="pieces",
            win_type="royal",
            placement=None,
            movement=None,
            capture=None,
            pieces=(PieceDef("K", (king,), royal=True),),
            initial_pieces=((0, 0, "K"), (1, 15, "K")),
            max_turns=40,
            repetition_limit=None,
        )
    )
    prog_pieces = program_from_ruleset(rs_pieces)
    assert structural_program_errors(prog_pieces) == []
    assert [p["id"] for p in prog_pieces["setup"]["pieces"]] == ["K"]
    assert compile_rules(prog_pieces).piece_mode

    rs_line = legacy_normalize(
        LegacyRuleset(width=3, height=3, win_type="line", k=3, mode="place", max_turns=18)
    )
    ok, errs, _ = legacy_validate(rs_line, playouts=4, seed=0)
    assert ok, errs


def test_migrate_legacy_run_database(tmp_path, capsys):
    old_dir = tmp_path / "old"
    old_dir.mkdir()
    db = old_dir / "state.sqlite"
    conn = sqlite3.connect(db)
    conn.executescript(
        """
        CREATE TABLE rulesets (hash TEXT PRIMARY KEY, json TEXT, summary TEXT, created_at REAL);
        CREATE TABLE evaluations (
            id INTEGER PRIMARY KEY AUTOINCREMENT, ruleset_hash TEXT, fidelity TEXT,
            score REAL, valid INTEGER, record_json TEXT, created_at REAL
        );
        CREATE TABLE lineage (child_hash TEXT PRIMARY KEY, parent_hash TEXT, mutation TEXT);
        CREATE TABLE ratings (id INTEGER PRIMARY KEY AUTOINCREMENT, ruleset_hash TEXT, json TEXT, created_at REAL);
        CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT);
        """
    )
    from autogamer.legacy.canonical import ruleset_hash
    from autogamer.legacy.schema import ruleset_to_dict

    legacy_ttt = legacy_normalize(
        LegacyRuleset(width=3, height=3, win_type="line", k=3, mode="place", max_turns=18)
    )
    old_hash = ruleset_hash(legacy_ttt)
    prog = program_from_ruleset(legacy_ttt)
    rec = {
        "ruleset_hash": old_hash,
        "ruleset": ruleset_to_dict(legacy_ttt),
        "summary": "legacy ttt",
        "valid": True,
        "fidelity": "full",
        "score": 0.4,
        "interesting": False,
        "criteria": {},
        "descriptors": {},
        "training": {},
        "sample_games": [],
        "config": {},
    }
    conn.execute(
        "INSERT INTO evaluations(ruleset_hash, fidelity, score, valid, record_json, created_at) VALUES (?,?,?,?,?,?)",
        (old_hash, "full", 0.4, 1, json.dumps(rec), 1.0),
    )
    conn.execute(
        "INSERT INTO ratings(ruleset_hash, json, created_at) VALUES (?,?,?)",
        (old_hash, json.dumps({"ruleset_hash": old_hash, "enjoyment": 4}), 1.0),
    )
    conn.execute(
        "INSERT INTO lineage(child_hash, parent_hash, mutation) VALUES (?,?,?)",
        (old_hash, "old-parent-hash", json.dumps({"type": "random"})),
    )
    conn.execute(
        "INSERT INTO meta(key, value) VALUES (?, ?)", ("search_config", json.dumps({"seed": 0}))
    )
    conn.commit()
    conn.close()

    new_dir = tmp_path / "new"
    result = migrate_run(str(old_dir), str(new_dir))
    assert result["records"] == 1 and result["ratings"] == 1 and result["lineage"] == 1
    assert result["aliases"] >= 1
    store = RunStore(str(new_dir))
    recs = store.records(fidelity="full")
    assert len(recs) == 1
    new_rec = recs[0]
    assert new_rec["program_hash"] == program_hash(prog)
    assert "ruleset" not in new_rec and "ruleset_hash" not in new_rec
    assert new_rec["program"]["schema"] == "autogamer.rule-ir"
    ratings = store.ratings(program_hash(prog))
    assert len(ratings) == 1 and ratings[0]["program_hash"] == program_hash(prog)
    lineage = store.lineage(program_hash(prog))
    assert lineage is not None
    assert lineage["child_hash"] == program_hash(prog)
    assert lineage["parent_hash"] == "old-parent-hash"
    assert store.get_meta("search_config") == {"seed": 0}
    store.close()

    # the same migration is available through the CLI
    cli_dir = tmp_path / "new-cli"
    from autogamer.cli import main

    assert main(["migrate-run", str(old_dir), "--out", str(cli_dir), "--quiet"]) == 0
    capsys.readouterr()
    cli_store = RunStore(str(cli_dir))
    assert cli_store.count("full") == 1
    assert cli_store.ratings(program_hash(prog))[0]["program_hash"] == program_hash(prog)
    cli_store.close()

    # opening a legacy DB directly is rejected with a migration hint
    with pytest.raises(RuntimeError, match="migrate-run"):
        RunStore(str(old_dir))


def test_runtime_has_no_legacy_imports():
    root = Path(__file__).resolve().parents[1] / "autogamer"
    forbidden_modules = (
        "autogamer.legacy",
        "autogamer.rules.schema",
        "autogamer.rules.canonical",
        "autogamer.rules.validate",
        "autogamer.rules.mutate",
    )
    forbidden_names = {"program_from_ruleset", "ruleset_from_program", "evaluate_ruleset"}

    def _is_forbidden(module: str) -> bool:
        return any(
            module == prefix or module.startswith(prefix + ".")
            for prefix in forbidden_modules
        )

    for path in root.rglob("*.py"):
        if "legacy" in path.parts:
            continue
        rel = path.relative_to(root)
        tree = ast.parse(path.read_text())
        # The CLI may lazily import the legacy one-way import/migration tools
        # inside command handlers, but never at module import time.
        nodes = (
            [n for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom))]
            if str(rel) == "cli.py"
            else list(ast.walk(tree))
        )
        bad: list[str] = []
        for node in nodes:
            if isinstance(node, ast.Import):
                bad.extend(
                    alias.name for alias in node.names if _is_forbidden(alias.name)
                )
            elif isinstance(node, ast.ImportFrom):
                if node.level == 0 and node.module and _is_forbidden(node.module):
                    bad.append(node.module)
                for alias in node.names:
                    if alias.name in forbidden_names:
                        bad.append(alias.name)
        assert not bad, (str(rel), bad)
