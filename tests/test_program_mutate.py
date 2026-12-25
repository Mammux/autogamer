import numpy as np

from autogamer.engine import compile_rules, initial_state
from autogamer.eval.diagnostics import analyze_utilization
from autogamer.rules import BUILTINS, build_program, move_pattern, piece_def
from autogamer.rules.builders import KING, ORTHO
from autogamer.rules.complexity import rule_complexity
from autogamer.rules.expr import count_nodes, validate_expr
from autogamer.rules.program import (
    compile_program,
    canonical_program,
    program_hash,
    validate_program,
)
from autogamer.rules.program_mutate import (
    MAX_EXPR_NODES,
    mutate_objective_expr,
    mutate_program,
    random_objective_expr,
)
from autogamer.rules.program_ops import (
    _base_of,
    _board_ctx,
    _op_objective_expr,
    _op_piece_expr,
)
from autogamer.rules.program_validate import structural_program_errors
from autogamer.rules.search_mutate import propose_program_mutation


def test_random_and_mutated_objective_expressions_are_bounded_and_playable():
    rng = np.random.default_rng(3)
    ctx = _board_ctx(BUILTINS["three_in_row_4x4"])
    for _ in range(20):
        expr = random_objective_expr(ctx, rng)
        assert validate_expr(expr) == []
        assert count_nodes(expr) <= MAX_EXPR_NODES
        for _ in range(10):
            new = mutate_objective_expr(expr, ctx, rng)
            assert validate_expr(new) == []
            assert count_nodes(new) <= MAX_EXPR_NODES
            assert new != expr
            expr = new


def test_program_module_mutation_changes_hash_and_compiles():
    rng = np.random.default_rng(0)
    for name in ("tic_tac_toe", "flip_4x4", "connect_5x5", "simple_chess", "mini_go_7x7"):
        prog = canonical_program(BUILTINS[name])
        h0 = program_hash(prog)
        for _ in range(5):
            mut = mutate_program(prog, rng)
            assert mut != prog
            assert validate_program(mut) == []
            assert program_hash(mut) != h0
            compile_program(mut)
            prog = mut


def test_program_mutations_generate_objective_expressions():
    rng = np.random.default_rng(5)
    ttt = canonical_program(BUILTINS["tic_tac_toe"])
    for _ in range(15):
        cand = _op_objective_expr(_base_of(ttt), rng)
        assert cand is not None
        assert cand["players"][0]["win_type"] == "expr"
        expr = cand["players"][0].get("expr")
        assert expr is not None and validate_expr(expr) == []
        assert structural_program_errors(cand) == []
        assert count_nodes(expr) <= MAX_EXPR_NODES
        compiled = compile_rules(cand)
        assert initial_state(compiled).result == -1
        cand2 = _op_objective_expr(_base_of(cand), rng)
        assert cand2 is not None and cand2["players"][0]["win_type"] == "expr"
        assert structural_program_errors(cand2) == []

    chess = canonical_program(BUILTINS["simple_chess"])
    for _ in range(10):
        cand = _op_piece_expr(_base_of(chess), rng)
        assert cand is not None
        assert cand["setup"]["mode"] == "pieces"
        assert cand["players"][0]["win_type"] == "expr"
        assert structural_program_errors(cand) == []
        assert compile_rules(cand) is not None

    found = False
    for _ in range(200):
        out = propose_program_mutation(ttt, rng)
        if out is not None and out[0]["players"][0]["win_type"] == "expr":
            found = True
            break
    assert found


def test_expr_program_validation_and_complexity():
    rng = np.random.default_rng(7)
    for _ in range(10):
        cand = _op_objective_expr(_base_of(BUILTINS["tic_tac_toe"]), rng)
        assert cand is not None
        cx = rule_complexity(cand)
        assert cx["score"] > rule_complexity(BUILTINS["tic_tac_toe"])["score"]
        assert any(f.startswith("objective_expr") for f in cx["features"])


def test_program_trigger_diagnostics_and_primitives():
    usage = analyze_utilization(
        compile_rules(BUILTINS["connect_5x5"]), random_playouts=8, seed=0
    )
    assert "connect" in usage["declared_primitives"]
    assert "triggers_declared" in usage and "triggers_fired" in usage

    flip_usage = analyze_utilization(
        compile_rules(BUILTINS["flip_4x4"]), random_playouts=8, seed=0
    )
    assert "capture_flip" in flip_usage["triggers_declared"]
    assert "capture_flip" in flip_usage["triggers_fired"]

    check_prog = build_program(
        width=4,
        height=4,
        mode="pieces",
        win_type="royal",
        placement=None,
        movement=None,
        capture=None,
        royal_check=True,
        pieces=(
            piece_def("K", (move_pattern(steps=KING),), royal=True),
            piece_def("R", (move_pattern(rays=ORTHO),)),
        ),
        initial_pieces=((0, 0, "K"), (0, 1, "R"), (1, 15, "K"), (1, 3, "R")),
        max_turns=60,
        repetition_limit=None,
    )
    check_usage = analyze_utilization(
        compile_rules(check_prog),
        action_sequences=[[16 + 0 * 16 + 5]],
        random_playouts=2,
        seed=0,
    )
    assert "royal_safety" in check_usage["triggers_declared"]
    assert "checkmate" in check_usage["triggers_declared"]
