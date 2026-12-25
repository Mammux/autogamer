"""Generic mutations over rule-expression ASTs and rule-program modules."""

from __future__ import annotations

from typing import Any

import numpy as np

from .expr import (
    call,
    canonical_expr,
    compile_expr,
    const,
    count_nodes,
    expr_path_replace,
    iter_expr_nodes,
    validate_expr,
    var,
)
from .constants import DIRECTIONS

MAX_EXPR_NODES = 20


def _pick(rng: np.random.Generator, choices):
    return choices[int(rng.integers(len(choices)))]


def _edge_connect_expr() -> dict[str, Any]:
    return {
        "op": "if",
        "args": [
            call("eq", var("player"), 0),
            call("connect", var("player"), "top", "bottom"),
            call("connect", var("player"), "left", "right"),
        ],
    }


def _random_line_expr(rs: Any, rng: np.random.Generator) -> dict[str, Any]:
    hi = max(3, max(rs.width, rs.height))
    k = int(rng.integers(3, hi + 1))
    dirs = [d for d in DIRECTIONS if rng.random() < 0.7] or [DIRECTIONS[int(rng.integers(4))]]
    return call("line", var("player"), k, sorted(set(dirs)))


def _random_group_expr(rs: Any, rng: np.random.Generator) -> dict[str, Any]:
    unblocked = max(1, rs.n_cells - len(rs.blocked))
    hi = max(3, min(6, unblocked))
    k = int(rng.integers(3, hi + 1)) if hi >= 3 else 3
    return call("group", var("player"), k, bool(rng.integers(2)))


def random_primitive_expr(rs: Any, rng: np.random.Generator) -> dict[str, Any]:
    """Sample one bounded objective predicate for ``rs``."""
    kinds = ["line", "group", "connect", "ring"]
    kind = _pick(rng, kinds)
    if kind == "line":
        return _random_line_expr(rs, rng)
    if kind == "group":
        return _random_group_expr(rs, rng)
    if kind == "connect":
        return _edge_connect_expr()
    return call("ring", var("player"))


def combine_exprs(
    a: dict[str, Any], b: dict[str, Any], rng: np.random.Generator, max_nodes: int = MAX_EXPR_NODES
) -> dict[str, Any]:
    op = "and" if rng.random() < 0.35 else "or"
    combined = canonical_expr({"op": op, "args": [a, b]})
    if count_nodes(combined) > max_nodes:
        return canonical_expr(a)
    return combined


def random_objective_expr(
    rs: Any, rng: np.random.Generator, max_nodes: int = MAX_EXPR_NODES
) -> dict[str, Any]:
    expr = random_primitive_expr(rs, rng)
    if rng.random() < 0.4:
        expr = combine_exprs(expr, random_primitive_expr(rs, rng), rng, max_nodes=max_nodes)
    return canonical_expr(expr)


def objective_expr_from_spec(
    spec: Any, rs: Any, rng: np.random.Generator
) -> dict[str, Any]:
    if spec.expr is not None:
        return canonical_expr(spec.expr)
    if spec.win_type == "line":
        return canonical_expr(call("line", var("player"), int(spec.k), list(spec.directions)))
    if spec.win_type == "group":
        return canonical_expr(call("group", var("player"), int(spec.k), bool(spec.group_diagonal)))
    if spec.win_type == "connect":
        return canonical_expr(_edge_connect_expr())
    if spec.win_type == "goal" and getattr(spec, "goal_cells", None):
        mode = str(getattr(spec, "goal_mode", "all") or "all")
        k = int(getattr(spec, "k", 0) or 0) if mode == "at_least" else 0
        return canonical_expr(
            call("goal_cells", var("player"), sorted(int(c) for c in spec.goal_cells), mode, k)
        )
    return random_objective_expr(rs, rng)


def _tweak_line_node(node: dict[str, Any], rs: Any, rng: np.random.Generator) -> dict[str, Any]:
    args = list(node["args"])
    if len(args) != 3:
        return random_primitive_expr(rs, rng)
    actions: list[tuple[str, Any]] = []
    if args[1].get("op") == "const":
        hi = max(3, max(rs.width, rs.height))
        k = int(args[1]["value"])
        actions.extend(("k", v) for v in range(3, hi + 1) if v != k)
    if args[2].get("op") == "const":
        dirs = set(args[2]["value"])
        for d in DIRECTIONS:
            nxt = set(dirs)
            if d in nxt:
                if len(nxt) > 1:
                    nxt.remove(d)
            else:
                nxt.add(d)
            if nxt != dirs:
                actions.append(("dirs", sorted(nxt)))
    if not actions:
        return random_primitive_expr(rs, rng)
    kind, val = actions[int(rng.integers(len(actions)))]
    if kind == "k":
        args[1] = const(int(val))
    else:
        args[2] = const(val)
    return {"op": "line", "args": args}


def _tweak_group_node(node: dict[str, Any], rs: Any, rng: np.random.Generator) -> dict[str, Any]:
    args = list(node["args"])
    if len(args) != 3:
        return random_primitive_expr(rs, rng)
    unblocked = max(1, rs.n_cells - len(rs.blocked))
    hi = max(3, min(6, unblocked))
    actions: list[tuple[str, Any]] = []
    if args[1].get("op") == "const":
        k = int(args[1]["value"])
        actions.extend(("k", v) for v in range(3, hi + 1) if v != k)
    if args[2].get("op") == "const":
        actions.append(("diag", not bool(args[2]["value"])))
    if not actions:
        return random_primitive_expr(rs, rng)
    kind, val = actions[int(rng.integers(len(actions)))]
    if kind == "k":
        args[1] = const(int(val))
    else:
        args[2] = const(bool(val))
    return {"op": "group", "args": args}


def _tweak_const(node: dict[str, Any], rng: np.random.Generator) -> dict[str, Any] | None:
    if node.get("op") != "const" or isinstance(node.get("value"), (bool, str)):
        return None
    val = node.get("value")
    if isinstance(val, float):
        return const(round(val + float(_pick(rng, (-0.5, 0.5))), 3))
    if isinstance(val, int):
        delta = int(_pick(rng, (-1, 1)))
        if val + delta < 0:
            return None
        return const(val + delta)
    return None


def mutate_objective_expr(
    expr: dict[str, Any],
    rs: Any,
    rng: np.random.Generator,
    max_nodes: int = MAX_EXPR_NODES,
) -> dict[str, Any]:
    """Mutate a bounded objective expression at a subtree or combinator."""
    canon = canonical_expr(expr)
    for _ in range(10):
        candidate = canon
        nodes = [
            (path, node)
            for path, node in iter_expr_nodes(candidate)
            if node.get("op") not in ("const", "var")
        ]
        if rng.random() < 0.25 or not nodes:
            extra = random_primitive_expr(rs, rng)
            combined = canonical_expr(
                {"op": "or" if rng.random() < 0.65 else "and", "args": [candidate, extra]}
            )
            if count_nodes(combined) <= max_nodes:
                candidate = combined
            else:
                candidate = random_primitive_expr(rs, rng)
        else:
            path, node = nodes[int(rng.integers(len(nodes)))]
            op = node.get("op")
            if op in ("line", "group", "connect", "ring"):
                roll = rng.random()
                if op == "line" and roll < 0.5:
                    replacement = _tweak_line_node(node, rs, rng)
                elif op == "group" and roll < 0.5:
                    replacement = _tweak_group_node(node, rs, rng)
                elif roll < 0.85:
                    replacement = random_primitive_expr(rs, rng)
                else:
                    replacement = combine_exprs(node, random_primitive_expr(rs, rng), rng, max_nodes)
                candidate = expr_path_replace(candidate, path, replacement)
            elif op in ("and", "or"):
                if len(node.get("args", [])) > 1 and rng.random() < 0.35:
                    args = list(node["args"])
                    args.pop(int(rng.integers(len(args))))
                    replacement = args[0] if len(args) == 1 else {"op": op, "args": args}
                elif rng.random() < 0.5:
                    replacement = {"op": "or" if op == "and" else "and", "args": list(node["args"])}
                else:
                    combined = canonical_expr(
                        {"op": op, "args": list(node["args"]) + [random_primitive_expr(rs, rng)]}
                    )
                    replacement = combined if count_nodes(combined) <= max_nodes else node
                candidate = expr_path_replace(candidate, path, replacement)
            elif op in ("eq", "ne", "lt", "le", "gt", "ge", "add", "sub", "mul"):
                args = list(node["args"])
                tweaked = False
                for idx in rng.permutation(len(args)):
                    maybe = _tweak_const(args[int(idx)], rng)
                    if maybe is not None:
                        args[int(idx)] = maybe
                        tweaked = True
                        break
                if tweaked:
                    candidate = expr_path_replace(candidate, path, {"op": op, "args": args})
                else:
                    candidate = random_primitive_expr(rs, rng)
            else:
                replacement = random_primitive_expr(rs, rng)
                candidate = expr_path_replace(candidate, path, replacement)
        candidate = canonical_expr(candidate)
        if not validate_expr(candidate) and count_nodes(candidate) <= max_nodes and candidate != canon:
            return candidate
    # Last resort: replace the root with a fresh primitive.
    fallback = canonical_expr(random_primitive_expr(rs, rng))
    return fallback if fallback != canon else canon


class _BoardCtx:
    def __init__(self, program: dict[str, Any]):
        board = program.get("board") or {}
        self.width = int(board.get("width", 3))
        self.height = int(board.get("height", 3))
        self.blocked = tuple(int(c) for c in board.get("blocked", []))

    @property
    def n_cells(self) -> int:
        return self.width * self.height


def mutate_program(
    program: dict[str, Any],
    rng: np.random.Generator,
    max_nodes: int = MAX_EXPR_NODES,
) -> dict[str, Any]:
    """Apply a generic module/expression mutation to a canonical rule program."""
    from .program import canonical_program, program_hash, validate_program

    p = canonical_program(program)
    rs = _BoardCtx(p)
    choices: list[str] = []
    if p.get("objectives"):
        choices.append("objective")
    if p.get("legality"):
        choices.append("legality")
    if p.get("scoring"):
        choices.append("scoring")
    if not choices:
        choices.append("trigger_params")
    for _ in range(8):
        cand = canonical_program(p)
        choice = _pick(rng, choices)
        if choice == "objective":
            idx = int(rng.integers(len(cand["objectives"])))
            entry = cand["objectives"][idx]
            new_expr = mutate_objective_expr(entry["when"], rs, rng, max_nodes)
            entry["when"] = new_expr
        elif choice == "legality":
            idx = int(rng.integers(len(cand["legality"])))
            entry = cand["legality"][idx]
            # legality conditions are boolean; mutate using the same AST operators
            new_expr = mutate_objective_expr(entry["when"], rs, rng, max_nodes)
            entry["when"] = new_expr
        elif choice == "scoring":
            idx = int(rng.integers(len(cand["scoring"])))
            entry = cand["scoring"][idx]
            entry["value"] = mutate_objective_expr(entry["value"], rs, rng, max_nodes)
        else:
            applied = False
            for trig in cand.get("triggers", []):
                for eff in trig.get("effects", []):
                    if eff.get("effect") == "increment_pass_counter":
                        old = int(eff.get("passes_to_end", 2))
                        choices_p = [v for v in (1, 2, 3, 4) if v != old]
                        eff["passes_to_end"] = int(_pick(rng, choices_p))
                        applied = True
                        break
                if applied:
                    break
            if not applied:
                # toggle a trigger condition between true and an expression
                if not cand.get("triggers"):
                    return p
                trig = cand["triggers"][int(rng.integers(len(cand["triggers"])))]
                if trig.get("when") == {"op": "const", "value": True}:
                    trig["when"] = call("not", call("eq", const(0), const(1)))
                else:
                    trig["when"] = const(True)
        cand = canonical_program(cand)
        if not validate_program(cand) and program_hash(cand) != program_hash(p):
            # compile as a validation smoke test
            for o in cand.get("objectives", []):
                compile_expr(o["when"])
            return cand
    return p


__all__ = [
    "MAX_EXPR_NODES",
    "combine_exprs",
    "mutate_objective_expr",
    "mutate_program",
    "objective_expr_from_spec",
    "random_objective_expr",
    "random_primitive_expr",
]
