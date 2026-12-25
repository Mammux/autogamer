"""Bounded rule-expression AST, canonicalization and bytecode VM.

Expressions are small JSON-serializable trees used for objectives, legality
conditions and other rule predicates.  The language is deliberately
non-Turing-complete: it has constants, variable lookups, pure boolean /
arithmetic combinators, bounded quantifiers over board cells and a fixed
library of board-game primitives.  Every primitive is total and loops are
bounded by the finite board, so evaluation always terminates.

The canonical AST is the semantic source of truth (and participates in rule
hashing).  ``compile_expr`` lowers it to a tiny stack bytecode that the Python
VM here and the JavaScript VM in the play page both execute; the bytecode is a
derived execution artifact, not the authoring format.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, Callable, Protocol

EXPR_SCHEMA_VERSION = 1

RUNTIME_VARS = ("mover", "player", "opponent", "turn", "ply")
DOMAINS = ("cells", "empty_cells", "own_cells", "opp_cells", "occupied_cells")
COMPARE_OPS = ("eq", "ne", "lt", "le", "gt", "ge")
ARITH_OPS = ("add", "sub", "mul")
CORE_OPS = ("and", "or", "not", *COMPARE_OPS, *ARITH_OPS, "if")
COMMUTATIVE_OPS = ("and", "or", "add", "eq", "ne")

# name: (min_args, max_args, return_type, description)
PRIMITIVES: dict[str, tuple[int, int, str, str]] = {
    "line": (3, 3, "bool", "player has k in a row in one of the given directions"),
    "group": (3, 3, "bool", "player has a connected group of size >= k"),
    "connect": (3, 3, "bool", "player connects the source edge to the target edge"),
    "goal_cells": (4, 4, "bool", "player controls all/any/k of the given goal cells"),
    "region_score": (1, 1, "number", "count of cells in regions controlled by player (strict majority)"),
    "ring": (1, 1, "bool", "player encloses at least one non-player point with a stone loop"),
    "stone_count": (1, 1, "number", "number of stones/pieces owned by player"),
    "piece_count": (2, 2, "number", "number of pieces of player of a given piece id"),
    "area_score": (1, 1, "number", "Go-style area score for player"),
    "royal_count": (1, 1, "number", "number of royal pieces owned by player"),
    "royal_attacked": (1, 1, "bool", "player's royal piece is attacked by the opponent"),
    "has_legal_move": (1, 1, "bool", "player has at least one legal move in a probe state"),
    "cell_owner": (1, 1, "number", "owner of a cell: 0, 1, or -1 if empty"),
    "cell_is_edge": (2, 2, "bool", "cell lies on the named board edge"),
    "opponent": (1, 1, "number", "the other player id (0 -> 1, 1 -> 0)"),
}


class ExprProvider(Protocol):
    """Runtime that supplies board primitives and quantifier domains."""

    def call(self, name: str, args: list[Any], env: dict[str, Any]) -> Any: ...

    def domain(self, name: str, env: dict[str, Any]) -> list[Any]: ...


def const(value: Any) -> dict[str, Any]:
    return {"op": "const", "value": value}


def var(name: str) -> dict[str, Any]:
    return {"op": "var", "name": name}


def call(name: str, *args: Any) -> dict[str, Any]:
    return {"op": name, "args": [a if isinstance(a, dict) and "op" in a else const(a) for a in args]}


def not_(arg: dict[str, Any]) -> dict[str, Any]:
    return {"op": "not", "arg": arg}


def any_(domain: str, var_name: str, body: dict[str, Any], where: dict[str, Any] | None = None) -> dict[str, Any]:
    node: dict[str, Any] = {"op": "any", "domain": domain, "var": var_name, "body": body}
    if where is not None:
        node["where"] = where
    return node


def all_(domain: str, var_name: str, body: dict[str, Any], where: dict[str, Any] | None = None) -> dict[str, Any]:
    node: dict[str, Any] = {"op": "all", "domain": domain, "var": var_name, "body": body}
    if where is not None:
        node["where"] = where
    return node


def _canonical_value(value: Any) -> Any:
    if isinstance(value, bool):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, (int, float, str)) or value is None:
        return value
    if isinstance(value, (list, tuple)):
        items = [_canonical_value(v) for v in value]
        if all(isinstance(v, (str, int, float, bool)) for v in items):
            return sorted(items, key=lambda v: (type(v).__name__, repr(v)))
        return items
    raise ValueError(f"unsupported const value {value!r}")


def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"))


def canonical_expr(expr: dict[str, Any]) -> dict[str, Any]:
    """Return the semantically canonical AST (sorted commutative args, etc.)."""
    if not isinstance(expr, dict) or "op" not in expr:
        raise ValueError(f"not an expression node: {expr!r}")
    op = expr["op"]
    if op == "const":
        return {"op": "const", "value": _canonical_value(expr.get("value"))}
    if op == "var":
        return {"op": "var", "name": str(expr.get("name", ""))}
    if op == "not":
        arg = canonical_expr(expr["arg"])
        if arg.get("op") == "not":
            return canonical_expr(arg["arg"])
        return {"op": "not", "arg": arg}
    if op in ("any", "all", "count"):
        node: dict[str, Any] = {
            "op": op,
            "domain": str(expr.get("domain", "")),
            "var": str(expr.get("var", "")),
            "body": canonical_expr(expr["body"]),
        }
        if expr.get("where") is not None:
            node["where"] = canonical_expr(expr["where"])
        return node
    args = [canonical_expr(a) for a in expr.get("args", [])]
    if op in ("and", "or"):
        flat: list[dict[str, Any]] = []
        for a in args:
            if a.get("op") == op:
                flat.extend(a.get("args", []))
            else:
                flat.append(a)
        unique: dict[str, dict[str, Any]] = {}
        for a in flat:
            unique[_canonical_json(a)] = a
        flat = [unique[k] for k in sorted(unique)]
        if len(flat) == 1:
            return flat[0]
        return {"op": op, "args": flat}
    if op in COMMUTATIVE_OPS and op not in ("and", "or"):
        args = [a for _, a in sorted(((_canonical_json(a), a) for a in args), key=lambda kv: kv[0])]
    return {"op": op, "args": args}


def expr_json(expr: dict[str, Any]) -> str:
    return _canonical_json(canonical_expr(expr))


def expr_hash(expr: dict[str, Any]) -> str:
    payload = {"schema": EXPR_SCHEMA_VERSION, "expr": canonical_expr(expr)}
    return hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()[:16]


def _is_scalar(value: Any) -> bool:
    return isinstance(value, (bool, int, float, str)) or value is None


def _validate(expr: Any, bound: set[str], errors: list[str], path: str) -> None:
    if not isinstance(expr, dict):
        errors.append(f"{path}: expression must be an object")
        return
    op = expr.get("op")
    if not isinstance(op, str):
        errors.append(f"{path}: missing op")
        return
    if op == "const":
        if set(expr) - {"op", "value"}:
            errors.append(f"{path}: const has unknown fields")
        val = expr.get("value")
        if _is_scalar(val):
            return
        if isinstance(val, (list, tuple)) and all(_is_scalar(v) for v in val):
            return
        errors.append(f"{path}: const value must be a scalar or list of scalars")
        return
    if op == "var":
        if set(expr) - {"op", "name"}:
            errors.append(f"{path}: var has unknown fields")
        name = expr.get("name")
        if not isinstance(name, str) or not name:
            errors.append(f"{path}: var name must be a non-empty string")
        elif name not in bound and name not in RUNTIME_VARS:
            errors.append(f"{path}: unbound variable {name!r}")
        return
    if op == "not":
        if set(expr) - {"op", "arg"} or "arg" not in expr:
            errors.append(f"{path}: not needs exactly one arg")
            return
        _validate(expr["arg"], bound, errors, path + ".arg")
        return
    if op in ("and", "or"):
        if set(expr) - {"op", "args"}:
            errors.append(f"{path}: {op} has unknown fields")
        args = expr.get("args")
        if not isinstance(args, list) or not args:
            errors.append(f"{path}: {op} needs a non-empty args list")
            return
        for i, a in enumerate(args):
            _validate(a, bound, errors, f"{path}.args[{i}]")
        return
    if op in COMPARE_OPS:
        args = expr.get("args")
        if set(expr) - {"op", "args"} or not isinstance(args, list) or len(args) != 2:
            errors.append(f"{path}: {op} needs exactly 2 args")
            return
        for i, a in enumerate(args):
            _validate(a, bound, errors, f"{path}.args[{i}]")
        return
    if op in ARITH_OPS:
        args = expr.get("args")
        if set(expr) - {"op", "args"} or not isinstance(args, list) or len(args) < (1 if op in ("add", "mul") else 2):
            errors.append(f"{path}: {op} needs at least 2 args")
            return
        for i, a in enumerate(args):
            _validate(a, bound, errors, f"{path}.args[{i}]")
        return
    if op == "if":
        args = expr.get("args")
        if set(expr) - {"op", "args"} or not isinstance(args, list) or len(args) != 3:
            errors.append(f"{path}: if needs [cond, then, else]")
            return
        for i, a in enumerate(args):
            _validate(a, bound, errors, f"{path}.args[{i}]")
        return
    if op in ("any", "all", "count"):
        allowed = {"op", "domain", "var", "body", "where"}
        if set(expr) - allowed:
            errors.append(f"{path}: {op} has unknown fields")
        if expr.get("domain") not in DOMAINS:
            errors.append(f"{path}: unknown domain {expr.get('domain')!r}")
        vname = expr.get("var")
        if not isinstance(vname, str) or not vname.isidentifier():
            errors.append(f"{path}: quantifier var must be an identifier")
            return
        if "body" not in expr:
            errors.append(f"{path}: {op} needs body")
            return
        child_bound = bound | {vname}
        if "where" in expr and expr["where"] is not None:
            _validate(expr["where"], child_bound, errors, path + ".where")
        _validate(expr["body"], child_bound, errors, path + ".body")
        return
    prim = PRIMITIVES.get(op)
    if prim is None:
        errors.append(f"{path}: unknown op {op!r}")
        return
    if set(expr) - {"op", "args"}:
        errors.append(f"{path}: {op} has unknown fields")
    args = expr.get("args")
    lo, hi, _rt, _doc = prim
    if not isinstance(args, list) or not (lo <= len(args) <= hi):
        errors.append(f"{path}: {op} expects {lo}..{hi} args")
        return
    for i, a in enumerate(args):
        _validate(a, bound, errors, f"{path}.args[{i}]")


def validate_expr(expr: Any) -> list[str]:
    errors: list[str] = []
    _validate(expr, set(), errors, "expr")
    return errors


def is_valid_expr(expr: Any) -> bool:
    return not validate_expr(expr)


# ---------------------------------------------------------------------------
# Bytecode compiler and stack VM
# ---------------------------------------------------------------------------

_CORE_ARITY: dict[str, tuple[int, int]] = {
    "and": (1, None),
    "or": (1, None),
    "not": (1, 1),
    "eq": (2, 2),
    "ne": (2, 2),
    "lt": (2, 2),
    "le": (2, 2),
    "gt": (2, 2),
    "ge": (2, 2),
    "add": (1, None),
    "sub": (2, None),
    "mul": (1, None),
    "if": (3, 3),
}


def _emit(expr: dict[str, Any], code: list[list[Any]]) -> None:
    op = expr["op"]
    if op == "const":
        code.append(["PUSH", expr.get("value")])
        return
    if op == "var":
        code.append(["LOAD", expr["name"]])
        return
    if op == "not":
        _emit(expr["arg"], code)
        code.append(["CALL", "not", 1])
        return
    if op in ("any", "all", "count"):
        where_code: list[list[Any]] | None = None
        if expr.get("where") is not None:
            where_code = []
            _emit(expr["where"], where_code)
        body_code: list[list[Any]] = []
        _emit(expr["body"], body_code)
        code.append(
            [
                "QUANT",
                op,
                expr["domain"],
                expr["var"],
                where_code,
                body_code,
            ]
        )
        return
    args = expr.get("args", [])
    for a in args:
        _emit(a, code)
    code.append(["CALL", op, len(args)])


def compile_expr(expr: dict[str, Any]) -> list[list[Any]]:
    errors = validate_expr(expr)
    if errors:
        raise ValueError("invalid expression: " + "; ".join(errors))
    code: list[list[Any]] = []
    _emit(canonical_expr(expr), code)
    return code


def validate_bytecode(code: Any) -> list[str]:
    errors: list[str] = []
    if not isinstance(code, list) or not code:
        return ["bytecode must be a non-empty instruction list"]
    depth = 0
    for i, ins in enumerate(code):
        if not isinstance(ins, list) or not ins:
            errors.append(f"instruction {i}: malformed")
            continue
        op = ins[0]
        if op == "PUSH":
            depth += 1
        elif op == "LOAD":
            depth += 1
        elif op == "CALL":
            if len(ins) != 3 or not isinstance(ins[2], int):
                errors.append(f"instruction {i}: CALL needs name and arity")
                continue
            name, nargs = ins[1], ins[2]
            arity = _CORE_ARITY.get(name)
            if arity is None:
                prim = PRIMITIVES.get(name)
                if prim is None:
                    errors.append(f"instruction {i}: unknown callable {name!r}")
                    continue
                lo, hi = prim[0], prim[1]
            else:
                lo, hi = arity
            if nargs < lo or (hi is not None and nargs > hi):
                errors.append(f"instruction {i}: bad arity {nargs} for {name}")
            if depth < nargs:
                errors.append(f"instruction {i}: stack underflow")
            depth = depth - nargs + 1
        elif op == "QUANT":
            if len(ins) != 6:
                errors.append(f"instruction {i}: QUANT needs 5 operands")
                continue
            kind, domain, vname, where_code, body_code = ins[1:]
            if kind not in ("any", "all", "count"):
                errors.append(f"instruction {i}: bad quantifier kind {kind!r}")
            if domain not in DOMAINS:
                errors.append(f"instruction {i}: bad domain {domain!r}")
            if where_code is not None:
                errors.extend(f"instruction {i}.where: {e}" for e in validate_bytecode(where_code))
            errors.extend(f"instruction {i}.body: {e}" for e in validate_bytecode(body_code))
            depth += 1
        else:
            errors.append(f"instruction {i}: unknown opcode {op!r}")
            continue
        if depth < 0:
            errors.append(f"instruction {i}: negative stack depth")
    if depth != 1:
        errors.append(f"bytecode ends with stack depth {depth}, expected 1")
    return errors


def run_bytecode(
    code: list[list[Any]], env: dict[str, Any], provider: ExprProvider
) -> Any:
    """Execute compiled expression bytecode against ``provider`` + ``env``."""

    def eval_code(sub: list[list[Any]], local_env: dict[str, Any]) -> Any:
        stack: list[Any] = []
        for ins in sub:
            op = ins[0]
            if op == "PUSH":
                stack.append(ins[1])
            elif op == "LOAD":
                name = ins[1]
                if name not in local_env:
                    raise KeyError(f"missing variable {name!r}")
                stack.append(local_env[name])
            elif op == "CALL":
                name, nargs = ins[1], int(ins[2])
                args = stack[-nargs:] if nargs else []
                if nargs:
                    del stack[-nargs:]
                stack.append(_apply_call(name, args, local_env, provider))
            elif op == "QUANT":
                _kind, domain_name, vname, where_code, body_code = ins[1:]
                items = provider.domain(domain_name, local_env)
                values: list[Any] = []
                for item in items:
                    child = dict(local_env)
                    child[vname] = item
                    if where_code is not None and not bool(eval_code(where_code, child)):
                        continue
                    values.append(eval_code(body_code, child))
                kind = ins[1]
                if kind == "any":
                    stack.append(any(bool(v) for v in values))
                elif kind == "all":
                    stack.append(all(bool(v) for v in values))
                else:
                    stack.append(len(values))
            else:  # pragma: no cover - guarded by validate_bytecode
                raise ValueError(f"unknown opcode {op!r}")
        if len(stack) != 1:
            raise ValueError(f"expression bytecode left stack depth {len(stack)}")
        return stack[-1]

    return eval_code(code, env)


def _apply_call(
    name: str, args: list[Any], env: dict[str, Any], provider: ExprProvider
) -> Any:
    if name == "not":
        return not bool(args[0])
    if name == "and":
        return all(bool(a) for a in args)
    if name == "or":
        return any(bool(a) for a in args)
    if name == "eq":
        return args[0] == args[1]
    if name == "ne":
        return args[0] != args[1]
    if name == "lt":
        return args[0] < args[1]
    if name == "le":
        return args[0] <= args[1]
    if name == "gt":
        return args[0] > args[1]
    if name == "ge":
        return args[0] >= args[1]
    if name == "add":
        return sum(args)
    if name == "sub":
        return args[0] - sum(args[1:])
    if name == "mul":
        out = 1
        for a in args:
            out *= a
        return out
    if name == "if":
        return args[1] if bool(args[0]) else args[2]
    return provider.call(name, args, env)


def count_nodes(expr: dict[str, Any]) -> int:
    if not isinstance(expr, dict):
        return 0
    op = expr.get("op")
    if op == "const":
        return 1
    if op == "var":
        return 1
    if op == "not":
        return 1 + count_nodes(expr["arg"])
    if op in ("any", "all", "count"):
        n = 1 + count_nodes(expr["body"])
        if expr.get("where") is not None:
            n += count_nodes(expr["where"])
        return n
    return 1 + sum(count_nodes(a) for a in expr.get("args", []))


def primitive_names(expr: dict[str, Any]) -> set[str]:
    names: set[str] = set()
    if not isinstance(expr, dict):
        return names
    op = expr.get("op")
    if op in PRIMITIVES:
        names.add(op)
    if op == "not":
        names |= primitive_names(expr["arg"])
    elif op in ("any", "all", "count"):
        names |= primitive_names(expr["body"])
        if expr.get("where") is not None:
            names |= primitive_names(expr["where"])
    elif isinstance(expr.get("args"), list):
        for a in expr["args"]:
            names |= primitive_names(a)
    return names


def describe_expr(expr: dict[str, Any]) -> str:
    """Short human-readable rendering of a rule expression."""
    if not isinstance(expr, dict):
        return str(expr)
    op = expr.get("op")
    if op == "const":
        val = expr.get("value")
        if isinstance(val, list):
            return "[" + ", ".join(str(v) for v in val) + "]"
        return str(val)
    if op == "var":
        return str(expr.get("name"))
    if op == "not":
        return f"not ({describe_expr(expr['arg'])})"
    if op in ("and", "or"):
        joiner = " and " if op == "and" else " or "
        return "(" + joiner.join(describe_expr(a) for a in expr["args"]) + ")"
    if op in COMPARE_OPS:
        sym = {"eq": "==", "ne": "!=", "lt": "<", "le": "<=", "gt": ">", "ge": ">="}[op]
        return f"({describe_expr(expr['args'][0])} {sym} {describe_expr(expr['args'][1])})"
    if op in ARITH_OPS:
        sym = {"add": "+", "sub": "-", "mul": "*"}[op]
        return "(" + f" {sym} ".join(describe_expr(a) for a in expr["args"]) + ")"
    if op == "if":
        return f"if {describe_expr(expr['args'][0])} then {describe_expr(expr['args'][1])} else {describe_expr(expr['args'][2])}"
    if op in ("any", "all", "count"):
        domain = expr.get("domain")
        v = expr.get("var")
        where = expr.get("where")
        body = describe_expr(expr["body"])
        if op == "count":
            return f"count({v} in {domain}{' where ' + describe_expr(where) if where is not None else ''}: {body})"
        word = "any" if op == "any" else "every"
        return f"{word} {v} in {domain}{' with ' + describe_expr(where) if where is not None else ''} satisfies {body}"
    if op in PRIMITIVES:
        args = expr.get("args", [])
        if op == "line":
            return f"line({describe_expr(args[0])}, k={describe_expr(args[1])}, dirs {describe_expr(args[2])})"
        if op == "group":
            return f"group({describe_expr(args[0])}, k={describe_expr(args[1])}, diag={describe_expr(args[2])})"
        if op == "connect":
            return f"connect({describe_expr(args[0])}, {describe_expr(args[1])}–{describe_expr(args[2])})"
        if op == "goal_cells":
            return (
                f"control goal cells {describe_expr(args[1])} "
                f"({describe_expr(args[2])}"
                + (f", k={describe_expr(args[3])}" if args[2].get("value") == "at_least" else "")
                + ")"
            )
        return f"{op}(" + ", ".join(describe_expr(a) for a in args) + ")"
    return str(op)


def expr_path_replace(
    expr: dict[str, Any], path: tuple[Any, ...], replacement: dict[str, Any]
) -> dict[str, Any]:
    """Return a copy of ``expr`` with the node at ``path`` replaced."""
    if not path:
        return replacement
    node = dict(expr)
    head = path[0]
    rest = path[1:]
    if head == "args":
        idx = path[1]
        args = list(node["args"])
        args[idx] = expr_path_replace(args[idx], path[2:], replacement)
        node["args"] = args
        return node
    if head in ("arg", "body", "where"):
        node[head] = expr_path_replace(node[head], rest, replacement)
        return node
    raise KeyError(f"unknown expr path component {head!r}")


def iter_expr_nodes(expr: dict[str, Any], path: tuple[Any, ...] = ()):
    yield path, expr
    op = expr.get("op")
    if op == "not":
        yield from iter_expr_nodes(expr["arg"], path + ("arg",))
    elif op in ("any", "all", "count"):
        if expr.get("where") is not None:
            yield from iter_expr_nodes(expr["where"], path + ("where",))
        yield from iter_expr_nodes(expr["body"], path + ("body",))
    elif op not in ("const", "var") and isinstance(expr.get("args"), list):
        for i, a in enumerate(expr["args"]):
            yield from iter_expr_nodes(a, path + ("args", i))


__all__ = [
    "ARITH_OPS",
    "CORE_OPS",
    "DOMAINS",
    "EXPR_SCHEMA_VERSION",
    "PRIMITIVES",
    "RUNTIME_VARS",
    "all_",
    "any_",
    "call",
    "canonical_expr",
    "compile_expr",
    "const",
    "count_nodes",
    "describe_expr",
    "expr_hash",
    "expr_json",
    "expr_path_replace",
    "is_valid_expr",
    "iter_expr_nodes",
    "not_",
    "primitive_names",
    "run_bytecode",
    "validate_bytecode",
    "validate_expr",
    "var",
]
