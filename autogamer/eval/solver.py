"""Exact minimax solver for small games, with a state cap.

Cycles are treated as draws (close to the threefold-repetition rule).  State
keys include ply so the max-turns limit is respected exactly.  If the cap is
exceeded the result is marked unsolved rather than guessing.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from autogamer.engine.game import (
    DRAW,
    ONGOING,
    CompiledRules,
    initial_state,
    legal_actions,
    step,
)


@dataclass
class SolveResult:
    solved: bool
    value: int | None = None  # from initial player's perspective: 1 win, 0 draw, -1 loss
    states: int = 0
    optimal_actions: list[int] | None = field(default=None)
    reason: str | None = None


class _Abort(Exception):
    pass


def solve(compiled: CompiledRules, max_states: int = 20000) -> SolveResult:
    if getattr(compiled, "piece_mode", False) or getattr(compiled, "go_mode", False):
        return SolveResult(False, None, 0, None, "exact solver not supported for this ruleset mode")
    st0 = initial_state(compiled)
    if st0.result != ONGOING:
        val = 0 if st0.result == DRAW else (1 if st0.result == st0.turn else -1)
        return SolveResult(True, val, 0, [], None)

    memo: dict[tuple[int, int, int, int], int] = {}
    path: set[tuple[int, int, int]] = set()
    counter = [0]

    def terminal_value(st) -> int:
        if st.result == DRAW:
            return 0
        return 1 if st.result == st.turn else -1

    def val(st) -> int:
        if st.result != ONGOING:
            return terminal_value(st)
        key = (st.p0, st.p1, st.turn, st.ply)
        cached = memo.get(key)
        if cached is not None:
            return cached
        pos = (st.p0, st.p1, st.turn)
        if pos in path:
            return 0
        counter[0] += 1
        if counter[0] > max_states:
            raise _Abort()
        path.add(pos)
        best = -1
        try:
            for a in legal_actions(compiled, st):
                v = -val(step(compiled, st, a))
                if v > best:
                    best = v
                    if best == 1:
                        break
        finally:
            path.remove(pos)
        memo[key] = best
        return best

    try:
        value = val(st0)
        optimal: list[int] = []
        for a in legal_actions(compiled, st0):
            if -val(step(compiled, st0, a)) == value:
                optimal.append(a)
        return SolveResult(True, value, counter[0], optimal, None)
    except _Abort:
        return SolveResult(False, None, counter[0], None, f"state cap {max_states} exceeded")
