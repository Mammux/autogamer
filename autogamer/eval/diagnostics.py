"""Rule-utilization diagnostics and trajectory measurements.

Evaluation should not reward a ruleset for declaring mechanics that can never
be exercised (for example a movement rule that never unlocks in
``place_then_move`` because the game always ends first).  This module samples
play from random playouts and strong-play action sequences and records which
declared rule modules are reachable, which were actually exercised, and which
are dead.
"""

from __future__ import annotations

from typing import Any, Iterable

import numpy as np

from autogamer.engine.game import (
    DRAW,
    ONGOING,
    CompiledRules,
    decode_action,
    initial_state,
    legal_actions,
    step,
)
from autogamer.rules.expr import primitive_names
from autogamer.rules.program import piece_royal_attacked, piece_royal_count

TRACKED_MECHANISMS = ("placement", "movement", "capture", "pie")


def declared_mechanisms(compiled: CompiledRules) -> list[str]:
    """Mechanics explicitly declared by the program (whether or not they fire)."""
    setup = compiled.program.get("setup") or {}
    pieces = setup.get("pieces") or []
    mechs: list[str] = []
    if compiled.go_mode:
        mechs.append("placement")
        mechs.append("capture")
        return mechs
    if compiled.piece_mode:
        mechs.append("movement")
        can_capture = any(
            str(pat.get("capture", "any")) in ("any", "capture")
            for piece in pieces
            for pat in piece.get("moves", [])
        )
        if can_capture or compiled.win_type == "royal":
            mechs.append("capture")
        return mechs
    specs = compiled.specs
    if any(spec.placement is not None for spec in specs):
        mechs.append("placement")
    if any(spec.movement is not None for spec in specs):
        mechs.append("movement")
    if any(spec.capture is not None for spec in specs):
        mechs.append("capture")
    if compiled.pie_rule:
        mechs.append("pie")
    return mechs


def _opp_count(state, mover: int) -> int:
    return state.p1.bit_count() if mover == 0 else state.p0.bit_count()


def _own_count(state, mover: int) -> int:
    return state.p0.bit_count() if mover == 0 else state.p1.bit_count()


def _program_trigger_exprs(compiled: CompiledRules) -> dict[str, Any]:
    program = getattr(compiled, "program", None) or {}
    exprs: dict[str, Any] = {}
    for key in ("objectives", "legality", "triggers", "scoring"):
        for entry in program.get(key, []) or []:
            for field in ("when", "value"):
                if entry.get(field) is not None:
                    exprs[f"{key}:{entry.get('id')}:{field}"] = entry[field]
    return exprs


def _play_random_sequence(compiled: CompiledRules, rng: np.random.Generator) -> list[int]:
    st = initial_state(compiled)
    actions: list[int] = []
    cap = compiled.max_turns + 3
    while st.result == ONGOING and len(actions) < cap:
        legal = legal_actions(compiled, st)
        if not legal:
            break
        a = legal[int(rng.integers(len(legal)))]
        actions.append(a)
        st = step(compiled, st, a)
    return actions


def analyze_utilization(
    compiled: CompiledRules,
    action_sequences: Iterable[Iterable[int]] = (),
    random_playouts: int = 8,
    seed: int = 0,
    state_cap: int = 80,
    simulation_cap: int = 1200,
) -> dict[str, Any]:
    """Measure declared vs. reachable vs. exercised rule modules.

    ``action_sequences`` are usually strong-play games collected during the
    arena phase.  A few uniformly random playouts are added so rare mechanics
    are sampled from a different policy as well.
    """
    rng = np.random.default_rng(seed)
    declared = declared_mechanisms(compiled)
    sequences: list[list[int]] = [list(seq) for seq in action_sequences]
    capture_any = False
    capture_kinds: set[str] = set()
    pie_seen = False
    pass_seen = False
    royal_capture_seen = False
    suicide_seen = False
    check_seen = False
    checkmate_seen = False
    is_check_game = bool(getattr(compiled, "piece_mode", False) and getattr(compiled, "royal_check", False))
    for _ in range(max(0, random_playouts)):
        sequences.append(_play_random_sequence(compiled, rng))

    legal_kinds: set[str] = set()
    exercised_counts: dict[str, int] = {
        "placement": 0,
        "movement": 0,
        "capture": 0,
        "pie": 0,
        "pass": 0,
    }
    reachable: dict[str, bool] = {m: False for m in TRACKED_MECHANISMS}
    sampled_states: set[tuple[Any, ...]] = set()
    simulated = 0
    states_seen = 0
    error: str | None = None

    def _capture_possible(st) -> bool:
        nonlocal simulated
        if simulated >= simulation_cap:
            return False
        legal = legal_actions(compiled, st)
        mover = st.turn
        before = _opp_count(st, mover)
        if before == 0:
            return False
        for a in legal:
            if simulated >= simulation_cap:
                break
            simulated += 1
            try:
                after = step(compiled, st, a)
            except Exception:
                continue
            if _opp_count(after, mover) < before:
                return True
        return False

    for seq in sequences:
        st = initial_state(compiled)
        for a in seq:
            if st.result != ONGOING:
                break
            # State reachability checks (deduplicated and bounded).
            skey = (
                st.p0,
                st.p1,
                st.turn,
                st.passes,
                getattr(st, "pieces0", ()),
                getattr(st, "pieces1", ()),
            )
            if skey not in sampled_states and len(sampled_states) < state_cap:
                sampled_states.add(skey)
                states_seen += 1
                legal = legal_actions(compiled, st)
                kinds = {decode_action(compiled, x)[0] for x in legal}
                legal_kinds.update(kinds)
                if "place" in kinds:
                    reachable["placement"] = True
                if "move" in kinds:
                    reachable["movement"] = True
                if "swap" in kinds:
                    reachable["pie"] = True
                if (
                    "capture" in declared
                    and not reachable["capture"]
                    and _capture_possible(st)
                ):
                    reachable["capture"] = True

            if is_check_game:
                try:
                    if piece_royal_attacked(
                        compiled, 0, st.pieces0, st.pieces1
                    ) or piece_royal_attacked(compiled, 1, st.pieces0, st.pieces1):
                        check_seen = True
                except Exception:
                    pass

            kind, _x, _y = decode_action(compiled, int(a))
            mover = st.turn
            before = _opp_count(st, mover)
            before_own = _own_count(st, mover)
            before_royal_opp = (
                piece_royal_count(compiled, 1 - mover, st.pieces0, st.pieces1)
                if getattr(compiled, "piece_mode", False)
                else 0
            )
            try:
                nxt = step(compiled, st, int(a))
            except Exception as exc:  # defensive: count sequence up to failure
                error = f"{type(exc).__name__}: {exc}"
                break
            if kind == "place":
                exercised_counts["placement"] += 1
            elif kind == "move":
                exercised_counts["movement"] += 1
            elif kind == "swap":
                exercised_counts["pie"] += 1
                pie_seen = True
            elif kind == "pass":
                exercised_counts["pass"] += 1
                pass_seen = True
            if _opp_count(nxt, mover) < before:
                exercised_counts["capture"] += 1
                capture_any = True
                effect = getattr(compiled, "capture_effect", (None, None))[mover]
                if effect:
                    capture_kinds.add(effect)
            if getattr(compiled, "piece_mode", False) and (
                piece_royal_count(compiled, 1 - mover, nxt.pieces0, nxt.pieces1)
                < before_royal_opp
            ):
                royal_capture_seen = True
            if (
                getattr(compiled, "go_mode", False)
                and getattr(compiled, "plan_allow_suicide", False)
                and kind == "place"
                and _own_count(nxt, mover) <= before_own
            ):
                suicide_seen = True
            if is_check_game:
                try:
                    if piece_royal_attacked(
                        compiled, nxt.turn, nxt.pieces0, nxt.pieces1
                    ) and nxt.result in (0, 1):
                        checkmate_seen = True
                except Exception:
                    pass
            st = nxt
        if error:
            break

    # A legal kind observed in a sampled state is also "reachable" even if it
    # was only seen via the kind scan above.
    if "place" in legal_kinds:
        reachable["placement"] = True
    if "move" in legal_kinds:
        reachable["movement"] = True
    if "swap" in legal_kinds:
        reachable["pie"] = True

    exercised = {
        m: exercised_counts.get(m, 0) > 0 for m in TRACKED_MECHANISMS
    }
    # If a mechanism was exercised it was necessarily reachable.
    reachable = {m: bool(reachable.get(m) or exercised.get(m)) for m in TRACKED_MECHANISMS}
    dead = [m for m in declared if not reachable[m] and not exercised[m]]
    unexercised = [m for m in declared if reachable[m] and not exercised[m]]

    if declared:
        utilization = sum(1 for m in declared if not (m in dead)) / len(declared)
        exercised_fraction = sum(1 for m in declared if exercised[m]) / len(declared)
    else:
        utilization = 1.0
        exercised_fraction = 1.0

    program = getattr(compiled, "program", None) or {}
    trigger_ids = [str(t.get("id")) for t in program.get("triggers", [])]
    fired_ids: set[str] = set()
    for tid in trigger_ids:
        if tid == "pie_swap" and pie_seen:
            fired_ids.add(tid)
        elif tid == "go_pass" and pass_seen:
            fired_ids.add(tid)
        elif tid == "go_suicide" and suicide_seen:
            fired_ids.add(tid)
        elif tid in ("go_capture", "piece_capture") and capture_any:
            fired_ids.add(tid)
        elif tid == "piece_royal_capture" and royal_capture_seen:
            fired_ids.add(tid)
        elif tid.startswith("capture_"):
            kind_name = tid[len("capture_"):]
            if kind_name in capture_kinds:
                fired_ids.add(tid)
        elif tid == "royal_safety" and check_seen:
            fired_ids.add(tid)
        elif tid == "checkmate" and checkmate_seen:
            fired_ids.add(tid)
        elif tid == "phase_placement_then_movement" and exercised.get("movement"):
            fired_ids.add(tid)
    declared_primitives: set[str] = set()
    for expr in _program_trigger_exprs(compiled).values():
        declared_primitives |= primitive_names(expr)

    # Dead mechanics get a steep penalty; declared-but-unexercised modules a
    # smaller one.  The multiplier is applied to the final scalar score.
    multiplier = 0.5 ** len(dead) * (0.85 ** len(unexercised))
    return {
        "declared": declared,
        "reachable": {m: reachable[m] for m in declared},
        "exercised": {m: exercised[m] for m in declared},
        "exercised_counts": exercised_counts,
        "dead": dead,
        "unexercised": unexercised,
        "utilization": round(float(utilization), 4),
        "exercised_fraction": round(float(exercised_fraction), 4),
        "multiplier": round(float(max(0.05, multiplier)), 4),
        "sampled_states": states_seen,
        "simulations": simulated,
        "games": len(sequences),
        "triggers_declared": trigger_ids,
        "triggers_fired": sorted(fired_ids),
        "triggers_unfired": sorted(set(trigger_ids) - fired_ids),
        "declared_primitives": sorted(declared_primitives),
        "error": error,
    }


def trajectory_metrics(
    compiled: CompiledRules,
    action_sequences: Iterable[Iterable[int]],
) -> dict[str, Any]:
    """Compute state-diversity, opening-diversity and pacing metrics from games."""
    seqs = [list(seq) for seq in action_sequences]
    if not seqs:
        return {
            "games": 0,
            "unique_state_ratio": 0.0,
            "opening_diversity": 0.0,
            "mean_length": 0.0,
            "length_std": 0.0,
        }
    lengths: list[int] = []
    unique_ratios: list[float] = []
    first_actions: CounterType = {}
    for seq in seqs:
        st = initial_state(compiled)
        seen: set[tuple[Any, ...]] = set()
        plies = 0
        for i, a in enumerate(seq):
            if st.result != ONGOING:
                break
            key = (st.p0, st.p1, st.turn, getattr(st, "pieces0", ()), getattr(st, "pieces1", ()))
            seen.add(key)
            plies += 1
            if i == 0:
                first_actions[int(a)] = first_actions.get(int(a), 0) + 1
            try:
                st = step(compiled, st, int(a))
            except Exception:
                break
        lengths.append(plies)
        unique_ratios.append(len(seen) / max(1, plies))
    st0 = initial_state(compiled)
    initial_legal = len(legal_actions(compiled, st0)) if st0.result == ONGOING else 0
    denom = min(len(seqs), initial_legal)
    opening_diversity = min(1.0, len(first_actions) / denom) if denom > 0 else 0.0
    arr = np.asarray(lengths, dtype=float)
    return {
        "games": len(seqs),
        "unique_state_ratio": float(np.mean(unique_ratios)),
        "opening_diversity": float(opening_diversity),
        "mean_length": float(arr.mean()),
        "length_std": float(arr.std()),
    }


def tension_details(
    traces: list[list[float]],
    results: list[int] | None = None,
) -> dict[str, Any]:
    """Richer tension statistics: lead changes, comebacks and close finishes."""
    n = 0
    flip_counts: list[int] = []
    comebacks: list[bool] = []
    early_decided: list[bool] = []
    late_swings: list[bool] = []
    for i, tr in enumerate(traces):
        if len(tr) < 3:
            continue
        n += 1
        signs = [1 if v > 0.1 else (-1 if v < -0.1 else 0) for v in tr]
        nonzero = [s for s in signs if s != 0]
        flips = sum(1 for a, b in zip(nonzero, nonzero[1:]) if a != b)
        flip_counts.append(flips)
        mid = tr[len(tr) // 2]
        early_decided.append(abs(mid) > 0.7)
        late_swings.append(
            any(
                (a > 0.2 and b < -0.2) or (a < -0.2 and b > 0.2)
                for a, b in zip(tr[-max(3, len(tr) // 3):], tr[-max(3, len(tr) // 3) + 1:])
            )
        )
        res = results[i] if results is not None and i < len(results) else None
        if res in (0, 1):
            winner_sign = 1 if res == 0 else -1
            behind = any(v * winner_sign < -0.25 for v in tr)
            comebacks.append(behind)
        elif res == DRAW:
            comebacks.append(False)
    if n == 0:
        return {
            "games": 0,
            "mean_lead_changes": 0.0,
            "comeback_rate": 0.0,
            "early_decided_rate": 0.0,
            "late_swing_rate": 0.0,
        }
    return {
        "games": n,
        "mean_lead_changes": float(np.mean(flip_counts)),
        "comeback_rate": float(np.mean(comebacks)) if comebacks else 0.0,
        "early_decided_rate": float(np.mean(early_decided)),
        "late_swing_rate": float(np.mean(late_swings)),
    }


CounterType = dict[int, int]
