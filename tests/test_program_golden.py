"""Golden state-transition digests for canonical rule programs.

These lock the program-native engine's behaviour across all builtin families
(placement, capture, asymmetry, Go, pieces, check/connection/expression goals)
against deterministic random playouts.
"""

import hashlib
import json

import numpy as np

from autogamer.engine import compile_rules, initial_state, legal_actions, step
from autogamer.engine.game import ONGOING
from autogamer.rules import BUILTINS
from autogamer.rules.program_canonical import canonicalize_program

EXPECTED = {
    "chain_capture_4x4": "5a4f811a1b5a04a4",
    "checker_war_4x4": "0d4f3870d0691a41",
    "connect_5x5": "0b3a811d17d5f3da",
    "custodian_4x4": "0d0c51ddc929f24e",
    "directional_lines_5x5": "1c62badcd78ca28d",
    "drop_duel_4x4": "0b4f65be02826888",
    "five_in_row_6x6": "aedcfcf29fcef531",
    "flip_4x4": "c8206876962b1301",
    "four_in_row_5x5": "245fa763dc1b9fbf",
    "go_lines_5x5": "a6b4a2ec8b7e723e",
    "graph_connect_3x3": "0a68f8478c9ef241",
    "graph_lines_4x4": "d447e42c6cef0cb7",
    "graph_race_3x3": "9d0872bcb01b425a",
    "hex_chess_4x4": "82319c07bfd312ce",
    "hex_connect_5x5": "2fee34b40a63cfa2",
    "hex_lines_4x4": "e4df22940a3443c6",
    "tempo_4x4": "d77ed5058800975f",
    "mini_go_7x7": "b26be8bfa3370e1e",
    "misere_tic_tac_toe": "0b4a9aa53d98e52f",
    "piece_drop_4x4": "d376793f3ec32c7e",
    "place_or_move_4x4": "8aa9394de127ae6c",
    "race_5x5": "574b5ed3106a4542",
    "simple_chess": "9f566d4d42c0dc11",
    "three_in_row_4x4": "f3f249f5d902dfdf",
    "tic_tac_toe": "14e9fb0532ac4696",
    "unequal_lines_5x5": "245fa763dc1b9fbf",
}


def _digest(program):
    compiled = compile_rules(program)
    rng = np.random.default_rng(0)
    trace = []
    for _ in range(3):
        st = initial_state(compiled)
        steps = 0
        cap = min(compiled.max_turns + 2, 120)
        while st.result == ONGOING and steps < cap:
            legal = legal_actions(compiled, st)
            if not legal:
                break
            action = int(legal[int(rng.integers(len(legal)))])
            steps += 1
            st = step(compiled, st, action)
            trace.append(
                [st.p0, st.p1, st.turn, st.ply, st.result, st.passes, len(legal)]
            )
        trace.append([st.result, steps])
    blob = json.dumps(trace, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:16]


def test_builtin_program_golden_traces():
    actual = {}
    for name, program in BUILTINS.items():
        actual[name] = _digest(canonicalize_program(program))
    assert actual == EXPECTED
