# Frontier wave 2 — graph completion, hex pieces, reserve/drop and chain capture

Four separate feature commits expand the represented game space while keeping existing builtin
JSON/hashes/goldens unchanged and maintaining Python↔JavaScript/model-feature parity.

## 1. Graph completion

- Graph `line` objectives are simple edge-paths of length 3–4 (directions ignored), implemented in
  Python `BoardTopology` and JS `lineWindowsFor`.
- Graph initial `corners`/`checker` setups are allowed; classic `step`/`king`/`any` movement and
  replacement capture work end-to-end with JS parity.
- Topology mutation keeps graph lines and can convert initial-setup programs to graph.
- New builtin: `graph_race_3x3` (3×3 graph, 3-path lines, both placement and step/replacement
  movement, initial corners). Sliding/queen, custodian/flip, gravity and piece mode remain deferred
  on graphs.

## 2. Hex piece mode

- Piece mode is now supported on hex boards: step/ray offsets are axial hex deltas, with push/swap
  displacement, promotion, resources, royal capture and JS parity; square semantics unchanged.
- Validation uses topology-aware initial-win checks; topology mutation converts piece programs
  between square and hex; graph piece mode remains rejected.
- New builtin: `hex_chess_4x4` (4×4 hex, royal K + sliding R on six hex axes, initial layout), also
  added to default `frontier_builtins`.

## 3. Reserve / drop

- `setup.reserve = {"initial": [x, o], "capture_to_reserve": bool, "piece": id}` enables drop actions
  on empty cells through the unused `<N` placement action-id slot: classic stone drops (`mode=move|both`,
  `placement=None`, initial setup) and piece drops (one configured reserve piece type).
- Drops consume reserve counts; captures can add removed material to the capturer's reserve.
- Reserve counts are in `State`, position keys, learner scalar features (+2), exported model metadata,
  JS state/history/legality/apply paths, validation/canonicalization/coverage/complexity/diagnostics
  and mutation operator `reserve`.
- New builtin: `drop_duel_4x4` (4×4 drop+capture duel, reserve 2/2, capture→reserve).

## 4. Multi-capture chain

- `setup.chain_capture = true` in classic move/both games with movement+capture for both players:
  after a capturing move, if the moved stone has another capture from its destination the mover keeps
  the turn and legal actions are restricted to those capturing continuations (`State.chain_cell`);
  when none remain the turn passes. Completing an objective mid-chain ends the game immediately.
- Chain state is part of position keys and learner scalar features (+1), mirrored in JS engine
  legality/apply/history and model feature export, validation, coverage/complexity/diagnostics and
  mutation operator `chain_capture`; incompatible with Go/pieces, action points, pie rule, reserve,
  phases and tempo.
- New builtin: `chain_capture_4x4` (4×4 checker-style king capture with 4-in-row objective).

## Verification

- Full suite: **179 passed, 1 deselected** (known pre-existing
  `tests/test_learn.py::test_learner_improves_against_random` threshold failure).
- New tests: graph line/race/JS parity and mutation; hex piece validation/JS/model parity; reserve
  classic/piece drops/capture/features/model parity/validation; chain engine/JS/features/model
  parity/validation; updated golden digests for the four new builtins.
- Cache schema bumped 14→15 for reserve and 15→16 for chain capture.
