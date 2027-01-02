# autogamer

An application for exploring a solution space of simple board-game rulesets in the vein of
tic-tac-toe. Each candidate ruleset is trained from scratch with a small self-play network
(no-search Q-learning by default, with an optional AlphaZero-style PUCT MCTS trainer), then
scored on criteria meant to capture what makes a game interesting for humans.

The loop is:

1. **Represent** a game as a structured ruleset (board, objective, placement/movement/capture,
   termination, optional pie rule).
2. **Train** a small Q-network by self-play to play that ruleset, saving a checkpoint per round.
3. **Evaluate** the checkpoints in an arena: how long training keeps improving the model, how
   often a better-trained model beats a less-trained one, and supporting balance/tension/diversity
   signals.
4. **Evolve**: keep a quality-diversity archive of the best rulesets, mutate them, and promote
   promising cheap evaluations to full ones within a time budget.

Everything is CPU-friendly (developed on an Apple-silicon laptop) and runs from the CLI with
saved artifacts.

## Quickstart

```bash
python3 -m venv .venv
.venv/bin/pip install -e '.[dev]'
.venv/bin/autogamer list-builtins
.venv/bin/autogamer eval tic_tac_toe --out runs/my-eval
.venv/bin/autogamer eval simple_chess --out runs/eval-simple-chess
.venv/bin/autogamer eval mini_go_7x7 --out runs/eval-mini-go
.venv/bin/autogamer search --budget 5m --out runs/demo
.venv/bin/autogamer show runs/demo --top 10
.venv/bin/autogamer report runs/demo --open
.venv/bin/autogamer verify runs/demo --top 3
.venv/bin/autogamer play runs/demo <ruleset-hash> --open
.venv/bin/autogamer replay runs/demo <ruleset-hash>
.venv/bin/autogamer rate runs/demo <ruleset-hash> --enjoyment 4 --fairness balanced --verdict just_right
.venv/bin/autogamer calibrate runs/demo
```

`autogamer eval` accepts a builtin name or a path to a ruleset JSON file. `search` is resumable:
running it again with the same `--out` reuses cached evaluations and adds the new budget. Search
uses parallel workers and a shared per-user evaluation cache by default; both are configurable.

### Play the discovered ruleset

`web/index.html` is a standalone page for the ruleset that scored best in a local 5-minute search:

> `6x5 5-in-row[d1/d2/h/v] mode=place place=any capture=flip max_turns=50`

Open it directly in a browser:

```bash
open web/index.html
```

It implements the same placement, orthogonal sandwich-flip and win rules as the engine. Pick
"Practice bot" (a small built-in heuristic, not the trained model) or "Two players", hover an
empty square to preview which stones would flip, and use Undo/New game as needed. The board
fills at 30 placements, so a full board without five in a row is a draw.

### Play any evaluated ruleset

`autogamer play <run_dir> <hash>` generates a standalone HTML page for any valid result in a run,
using the same design and a generic JavaScript implementation of the full ruleset grammar. When a
saved checkpoint exists for that program (`models/verified/` preferred over `models/`), the page
embeds it and offers **Trained model** as the default opponent, alongside the built-in heuristic
bot and two-player mode. The browser runs the policy network directly from exported weights with
the same board/rule-context features as training; no server or network access is required. Use
`--model CKPT` to embed a specific `.pt` checkpoint, `--seed N` to choose among saved seeds, or
`--no-model` for the heuristic-only page. The page
supports placement, movement (click a stone, then a highlighted destination), replacement /
custodian / flip capture, line/group/majority/connect/royal/area objectives and misère, pie-rule
swaps, blocked cells, starting stones and per-player asymmetric rules, plus piece rulesets
(coloured tiles labelled with each piece letter and per-piece movement patterns) and Go-mode
rulesets (liberty captures, ko/suicide, area scoring, Pass button and consecutive-pass ending). The
page includes generated "How to play" bullets, move log, undo, scoreboard, two-player or
heuristic-bot modes, and a **Rate this game** panel: enjoyment (1–5), fairness, verdict (too random
/ too solved / too complex / just right), would-play-again and notes are saved in browser
localStorage and can be exported as JSON for `autogamer rate <run> --import`.

Note on `place_then_move`: it is **phase-based**, matching the engine — players place stones while
any legal placement exists for them, and only once no placement is possible do turns switch to
movement. The page labels the current phase, and the rules text explicitly notes that some games
can end before the movement phase is reached (for example a misère group objective that ends the
game while the board is still filling).

### Per-turn tempo mode

`setup.mode="tempo"` is a distinct per-turn tempo (not phase-based): every turn starts with a
placement step, then if the mover has a legal movement action they must move a stone on the
same turn (`State.tempo_stage` 0→1); if no placement exists the turn starts directly with
movement, and if no move exists after placement the turn passes. Placement or movement that
completes an objective wins immediately. Position keys include the tempo stage, the learner
gets a tempo-stage scalar feature, and the JS engine/play page, mutations and export parity
support the mode. Pie rule, action points and phases are not combined with tempo.

## Rule program grammar

The canonical representation is a versioned JSON **rule program** (`schema: "autogamer.rule-ir"`,
version 2) with top-level modules: `board`, `setup`, `players`, `actions`, `triggers`,
`objectives`, `legality`, `scoring` and `termination`.  Malformed or degenerate programs are
rejected by program-native structural checks and random-playout validation before training.

The fields below are the base `board`/`setup`/`players` inputs expanded into those modules by
`sync_program_modules` (and available through `autogamer.rules.builders`):

| Field | Values | Meaning |
|---|---|---|
| `width`, `height` | 3..8, at most 64 cells | rectangular board; cells indexed row-major |
| `blocked` | tuple of cell indices | permanently blocked cells |
| `topology` | `square` (default, omitted), `hex`, `graph` | board geometry; square keeps the original rule-program hash schema |
| `edges` | list of `[a, b]` cell pairs | required undirected adjacency for `topology="graph"` (no self-loops, no isolated unblocked cells, connected) |
| `win_type` | `line`, `group`, `majority`, `connect`, `expr`, `goal` | k-in-a-row, connected component of size k, most stones, (Hex/Y-style) connect X top-bottom / O left-right orthogonally, bounded objective expression, or control of designated goal cells (`goal_cells`, `goal_mode=all|any|at_least`, `k`) |
| `k` | >= 3 for line/group; goal threshold for `goal_mode=at_least` | line/group size (0 for majority/connect/expr, or when goal mode is all/any) |
| `directions` | `h`, `v`, `d1`, `d2` | line directions |
| `group_diagonal` | bool | 8-connected groups instead of 4-connected |
| `misere` | bool | completing the objective loses; for majority, fewer stones wins |
| `placement` | `any`, `adjacent_own`, `adjacent_stones`, `gravity` | where a placed stone may go |
| `movement` | `step`, `king`, `slide`, `queen`, `any` | how stones may move |
| `capture` | `replacement`, `custodian`, `flip` | landing/placing on an enemy replaces it; bracketing removes or flips enemies |
| `mode` | `place`, `move`, `both`, `place_then_move`, `tempo` | action repertoire; `place_then_move` places while possible, then moves; `tempo` gives every turn a placement step followed by a movement step |
| `initial` | `none`, `corners`, `checker` | optional starting stones |
| `pie_rule` | bool | second player may swap sides after the first placement |
| `max_turns` | between N and 4N plies | hard ply bound (and the only draw for piece rulesets) |
| `p0_rules`, `p1_rules` | optional per-player `PlayerRules` | asymmetric objective/capabilities (stored when the two players differ) |
| `pieces` | optional tuple of `PieceDef` | piece definitions for `mode=pieces` (movement patterns, `royal` flag, optional `promotes_to`, `promotion_cells`, `cooldown`, `max_uses`) |
| `regions` | optional list of disjoint cell lists | territory regions used by `win_type="territory"` |
| `action_points` | int 1..4 (optional) | multiple place/move actions per turn; the spare action slot becomes End turn |
| `phases`, per-player `phase_objectives` | optional phase list and per-phase objective specs | phased objectives that advance after plies, captures or a trigger expression |
| `initial_pieces` | optional `(player, cell, piece_id)` tuples | explicit starting layout in piece mode |
| `repetition_limit` | int or `None` (default 3) | threefold-style repetition draw limit; piece and Go rulesets require `None` |
| `komi`, `ko_rule`, `allow_suicide`, `passes_to_end` | Go-mode options | area-scoring komi (added to O), `simple`/`superko`/`none` ko, suicide policy, consecutive passes that end the game |
| `royal_check` | bool (piece mode only) | optional check/royal-safety mode: moves leaving your royal attacked are illegal, checkmate wins and stalemate is a draw |
| `expr` | bounded expression AST | custom objective expression (`win_type="expr"`), either shared or per-player in `p0_rules`/`p1_rules` |

### Hex and graph topologies

- **Hex** (`topology="hex"`): odd-r offset hex grid on the existing `width × height` layout, with
  six-neighbour adjacency. Line objectives use the three hex axes `h`, `d1`, `d2` (not `v`);
  placement, movement (`step`/`king` = neighbours, `slide`/`queen` = hex rays), custodian/flip
  capture, Go liberties/area, connection, goal/territory and group objectives all use the hex
  geometry. Piece mode is supported on hex (piece steps/rays are axial hex deltas, with resources,
  promotion, push/swap and royal check), while gravity, diagonal-group flag and classic custom
  initial layouts are square-only.
- **Graph** (`topology="graph"` with explicit `edges`): grid-indexed nodes with arbitrary undirected
  adjacency. Supports classic placement (`any`/`adjacent_own`/`adjacent_stones`), `step`/`king`/`any`
  movement, replacement capture (or none), group/goal/majority/territory/expr objectives, Go mode,
  `line` objectives as simple edge-paths of length 3–4 (directions ignored), initial corners/checker
  setups, and connection with explicit per-player `connect_from` / `connect_to` terminal cell sets.
  Sliding movement, custodian/flip capture, gravity and pieces remain deferred on graphs.
- Both non-square topologies add two topology scalar features to the learner (after the existing
  rule-context and optional action-point/phase scalars); square feature shapes are unchanged.
  Programs are stored canonically without square symmetry reduction for non-square boards.
- Play pages render offset hex cells and graph nodes/edges with the same topology-aware JS engine,
  and the trained-model export works for hex/graph checkpoints. Topology is searchable via
  `topology` (square↔hex↔graph), `graph_edges` and `graph_terminals` mutation operators.

By default both players share the same player spec. A program can give X and O separate specs
(`win_type`, `k`, `directions`, `group_diagonal`, `misere`, `placement`, `movement`, `capture`,
`expr`, `goal_cells`, `goal_mode`); both players must share the objective family (`win_type`), while
line length, directions, misère, capture, expression, goal cells and placement/movement abilities
may differ.

Termination is explicit in the program's `termination` module: immediate objectives, full-board
resolution, repetition/max-turn resolution and no-legal-move outcomes all come from program data.
Action ids are global per board size: `0..N-1` place, `N..N+N*N-1` move `src -> dst`, and `N+N*N`
pie-rule swap. Programs are canonicalized under the board symmetries that preserve player identity,
the labelled starting setup and the gravity direction, so equivalent descriptions collapse to one
`program_hash` (asymmetric players are not swapped because X always moves first).

Additional objective/gameplay modules:

- **Territory** (`win_type="territory"`): end-of-game scoring over `setup.regions`. Each region
  goes to the player with strictly more stones in it; score is controlled region cells, with total
  stones as tie-break. Available in classic, piece and Go programs.
- **Action points** (`setup.action_points`): classic/piece turns can contain up to N place/move
  actions; `End turn` reuses the pie swap action slot (pie rule is therefore disallowed with action
  points).
- **Reserve / drop** (`setup.reserve = {"initial": [x, o], "capture_to_reserve": bool, "piece": id}`):
  classic stone games (`mode=move|both`, `placement=None`, non-empty initial setup) and piece games
  (single configured reserve piece type) can hold reserve stones/pieces and drop them onto any empty
  cell using action ids `< N` (the existing placement slot; model policy heads need no change).
  Captures can add removed opponent stones/pieces to the capturer's reserve. Reserve counts are
  part of position keys, learner scalar features and JS/play-page state; reserve is incompatible
  with Go, pie rule, action points, classic phases and piece royal_check.
- **Multi-capture chains** (`setup.chain_capture = true`): classic move/both games with movement
  and capture for both players force continuation after a capturing move. If the moved stone has
  another legal capture from its destination, the mover keeps the turn and legal actions are
  restricted to those capturing continuations (`State.chain_cell`); when no continuation exists the
  turn passes normally. Chain state is part of position keys and learner scalar features, mirrored
  in JS/play page, and incompatible with Go/pieces, action points, pie rule, reserve, phases and
  tempo.
- **Phased objectives** (`setup.phases` + per-player `phase_objectives`): each phase has its own
  immediate objective; phases advance after a number of actions, after a capture, or via a trigger
  expression. Phased programs are supported in classic and piece modes.

### Piece rulesets and `simple_chess`

Boards can be up to 8×8 (64 cells). A ruleset with `mode="pieces"` uses per-piece movement
patterns instead of the single-stone movement module:

- `PieceDef(id, moves, royal, promotes_to=None, promotion_cells=None)`: each `MovePattern` is
  either leaper `steps` or sliding `rays` (optional `max_range`), with `capture` in `any` /
  `empty` / `capture`, and `relative=True` to orient offsets from player 0's forward direction
  (rotated 180° for player 1, e.g. pawns). A piece with `promotes_to` upgrades when it lands on
  the player's far rank (top row for X, bottom row for O), or on explicit per-player
  `promotion_cells`. A `MovePattern` may set `displacement="push"` (displace the enemy one square
  further, requiring a free square) or `"swap"` (exchange places instead of capturing). Pieces may
  set `cooldown` (owner turns resting after moving) and `max_uses` (limited number of moves).
- `initial_pieces` places stone types explicitly for each player; the board keeps per-player,
  per-piece-type bitboards.
- Captures are by landing on an opponent piece. By default capturing a `royal` piece wins
  immediately whenever royal pieces are present (a king is simply a capturable royal piece).
  Optional `royal_check=True` switches to check/royal-safety: a move that leaves your own royal
  piece attacked is illegal, having no legal move while in check is checkmate (opponent wins),
  and having no legal move while not in check is stalemate (draw). Check mode requires exactly one
  royal piece per player in the initial layout.
- Piece rulesets support `win_type` in `royal`, `line`, `group`, `majority` or `connect` (with normal `k`,
  `directions`, `group_diagonal` and `misere` semantics, using any owned piece toward the
  objective). `royal` requires exactly one royal piece per player in the starting layout; other
  objectives may optionally include royal pieces as an extra capture win. Piece mode requires
  `repetition_limit=None` and terminates on royal capture, objective completion, no legal moves
  (that player loses — no stalemate draw), majority resolution at the move limit, or `max_turns`
  (a draw for non-majority objectives). There is no full-board or repetition draw in piece mode.

The built-in `simple_chess` is an 8×8 variant: standard starting layout and pieces, one-step pawns
(no double-step), no castling, no en passant, no promotion, capturable kings, and a 200-ply move
limit. Evaluation of piece rulesets uses a reduced profile (`piece_config`: 8 rounds, 2 seeds,
32 self-play games/round, smaller arena matches, ~15–20 s on the dev laptop), skips the exact solver,
and uses `2P + 3` input channels (per-type own/opponent planes plus blocked, empty and seat planes).
`eval simple_chess` picks this profile automatically. Piece rulesets are excluded from default
search seeds and from the default benchmark (use `benchmark --include-pieces` to include them).
Go-mode rulesets follow the same integration pattern (`go_config`, solver skipped, report/replay
support, benchmark exclusion). Both piece and Go rulesets are playable in the generic player
(`autogamer play`): piece tiles show their piece letter, and Go games get a Pass button. Search can
reach both families through family-conversion mutations and uses the calibrated
`piece_config`/`go_config` profiles for those candidates (see Search loop).

### Go-mode rulesets and `mini_go_7x7`

A ruleset with `mode="go"` is a two-colour placement game with Go mechanics, using the existing
single-stone bitboards and action space:

- Stones are placed on empty unblocked points (classic placement ids); captures remove every
  connected opponent group with zero liberties after a placement. Own-group suicide is illegal
  unless `allow_suicide=True` (then the own group is removed).
- `ko_rule` is `simple` (cannot immediately recreate the previous position), `superko`
  (positional superko: no repeated board+turn position in history) or `none`.
- The spare action id is reused as a **pass** action; `passes_to_end` consecutive passes end the
  game. `win_type="area"` resolves by **Chinese-style area scoring** (stones + empty regions
  bordered by only one colour), with `komi` added to O's score. `win_type="line"` / `"group"`
  additionally allow immediate pattern wins (with optional `misere`), falling back to area scoring
  at pass/move-limit end; `win_type="majority"` resolves by stone count plus komi at the end.
  Reaching `max_turns` always resolves by the selected end-scoring rule. There is no repetition
  or other draw rule; equal scores (integer komi/ties) are draws.
- `mini_go_7x7` is the built-in 7×7 variant: area scoring, komi 0.5, simple ko, suicide forbidden,
  two passes end, safety move limit 240. `eval mini_go_7x7` uses the reduced `go_config` profile
  (the same shape as piece rulesets, ~1 minute on the dev laptop), skips the exact solver, and
  reports `go_mode`/komi/ko descriptors. The classic 5-channel feature layout is unchanged; the
  network's spare swap logit scores the pass action. In the player, Go rulesets show captures,
  simple/superko ko, suicide and pass handling with a Pass button and move-log entries.

Builtins (used as calibration anchors and search seeds): `tic_tac_toe`, `misere_tic_tac_toe`,
`three_in_row_4x4`, `four_in_row_5x5`, `five_in_row_6x6`, `custodian_4x4`, `flip_4x4`,
`place_or_move_4x4`, `race_5x5`, `checker_war_4x4`, `unequal_lines_5x5` (X needs 4, O needs 5),
`directional_lines_5x5` (X needs horizontal, O vertical), `connect_5x5` (connection game: X links
top-bottom, O links left-right), `tempo_4x4` (per-turn place-then-move tempo), `hex_lines_4x4`,
`hex_connect_5x5`, `graph_connect_3x3`, `graph_race_3x3`, `drop_duel_4x4`,
`chain_capture_4x4` (frontier wave-2 classic seeds), `hex_chess_4x4` (hex piece-mode variant),
`graph_lines_4x4` (4×4 graph path-line + king/replacement variant), `piece_drop_4x4` (piece-cycle
variant with reserve drops), `go_lines_5x5` (line-objective Go variant), `simple_chess` (fixed
piece-mode variant), and `mini_go_7x7` (fixed Go-mode variant). The piece/Go
builtins are excluded from `default_builtin_names()` and from the default benchmark
(`benchmark --include-pieces` includes special-rule builtins), but default search seeds them via
`SearchConfig.frontier_builtins` (`simple_chess`, `mini_go_7x7`, `hex_chess_4x4`,
`piece_drop_4x4`, `go_lines_5x5`) alongside the hex/graph/tempo/drop/chain classic seeds so
Go/piece/hex/graph/frontier mechanics are explored from the start; search mutations can also
convert classic rulesets into piece/Go families and topology variants.

### Rule program, native engine and bytecode VM

The canonical, versioned **rule program** (`autogamer/rules/program.py`, schema
`autogamer.rule-ir` v2) is the only runtime, search and storage representation. The old
`Ruleset` authoring schema and converter live only in the isolated `autogamer.legacy` package:
`autogamer import-ruleset old.json --out program.json` converts old ruleset JSON one-way, and
`autogamer migrate-run <old_run> --out <new_run>` migrates old run databases (records, lineage,
ratings) to the program-native schema. No runtime engine, evaluation, search or player module
imports `autogamer.legacy`, and there is no reverse program-to-ruleset projection. Programs
contain:

- **Board/setup/players/actions** — explicit board, setup options, per-player specs, action
  templates and explicit `termination` rules (ply limit, no-actions, full-board, repetition).
- **Triggers and effects** — capture replacement/custodian/flip, Go capture/suicide/ko/pass, pie
  swap, royal-capture, phase unlocking and check/royal-safety are event triggers with condition
  expressions and ordered effects. The engine compiles capture, ko, suicide, pass, pie and
  legality plans from these triggers; program-native mutations can edit capture effects/players
  and Go trigger parameters directly.
- **Objectives, legality and scoring** — bounded boolean/arithmetic expressions over board
  primitives (`line`, `group`, `connect`, `ring`, `stone_count`, `piece_count`, `area_score`,
  `royal_count`, `royal_attacked`, `has_legal_move`, `cell_owner`, `cell_is_edge`, `opponent`)
  plus combinators and bounded `any`/`all`/`count` quantifiers over cells. The engine evaluates
  program objective expressions (with fast paths for simple line/group/connect patterns), program
  legality conditions and program scoring expressions for majority/Go resolution. The language is
  deliberately non-Turing-complete (no recursion or unbounded loops), so validation always
  terminates.
- **Expressions as objectives** — `win_type="expr"` (or a program objective module edit) stores an
  expression AST; mutation operators convert objectives into expressions and mutate AST subtrees
  (swap primitives, change `k`/directions, combine with and/or, tweak thresholds, mutate scoring
  expressions), so composite objectives and module edits are searchable without engine enum
  branches.
- **Canonical hash + bytecode compiler** — expressions are canonicalized (sorted commutative args,
  flattening, constant normalization), serialized deterministically and hashed with a schema
  version. `compile_expr` lowers them to a small stack bytecode (`PUSH`, `LOAD`, `CALL`, `QUANT`)
  with nested quantified subroutines; `compile_program` compiles objectives, legality, scoring and
  trigger conditions plus mechanics/termination plans. The Python VM (`ProgramRuntime`) and a
  matching JavaScript VM embedded in the play page execute the same bytecode and program schema.
  Board-symmetry canonicalization is program-native (`rules/program_canonical.py`).
  Evaluations record `descriptors.rule_program` (`schema`, `version`, `hash`);
  `autogamer validate <ruleset> --program` prints the canonical program and compiled plan.
- **Mutations and diagnostics over modules/AST** — program-native mutators edit board/setup,
  players/objectives, piece definitions/layouts, Go and capture trigger/effect modules, scoring
  expressions and objective ASTs directly; complexity is budgeted in search
  (`max_complexity_score`, default 12) and rule-utilization diagnostics report declared/fired
  program triggers and declared expression primitives.
- **Golden program corpus** — deterministic seeded playout traces for all builtins are locked in
  `tests/test_program_golden.py` as state-transition digests, alongside differential Python↔JS
  checks over the program schema.

### Rule-utilization and complexity diagnostics

Evaluation samples strong-play games plus a few random playouts and records which declared rule
modules (placement, movement, capture, pie rule) were **reachable** and actually **exercised**.
Declared-but-dead modules (for example a movement rule in `place_then_move` that never unlocks
before the game ends) apply a 0.5× score penalty each; reachable-but-unexercised modules apply a
smaller 0.85× penalty. `descriptors.rule_usage` stores declared/reachable/exercised/dead modules,
and `descriptors.live_modules` summarises live rules. `descriptors.complexity` records a simple
rule-complexity score/label (`simple`/`medium`/`complex`) and contributing features so elegant
games can be compared with complex ones and separated into archive bins.

## Learner

A small actor-critic-shaped conv network over the board cells with shared per-cell embeddings and
place / move / swap action scores plus a scalar value head. The default trainer uses no search; an
AlphaZero-style PUCT MCTS trainer is selectable.

- **Default no-search Q trainer** (`algorithm="q"`): a round collects a fixed number of games with
  an epsilon-greedy current network facing itself, a random opponent, or an older checkpoint
  (60/20/20), alternated seats, then runs a fixed number of gradient updates and saves a
  checkpoint.
- Default targets are Monte-Carlo outcomes for the chosen action (stable and simple on tiny games);
  minimax Q-learning with bootstrapped backups is available via `TrainingConfig(bootstrap=True)`.
  An auxiliary value head is trained on the eventual outcome and used for the tension metric.
- **AlphaZero-style PUCT trainer** (`algorithm="alphazero"`): self-play runs batched PUCT MCTS
  from the current policy/value network for every move, adds root Dirichlet noise, samples early
  moves by visit-count temperature then plays argmax, and records normalized visit-count policy
  targets. Updates train the policy head with masked cross-entropy and the value head with outcome
  MSE, keeping the same checkpoint format. Configure with `TrainingConfig(algorithm="alphazero",
  search_sims=..., c_puct=..., dirichlet_alpha=..., dirichlet_eps=..., temperature_moves=...)` or
  the CLI `--trainer alphazero --search-sims N` flags on `eval`/`benchmark`/`search`/`verify`.
### Training devices (GPU / DirectML)

Training and evaluation use `auto` device selection by default: CUDA (including ROCm PyTorch
builds), MPS, XPU, then DirectML, falling back to CPU. Override it per command with `--device
auto|cpu|cuda[:N]|mps|xpu|dml[:N]` on `eval`, `benchmark`, `search` and `verify`, set a default
with the `AUTOGAMER_DEVICE` environment variable, or inspect availability with
`autogamer devices`. Evaluation records include `training.device` (the resolved backend/device)
and the selected device spec in `config.device`; cache fingerprints include the device setting.

For an AMD Radeon GPU on Windows, `torch-directml` is the PyTorch path. Its published wheels
currently support CPython 3.8–3.12 and pin `torch==2.4.1`, so installing it into a Python 3.13/3.14
environment fails with “No matching distribution found for torch-directml”. Use a separate
Python 3.12 virtual environment for DirectML:

```powershell
py -3.12 -m venv .venv-dml
.\.venv-dml\Scripts\python.exe -m pip install -e ".[dev]" "torch==2.4.1" "torch-directml" "numpy<2"
.\.venv-dml\Scripts\autogamer.exe devices
.\.venv-dml\Scripts\autogamer.exe eval tic_tac_toe --device dml
.\.venv-dml\Scripts\autogamer.exe search --budget 10m --device dml --workers 1
```

On Unix replace the paths with `.venv-dml/bin/python` and `.venv-dml/bin/autogamer`. Once
`torch-directml` detects a device, `auto` selects it as `dml:0` (and DirectML runs use an
Adam update written with DML-native ops instead of PyTorch's CPU-fallback `lerp` path). On Linux,
ROCm PyTorch builds are detected through CUDA (`--device cuda`).

Measured on an AMD Radeon RX 5700 XT (Dec 2026, Windows 11, torch 2.4.1 + torch-directml
0.2.5.dev240914): DirectML works end-to-end (training, evaluation, parallel workers, checkpoint
export to the play page). For the default tiny profiles (32–48 channels) CPU is as fast or
faster, but with larger networks DirectML wins. Pure training-step timings (8×8 board, 15 input
channels, batch 256, one CPU thread; forward + backward + Adam):

| channels | params | CPU step | DML step | speed-up |
|---:|---:|---:|---:|---:|
| 32 | 19.9k | 39.1 ms | 13.6 ms | 2.9× |
| 64 | 66.4k | 94.6 ms | 12.9 ms | 7.3× |
| 96 | 139.6k | 170.3 ms | 12.2 ms | 14.0× |
| 128 | 239.4k | 269.0 ms | 13.2 ms | 20.4× |
| 192 | 518.8k | 507.2 ms | 13.4 ms | 37.8× |
| 256 | 904.7k | 860.9 ms | 18.8 ms | 45.8× |

End-to-end Q training includes CPU rollout/data generation, which puts a floor under the DML time:

| workload | params | CPU | DML | speed-up |
|---|---:|---:|---:|---:|
| `tic_tac_toe`, 8 rounds × 128 games × 24 updates, 48 ch | 35.5k | 4.55 s | 5.03 s | 0.90× |
| same, 96 ch | 131k | 7.30 s | 5.23 s | 1.40× |
| same, 128 ch | 228k | 10.34 s | 5.13 s | 2.02× |
| same, 192 ch | 502k | 18.69 s | 5.33 s | 3.51× |
| `simple_chess`, 4 rounds × 8 games × 12 updates, 64 ch | 66.4k | 7.44 s | 4.44 s | 1.68× |
| same, 128 ch | 239k | 13.85 s | 4.51 s | 3.07× |

So the crossover is roughly 90+ channels on small boards (~64 on 8×8 chess), and the maximum
end-to-end gain is bounded by the CPU game rollouts. Torch 2.4.1 CPU timings were measured with
`torch.set_num_threads(1)` like the evaluation workers. CPU remains the recommended default for
everyday search with the current 32/48-channel profiles; use `--device dml` with larger custom
networks, and one worker (`--workers 1`) to avoid several processes contending for one GPU. Saved
checkpoints always store CPU tensors, so they remain portable across devices and usable by the
play page export.

Model capacity can be overridden on `eval`, `benchmark`, `search` and `verify` with
`--channels`, `--emb`, `--hidden` and `--qk-dim` (each defaults to the profile value: 32/32/64/16
for proxy/full, 48/48/96/24 for `verify`). Overrides are recorded in the evaluation config and
saved checkpoints, and are part of the cache key. For example, a larger network that benefits
from DirectML:

```powershell
.\.venv-dml\Scripts\autogamer.exe eval tic_tac_toe --channels 128 --emb 128 --hidden 256 --qk-dim 64 --device dml
.\.venv-dml\Scripts\autogamer.exe search --budget 10m --channels 128 --emb 128 --hidden 256 --qk-dim 64 --device dml --workers 1
```

- **Trainer benchmark**: all search profiles still default to the fast no-search Q learner. In a
  seed-0 full comparison on five representative builtins (same profiles as `benchmark --fidelity
  full --include-pieces`), `alphazero` with 16 simulations was slower on every tested builtin and
  scored lower on `three_in_row_4x4` (0.46 vs 0.63), `connect_5x5` (0.62 vs 0.75 at 56s vs 11s),
  and `mini_go_7x7` (0.37 vs 0.52), while scoring higher on `tic_tac_toe` (0.60 vs 0.52 at 20s vs
  7s) and `simple_chess` (0.41 vs 0.27). The AlphaZero trainer is therefore available for
  experimentation/verification but is not the default; evaluation arenas currently use greedy raw
  policy logits rather than a search agent.
- Evaluation play is greedy argmax with randomized openings (0-2 plies) and alternating seats, so
  deterministic policies still produce varied games.
- Board features are own stones, opponent stones, blocked cells, empty cells and a constant seat
  plane (whether the player to move is X or O), so asymmetric rulesets are learnable by the same
  network architecture. Piece rulesets use `2P + 3` channels (one own/opponent plane per piece
  type, then blocked, empty and seat); the CNN input channel count is stored in the model config.
- The scalar input is extended with a 17-dimensional **rule-context vector** (mode, objective
  family one-hot, movement/capture/pie/check/asymmetry flags, complexity, blocked fraction). It is
  projected into the per-cell embedding and concatenated into the value head, so the same network
  can condition its policy/value on the game's rule structure (e.g. line vs royal vs Go vs
  expression objectives).

## Criteria

Each evaluation trains `seeds` independent models for `rounds` rounds and plays batched arena
matches. Elo ratings are fitted jointly from checkpoint-vs-random, vs-greedy, checkpoint-vs-previous,
and training-gap matches; the random anchor sits at Elo 0.

1. **Depth** (`weight 0.23`) — count how many rounds set a new best rating at least `depth_min_gain`
   (35) Elo above the previous best. With one seed this uses the mean curve; with multiple seeds a
   round only counts when the mean curve improves **and** at least half the seeds show a meaningful
   gain themselves (robust across seeds). Divide by `rounds - 1`. If the exact solver finishes the
   game, depth credit is multiplied by 0.25 (a solved small game is not deep).
2. **Skill sensitivity** (`0.15`) — pairs `(hi, lo)` with `lo = hi // 2` for `hi` at 1/2, 3/4 and
   the final round. Stronger-trained wins / games is scored against the 70–90% target band with
   linear falloff outside; draws count against the win rate and are reported separately. The
   score is shrunk by a small-sample reliability factor and reported with a 95% Wilson interval
   and per-pair breakdown.
3. **Balance** (`0.17`) — final checkpoints from different seeds play both seats; score is
   `1 - |X wins - O wins| / decisive games`, with a seat-rate confidence interval. A
   solver-proven forced win caps this at 0.25.
4. **Decisiveness** (`0.20`) — `1 - draw_rate` in strong-vs-strong play; halved if the solver proves
   perfect play is a draw.
5. **Tension** (`0.11`) — combines the learned value head's trace (games not already decided
   mid-game and value lead changes) with observed lead-change frequency, comeback rate and
   late-swing/early-decision rates from strong games.
6. **Diversity** (`0.14`) — fraction of legal first moves that are optimal according to the solver
   when solved, otherwise the fraction of first moves whose action score is within 0.1 of the best,
   blended with observed state-repetition diversity, opening diversity and initial decision
   margin.

**Search-based evaluation**: full and verified profiles now run a small batched MCTS pass
(`search_eval_sims=2`, `search_eval_games=2` for full; `4`/`4` for verify) and record
`descriptors.search_verification` (search skill, search-vs-raw lift, decision-change rate,
opening entropy and search value tension). A seventh **planning** criterion blends search
skill with search-vs-raw lift and contributes with `search_eval_weight` (default `0.05` after
Step-6 calibration; the criterion remains recorded for analysis). Proxy evaluation remains the
fast raw-policy screen. The `planning` criterion is part of the score whenever search evaluation
is enabled (including batch verification).

The recorded `score` is a **confidence-adjusted lower bound** (`confidence_z=1.0`,
`score_lcb=True`): depth is reduced by its standard error across seeds, skill uses a Wilson
lower bound on gap win rate, balance/decisiveness/tension/diversity are shrunk by sample
uncertainty, and planning uses lower bounds on search skill and lift. The raw weighted score
is stored as `score_point`; per-criterion point and lower values are in `criteria` and
`criteria_lower`. This prevents small-sample lucky spikes from being promoted as top games.
`interesting` is `score >= 0.56` (calibration v2; the unpenalized lower-bound weighted sum is
stored as `score_before_utilization`). Reduced-profile piece/Go full scores are reliability-shrunk
toward the neutral 0.5 anchor (`EvalConfig.family_reliability`, pieces/Go `0.80`, see calibration
docs) so noisy reduced-profile outputs sit on the same scale as classic games; proxy screens and
verified targets are never shrunk. Records store `calibration_version` and a `calibration`
block (weights, planning weight, threshold, family reliability) so old runs stay interpretable.
All thresholds and weights live in `EvalConfig` and can be changed.
The exact solver is skipped for piece and Go rulesets (recorded as “not supported”); diversity
falls back to the action-score opening measure and depth gets no solver discount.

### Calibration benchmark

`autogamer benchmark --fidelity full --include-pieces` on the 19 builtins (run in parallel on
the development laptop; scores move a little between runs because training is stochastic),
re-scored with calibration v2 (`interesting >= 0.56`):

| rank | score | depth | skill W | balance | dec | tension | div | ruleset |
|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | 0.627 | 7.0 | 0.73 | 0.75 | 1.00 | 0.75 | 0.34 | `directional_lines_5x5` — 5x5 4-in-row[h] asym X horizontal / O vertical |
| 2 | 0.604 | 5.0 | 0.70 | 0.95 | 1.00 | 0.75 | 0.34 | `tempo_4x4` — 4x4 3-in-row, temp mode, flip capture |
| 3 | 0.599 | 6.0 | 0.65 | 0.90 | 1.00 | 0.93 | 0.32 | `flip_4x4` — 4x4 3-in-row, flip capture |
| 4 | 0.587 | 5.0 | 0.87 | 0.60 | 1.00 | 0.86 | 0.28 | `hex_connect_5x5` — 5x5 hex connect |
| 5 | 0.580 | 3.0 | 0.74 | 0.80 | 1.00 | 0.67 | 0.33 | `hex_lines_4x4` — 4x4 hex 3-in-row |
| 6 | 0.522 | 4.0 | 0.64 | 0.75 | 1.00 | 0.88 | 0.29 | `four_in_row_5x5` |
| 7 | 0.502 | 3.0 | 0.77 | 0.95 | 0.47 | 0.68 | 0.92 | `tic_tac_toe` (solved draw) |
| 8 | 0.493 | 5.0 | 0.70 | 0.53 | 0.75 | 0.91 | 0.28 | `connect_5x5` |
| 9 | 0.474 | 2.0 | 0.71 | 0.55 | 1.00 | 0.41 | 0.28 | `unequal_lines_5x5` |
| 10 | 0.473 | 3.0 | 0.57 | 0.45 | 1.00 | 0.86 | 0.35 | `custodian_4x4` |
| 11 | 0.471 | 2.0 | 0.64 | 0.40 | 1.00 | 0.92 | 0.26 | `five_in_row_6x6` |
| 12 | 0.432 | 1.0 | 0.61 | 0.50 | 1.00 | 0.58 | 0.35 | `place_or_move_4x4` |
| 13 | 0.421 | 3.0 | 0.53 | 0.35 | 1.00 | 0.83 | 0.31 | `three_in_row_4x4` |
| 14 | 0.387 | 6.0 | 0.75 | 0.50 | 0.10 | 0.65 | 0.92 | `graph_connect_3x3` |
| 15 | 0.366 | 3.0 | 0.58 | 0.12 | 1.00 | 0.00 | 0.29 | `mini_go_7x7` (reduced Go profile, shrunk ×0.8) |
| 16 | 0.335 | 3.0 | 0.17 | 0.00 | 0.81 | 0.71 | 0.41 | `simple_chess` (reduced piece profile, shrunk ×0.8) |
| 17 | 0.326 | 3.0 | 0.38 | 0.58 | 0.78 | 0.71 | 0.30 | `checker_war_4x4` |
| 18 | 0.302 | 4.0 | 0.66 | 1.00 | 1.00 | 1.00 | 0.29 | `race_5x5` |
| 19 | 0.129 | 3.0 | 0.42 | 0.06 | 0.41 | 0.42 | 0.33 | `misere_tic_tac_toe` (solved draw) |

The top five are exactly the high-ceiling anchors (directional asymmetric, tempo, flip capture,
hex connect, hex lines); tic-tac-toe and the lower-ceiling games stay below the 0.56 interesting
threshold. The calibration fit and held-out metrics are in
[`docs/calibration-step6.md`](docs/calibration-step6.md). These are heuristic scores, not ground
truth; `autogamer benchmark --out DIR` writes both JSON and a Markdown table so the criteria can
be recalibrated if the learner changes.

## Search loop

- **Program-only representation**: search, lineage, archive, deduplication, cache keys, worker
  payloads, store schema (`programs`/`evaluations.program_hash`/`ratings.program_hash`) and
  candidate identity use the canonical rule program (`program_hash`). Evaluation records store
  `program`/`program_hash` and a program summary only (no `ruleset` field). Legacy run databases
  are rejected by the new store with a migration hint; `migrate-run` converts them into new
  program-native runs.
- **Program-native mutation**: the loop mutates canonical programs via
  `propose_program_mutation` and `program_ops`, covering board resize/blocked/max-turns, classic
  modes/objectives/k/directions/placement/movement/capture/pie/asymmetry, piece objectives/move
  patterns/sets/layouts, Go objectives/komi/ko/suicide/passes, check toggle, family conversion,
  objective-expression AST mutations, scoring expressions, and direct capture trigger/effect edits.
  Every proposal is validated structurally and by the program-native engine (no round-trip
  requirement); program hashes and trigger/primitive module signatures feed archive bins.
- **Proxy** evaluation (default 8 rounds, 1 seed, 14–20 arena games, 5k solver cap) screens
  fresh mutations; **full** evaluation (classic 16 rounds, 2 seeds, 28–40 arena games, 20k
  solver cap; piece/Go 12 rounds, 2 seeds, 12–16 games) runs for seed builtins and promoted
  candidates and includes the light MCTS planning pass. Full/confirmation seeds are held out
  from the proxy seeds in CLI search (`seed+1000`); proxy/full scores use confidence LCBs.
- **Diversity and dedup pressure**: promotions prefer proxies from
  under-represented behavior bins (`bin_novelty_bonus=0.06`), final best/auto-verify
  selection applies a duplicate-bin penalty (`top_duplicate_penalty=0.04`), Go/piece
  symmetry-equivalent candidates share a dedup key (authored program hashes/goldens
  stay unchanged), and topology exploration gets a boost when hex/graph programs are
  below `target_non_square_share` (0.20, boost 2.0). Graph resize remaps nodes/edges
  instead of being rejected; audit reports topology counts and duplicate top-10 bins.
- **Cohort racing (successive halving)**: by default (`cohort_promotion=True`,
  `promote_batch=4`) proxies accumulate in cohorts and only the cohort's best LCB candidate
  advances to full evaluation (disable with `--no-cohort-promotion` for the old immediate
  `>= promote_threshold` promotion).
- **In-loop held-out confirmation**: CLI search enables `confirm_in_loop` by default
  (`--no-confirm-in-loop` disables; `--confirm-threshold`, default 0.62, and
  `--confirm-archive-top`, default 5, tune the trigger). A valid full result that is
  high-scoring or would enter the top archive is re-evaluated with the larger held-out
  `verify_config` (`confirm_config`, seed offset `+2000`) before entering the archive or
  becoming a parent. Pending/failed/unconfirmed records are never parent-eligible; the
  confirmed score drives archive incumbents, parent selection, operator rewards and final
  ranking, with lower confirmed scores demoting and failed confirmations evicting
  incumbents. After the search loop, the top `--verify-top N` (CLI default 1) full candidates
  across all families, plus top special finalists if `--verify-special > 0`, are
  re-evaluated with `verify_config` using independent held-out seeds as a final reporting
  pass; verified records and deltas are stored/reported.
- **Parallel workers**: `--workers N` (CLI default: up to 4 CPU cores) evaluates proxy and full
  candidates concurrently in a process pool; the main process owns the archive, run store and cache.
  With `--workers 1` jobs run inline.
- **Shared cache**: enabled by default for the CLI at
  `~/.cache/autogamer/evaluations.sqlite` (override with `--cache PATH` or
  `AUTOGAMER_CACHE_DIR`; disable with `--no-cache`). Entries are keyed by evaluation-config
  fingerprint + ruleset hash + fidelity, so identical configurations are reused across runs,
  resumes and repeated `verify` calls. Cached full/verified evaluations also restore their saved
  model files; runtime errors are not cached.
- **Diverse archive**: one incumbent per descriptor bin combining structural family (board-size
  bucket, objective, mode, capture, initial, misère, pie, symmetric/asymmetric) with behavioural
  buckets (strong-play length short/medium/long, draw rate low/mid/high) plus finer observed-play
  buckets: live/dead rule modules, tension, state-repetition richness, rule complexity, branching,
  action mix, capture intensity, comeback swing, search-verification bucket and mechanic events.
  Evaluation records also carry a compact `descriptors.behavior` profile (length quantiles,
  branching, action mix, outcome rates, tension, liveness, mechanics and search metrics) used to
  build continuous behavior vectors for novelty distance. All bin incumbents are eligible as
  parents, not only the global top list.
- **Pareto front**: the archive also tracks the non-dominated set over all six criteria so
  different trade-offs (e.g. deep-but-drawn vs shallow-but-tense) remain parent candidates.
- **Novelty and recombination**: `--novelty-prob` (default 0.10) selects a parent with probability
  proportional to its mean distance to the k nearest previously observed behavior vectors;
  `--novelty-weight` adds a novelty bonus to exploit scores; `--crossover-prob` (default 0.05)
  attempts either derived-module recombination across lineages or same-family base-field
  recombination before falling back to mutation.
- **Coverage-aware search**: `--coverage-prob` (default 0.10) selects parents carrying rare
  mechanics/features relative to the run's observed feature counts. Each run result includes a
  `coverage` summary with feature counts, core feature coverage, and missing core features;
  module mutation/crossover probabilities are tunable with `--module-mutation-prob` and
  `--module-crossover-prob`.
- **Parent selection**: with probability `exploration_prob` (0.3) pick a bin incumbent weighted by
  bin novelty (`1/sqrt(1 + existing evaluations in that bin)`); with probability `refine_prob`
  (0.15) pick from the Pareto front / archive top and apply a **single-operator local refinement**;
  with probability `pareto_fraction` (0.2) sample uniformly from the Pareto front; otherwise
  softmax over score (plus optional novelty bonus) with temperature 0.12. Random restarts remain
  possible (`restart_prob` 0.12).
- **Island-style populations**: `--islands N` (default 1) partitions archives, parent selection
  and operator weights into semi-isolated islands. Evaluations are load-balanced across islands;
  periodic migration (`--migration-interval` seconds or `--migration-every` candidates) copies
  elite/novel programs to a neighboring island (ring or random) without duplicating evaluations.
  Island assignments and migrations are persisted in lineage/meta and restored on resume.
- **Adaptive operator allocation**: by default (`operator_allocation="bandit"`) each island
  tracks per-operator attempts, valid rate, full/confirmed yield, score sums and Beta-posterior
  success/failure pseudo-counts over proxy/full/confirmed outcomes; proposals use Thompson
  sampling from those posteriors instead of saturating multiplicative weights. Confirmed
  (held-out verified) outcomes receive `operator_confirm_weight` (2.0), invalid outcomes
  `operator_invalid_weight` (0.5), and the Beta prior is `operator_bandit_prior` (1.0). The
  legacy bounded multiplicative mode (`operator_allocation="multiplicative"`) remains available
  with its cap/floor controls; a fraction `uniform_explore_prob` (0.10) of proposals samples
  operators with uniform base weights. Operator stats and posterior weights are persisted in
  run metadata and reused on resume (disable adaptation with `adapt_operators=False`). A
  fraction `frontier_operator_boost` (2.0) boosts mutation operators whose mechanics/features
  (`reserve`, `chain_capture`, `regions`, `topology:graph`, promotion/displacement/resources)
  are under-represented; reserve/drop, chain-capture and regions operators now clear/normalize
  conflicting fields and fill prerequisites so they are reachable from most compatible
  rulesets, and random restarts occasionally apply frontier variants. Candidates rejected by a
  cheap viability pre-check (already terminal, no legal actions, or immediate first-player win)
  are skipped before proxy evaluation (`rules/search_mutate.py:program_quick_viable`). The share
  of evaluated candidates from the reduced-profile `pieces`/`go` families is capped by
  `max_special_share` (default 0.30; CLI `--max-special-share`, negative disables) so classic
  search is not crowded out. After a CLI search, `--verify-special N` (default 1) auto-verifies
  the top N piece/Go full results scoring at least `--verify-special-threshold` (default 0.45)
  with `verify_config`, storing verified records and reporting full→verified deltas.
- **Complexity budget**: candidates whose rule-complexity score exceeds `max_complexity_score`
  (default 12) are skipped during proposal, keeping evolved expression objectives compact.
- **Mutations cover every family and family conversion**: common operators resize (classic up to
  6×6, piece/Go up to 8×8), change blockers/max turns, and convert between classic, Go and piece
  families. Classic operators change mode/objective/k/directions/misère/placement/movement/capture/
  initial/pie/group adjacency and per-player asymmetric rules. Go operators change objective
  (`area`/`line`/`group`/`majority`), komi, ko rule, suicide, consecutive passes, board and move
  limit. Piece operators add/remove/tweak piece types and move patterns (leaper offsets, slider
  rays, ranges, `any`/`empty`/`capture` modes, relative directions, royal flags), add/remove/move/
  retype starting pieces, and change piece objectives (`royal`/`line`/`group`/`majority`). Generated
  piece layouts are checked to avoid immediate first-move wins before being proposed. Classic
  (and piece) operators also add/convert `win_type=expr` objective expressions and mutate their
  AST subtrees (primitive swaps, `k`/direction changes, and/or composition, threshold tweaks);
  dedicated goal-cell/mode operators, richer 2–4 phase schedule/objective/trigger operators, and
  macro operators that combine several compatible mechanics in one jump. Module-level expression
  mutation (`program_mutate.mutate_program`) is wired into the live mutation path, and crossover
  can exchange derived modules (objectives/triggers/scoring/legality) across lineages as well as
  base fields within a family.
- Candidates are canonicalized and deduplicated. Search selects calibrated `piece_config`/
  `go_config` profiles for converted candidates (configurable via `piece_proxy_config`,
  `piece_full_config`, `go_proxy_config`, `go_full_config`; CLI sets calibrated defaults,
  programmatic `SearchConfig` falls back to the generic profiles when unset). Cache keys are
  computed per candidate evaluation config, and full-evaluation duration estimates are tracked per
  family.
- A batch of proxy candidates is promoted when the best reaches `promote_threshold` (0.5) or after
  five candidates since the last full evaluation; time remaining is checked against measured full
  evaluation time before promoting.
- Full evaluations save up to four strong-play sample games and the final model of each seed.

### Search audit

`autogamer audit <run_dir> [--json] [--out FILE]` summarises a run from its store and lineage:
evaluation funnel and invalid reasons, full/proxy score statistics and proxy/full correlation,
criteria means, top games, feature coverage and missing core features, family/archive diversity,
lineage depth/islands/migrations, per-operator attempts, validity, full yield and scores plus
operator bandit posteriors (valid rate, full/confirmed yield, uncertainty) or legacy weight
saturation, attempt entropy, and auto-verified special-family finalists. The 5-minute pilot matrix is in
[`docs/audit-pilot.md`](docs/audit-pilot.md); the 2-hour before/after audit and the improvements
it motivated are in [`docs/audit-long.md`](docs/audit-long.md); the controlled LCB/search-eval/racing
A/B is in [`docs/reliable-search-ab.md`](docs/reliable-search-ab.md); the follow-up
dedup/diversity/topology A/B is in [`docs/diversity-step4-ab.md`](docs/diversity-step4-ab.md);
the tempo + frontier-seeding A/B is in [`docs/frontier-step5-ab.md`](docs/frontier-step5-ab.md);
in-loop confirmation and scoring recalibration are in
[`docs/calibration-step6.md`](docs/calibration-step6.md); confirm-outcome bandit allocation and
frontier-coverage changes are in [`docs/bandit-frontier.md`](docs/bandit-frontier.md).

### Human playtest feedback

Play pages include a rating panel saved in `localStorage` and exported as JSON. Bring ratings into
a run with `autogamer rate <run_dir> --import rating.json` (or rate directly with
`autogamer rate <run_dir> <hash> --enjoyment 1..5 [--would-play-again] [--fairness
balanced|first|second] [--verdict just_right|too_random|too_solved|too_complex] [--comment ...]`).
`rate` can also `--export FILE`; ratings are stored in the run's SQLite `ratings` table and shown
in `show` as a `human` column and per-hash summary. `autogamer calibrate <run_dir>` fits
non-negative criteria weights to average human enjoyment using ridge regression (with
correlations and in-sample error) and stores the result in run metadata as `calibrated_weights`.

### Finalist verification

`autogamer verify <run_dir> [--top 5] [--workers N] [--cache PATH]` re-evaluates the run's top full
results with a deeper, larger-model pass (`verify_config`): 24 rounds, 3 seeds, 32–56 arena games,
a 50k solver-state cap and a 48-channel / 48-embedding network instead of 32. Verified records are
stored with fidelity `verified` and annotated with the original full score/rank, new verified
score/rank and delta; run metadata stores whether the tested ordering and top result hold. `show`
marks verified rows with `✓` and prints a comparison table plus ranking summary; `report` adds
`✓ Verified` chips, deeper-check facts and a ranking-holds panel. Verification uses the same
parallel worker and shared-cache machinery as search.

### Run artifacts

```
runs/<name>/
  state.sqlite                 programs, evaluations (by program_hash; proxy/full/verified), lineage, ratings, meta
  models/<hash>_s<seed>.pt     final models of full evaluations
  models/verified/<hash>_s*.pt final models of verification runs
  report.html, play-<hash>.html generated pages (when requested)
```

`show` reads the SQLite archive (including verified finalists and ranking comparison); `replay`
steps through saved sample games with board diagrams; `report` writes a self-contained HTML
leaderboard (default `<run_dir>/report.html`) with the top 10 full evaluations, a criteria guide
explaining each score, per-criterion bars, expandable details, learning-curve charts, lineage and
verification info; `play` writes a standalone playable page for any evaluated ruleset. Reports from
`eval`/`benchmark` are plain JSON.

## CLI

```
autogamer list-builtins
autogamer devices [DEVICE]
autogamer audit <run_dir> [--json] [--out FILE]
autogamer validate <program-or-builtin> [--playouts 16] [--program]
autogamer eval <program-or-builtin> [--fidelity full|proxy] [--rounds R] [--seeds S] [--games G]
                       [--trainer q|alphazero] [--search-sims N]
                       [--eval-search-sims N] [--search-eval-games G]
                       [--device auto|cpu|cuda[:N]|mps|xpu|dml[:N]]
                       [--channels C] [--emb E] [--hidden H] [--qk-dim Q]
                       [--out DIR] [--json] [--verbose]
autogamer benchmark [--fidelity full|proxy] [--out DIR] [--include-pieces]
                    [--device auto|cpu|cuda[:N]|mps|xpu|dml[:N]]
                    [--channels C] [--emb E] [--hidden H] [--qk-dim Q]
                    [--trainer q|alphazero] [--search-sims N]
                    [--eval-search-sims N] [--search-eval-games G]
autogamer search [--budget 5m] [--out DIR] [--seed 0] [--top 10]
                [--promote-threshold X] [--max-candidates N] [--builtins a,b]
                [--workers N] [--cache PATH] [--no-cache]
                [--trainer q|alphazero] [--search-sims N]
                [--eval-search-sims N] [--search-eval-games G]
                [--novelty-prob P] [--novelty-weight W] [--crossover-prob P]
                [--coverage-prob P] [--module-mutation-prob P] [--module-crossover-prob P]
                [--islands N] [--migration-interval S] [--migration-every K]
                [--migration-count N] [--migration-mode ring|random]
                [--island-selection least_recent|uniform]
                [--device auto|cpu|cuda[:N]|mps|xpu|dml[:N]]
                [--channels C] [--emb E] [--hidden H] [--qk-dim Q]
                [--max-special-share F] [--verify-special N] [--verify-special-threshold X]
                [--verify-top N] [--verify-top-threshold X] [--promote-batch K]
                [--no-cohort-promotion]
autogamer verify <run_dir> [--top 5] [--workers N] [--cache PATH] [--no-cache]
                [--rounds R] [--seeds S] [--games G] [--seed 0]
                [--trainer q|alphazero] [--search-sims N]
                [--eval-search-sims N] [--search-eval-games G]
                [--device auto|cpu|cuda[:N]|mps|xpu|dml[:N]]
                [--channels C] [--emb E] [--hidden H] [--qk-dim Q]
autogamer show <run_dir> [--top 20] [--fidelity full|proxy|verified|any] [--hash HASH] [--all]
autogamer report <run_dir> [--out FILE] [--top 10] [--open]
autogamer play <run_dir> <hash> [--out FILE] [--model CKPT] [--seed N] [--no-model] [--open]
autogamer replay <run_dir> <hash> [--index 0] [--moves-only]
autogamer rate <run_dir> [<hash>] [--enjoyment 1..5] [--would-play-again]
                [--fairness balanced|first|second] [--verdict ...] [--comment TEXT]
                [--import FILE] [--export FILE]
autogamer calibrate <run_dir> [--alpha 1.0]
autogamer import-ruleset <old-ruleset.json> [--out program.json]
autogamer migrate-run <old-run-dir> --out <new-run-dir>
```

## Tests

```bash
.venv/bin/pytest
```

The suite covers program-language builders/canonicalization/validation/mutation, one-way legacy
import and old-run migration, isolation of `autogamer.legacy` from runtime imports, golden
program traces, engine rules (known tic-tac-toe counts, asymmetric goals/capture/movement/
misère, pie rule, repetition, piece movement/captures, capturable royals, no-moves loss and
move-limit draws on 8×8 `simple_chess`, Go liberty captures, suicide, simple/superko ko, passes,
area scoring/komi and move-limit scoring on 7×7 `mini_go_7x7`), the learner improving on
tic-tac-toe and running on piece/Go rulesets, PUCT MCTS tactical/backup checks, AlphaZero
training reproducibility and CLI trainer selection, solver/ratings/metrics, parallel workers, shared
cache reuse, verification/ranking reporting, HTML report generation, generic play-page generation
(including piece and Go rules text/rulesets), tiny end-to-end search/evaluation with resume,
`show`, and `replay`, plus mutation coverage across classic/Go/piece families, family conversions,
combined piece/Go objectives and family-specific search profiles, bounded expression ASTs and
bytecode VM, program-native engine execution, golden program traces, program-native mutations,
piece check/royal-safety rules, program-only search records/lineage, program-native
capture-trigger/scoring mutations, curve/movement/promotion/goal-zone/territory/action-point/
cooldown/phase mechanics with JS parity, fine-grained goal/phase/macro mutation, module mutation
and module crossover, rule-space coverage reports, island populations and migration,
search-assisted verification and rule-context learner features. The embedded JS engine is
cross-checked against Python on random games for piece, Go and combined-objective rulesets,
expression objectives, check mode and mutated program modules. Play-page trained-model tests check
checkpoint export, run-model auto-detection/CLI flags, and Python↔JavaScript parity of features,
policy logits, values and greedy action choices across classic, Go, piece, resource, action-point
and phased programs. Device-selection tests cover backend ordering, DirectML resolution/names
(with a stub backend), CPU training checkpoints, device metadata in evaluation records, cache
fingerprints, CLI validation, and model-capacity CLI overrides reaching saved checkpoints. The embedded JavaScript engine
was also cross-checked against the Python engine on random games across 26 rulesets (4,193 state
transitions) and the page UI was exercised with a DOM stub.

## Current limits / next steps

- Evaluations are relative to the learner; finalists can be checked with `verify` at a larger
  model capacity, but a game that is deep beyond both capacities can still look shallow.
- No chance elements or arbitrary graph/hex boards yet (the grammar is modular so these fit as new
  fields/modules). Connection uses orthogonal adjacency on a square grid and fixed player edges
  (X top-bottom, O left-right).
- Piece check/royal-safety mode (`royal_check`) is implemented. Territory/region scoring,
  action points, push/swap displacement, piece cooldown/limited uses and phased objectives are
  available; a distinct per-turn place-then-move tempo mode and arbitrary general-purpose trigger
  scripting beyond the supported engine trigger vocabulary are still future work. Program-native
  capture effects, Go trigger parameters, check, objectives, scoring and expressions are edited
  directly and executed from the program.
- Human ratings are pooled by ruleset hash with a simple per-browser panel; criterion calibration
  is a linear ridge fit and has no active-learning loop for choosing which rulesets to play next.
- Piece rulesets support capturable royals, optional check/royal-safety legality, promotion,
  goal-zone/territory objectives, push/swap displacement, cooldowns and limited uses; they do not
  model castling or en passant. Piece definitions, mechanics and layouts are mutated by search,
  but there is no dedicated search profile tuning beyond the reduced `piece_config`.
- Goal-zone objectives (`win_type="goal"`) support `all` / `any` / `at_least` control of explicit
  goal cells for classic and piece programs; they are not currently allowed in Go mode, and
  action points and phased objectives are restricted to classic/piece modes.
- Go mode supports area/line/group/majority objectives with simple/superko/no ko, optional suicide,
  pass + consecutive pass ending and a move-limit score fallback; it does not model dead-stone
  removal, Japanese territory scoring/seki, handicap placement, or 9×9/19×19 search, and Go pass
  timing is not yet conditioned on board state beyond the shared network features.
- Search parallelises across candidate evaluations on one machine; island populations are
  process-shared on one machine, with no distributed search across hosts yet.
- The generic play page supports classic, piece and Go rulesets with a small heuristic bot and an
  embedded trained policy (exported from a saved checkpoint and run in pure JavaScript with PyTorch
  feature parity); the trained opponent plays greedy raw policy logits like the evaluation arena,
  without MCTS search.
- The default search profiles still use the no-search Q learner. The optional AlphaZero-style
  PUCT trainer is selectable via `--trainer alphazero`, but in local benchmarks it was slower and
  not yet better across most builtins; evaluation arenas and the play page’s trained opponent play
  greedy raw policy logits rather than using a search agent.
