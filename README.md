# autogamer

An application for exploring a solution space of simple board-game rulesets in the vein of
tic-tac-toe. Each candidate ruleset is trained from scratch with a small no-search self-play
network, then scored on criteria meant to capture what makes a game interesting for humans.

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
.venv/bin/autogamer search --budget 5m --out runs/demo
.venv/bin/autogamer show runs/demo --top 10
.venv/bin/autogamer report runs/demo --open
.venv/bin/autogamer replay runs/demo <ruleset-hash>
```

`autogamer eval` accepts a builtin name or a path to a ruleset JSON file. `search` is resumable:
running it again with the same `--out` reuses cached evaluations and adds the new budget.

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

## Ruleset grammar

A ruleset is a JSON-serializable record. Malformed or degenerate rulesets are rejected by cheap
structural checks and random-playout filters before any training happens.

| Field | Values | Meaning |
|---|---|---|
| `width`, `height` | 3..6, at most 36 cells | rectangular board; cells indexed row-major |
| `blocked` | tuple of cell indices | permanently blocked cells |
| `win_type` | `line`, `group`, `majority` | k-in-a-row, connected component of size k, or most stones |
| `k` | >= 3 | line/group size (0 for majority) |
| `directions` | `h`, `v`, `d1`, `d2` | line directions |
| `group_diagonal` | bool | 8-connected groups instead of 4-connected |
| `misere` | bool | completing the objective loses; for majority, fewer stones wins |
| `placement` | `any`, `adjacent_own`, `adjacent_stones`, `gravity` | where a placed stone may go |
| `movement` | `step`, `king`, `slide`, `queen`, `any` | how stones may move |
| `capture` | `replacement`, `custodian`, `flip` | landing/placing on an enemy replaces it; bracketing removes or flips enemies |
| `mode` | `place`, `move`, `both`, `place_then_move` | action repertoire; `place_then_move` places while possible, then moves |
| `initial` | `none`, `corners`, `checker` | optional starting stones |
| `pie_rule` | bool | second player may swap sides after the first placement |
| `max_turns` | between N and 4N plies | hard ply bound |

Termination: an immediate win condition, a full board, threefold repetition (draw), `max_turns`
(draw), or no legal move (that player loses, unless a pure-placement board filled up, which is a
draw). Action ids are global per board size: `0..N-1` place, `N..N+N*N-1` move `src -> dst`, and
`N+N*N` pie-rule swap. Rulesets are canonicalized under all eight board symmetries so duplicates
collapse to one hash.

Builtins (used as calibration anchors and search seeds): `tic_tac_toe`, `misere_tic_tac_toe`,
`three_in_row_4x4`, `four_in_row_5x5`, `five_in_row_6x6`, `custodian_4x4`, `flip_4x4`,
`place_or_move_4x4`, `race_5x5`, `checker_war_4x4`.

## Learner

A small actor-critic-shaped conv network over the board cells with shared per-cell embeddings and
place / move / swap action scores. No search is used.

- A **round** collects a fixed number of games with an epsilon-greedy current network facing
  itself, a random opponent, or an older checkpoint (60/20/20), alternated seats, then runs a fixed
  number of gradient updates and saves a checkpoint.
- Default targets are Monte-Carlo outcomes for the chosen action (stable and simple on tiny games);
  minimax Q-learning with bootstrapped backups is available via `TrainingConfig(bootstrap=True)`.
  An auxiliary value head is trained on the eventual outcome and used only for the tension metric.
- Evaluation play is greedy argmax with randomized openings (0-2 plies) and alternating seats, so
  deterministic policies still produce varied games.

## Criteria

Each evaluation trains `seeds` independent models for `rounds` rounds and plays batched arena
matches. Elo ratings are fitted jointly from checkpoint-vs-random, vs-greedy, checkpoint-vs-previous,
and training-gap matches; the random anchor sits at Elo 0.

1. **Depth** (`weight 0.35`) — count how many rounds set a new best rating at least `depth_min_gain`
   (35) Elo above the previous best, averaged across seeds; divide by `rounds - 1`. If the exact
   solver finishes the game, depth credit is multiplied by 0.25 (a solved small game is not deep).
2. **Skill sensitivity** (`0.30`) — pairs `(hi, lo)` with `lo = hi // 2` for `hi` at 1/2, 3/4 and
   the final round. Stronger-trained wins / games is scored against the 70–90% target band with
   linear falloff outside; draws count against the win rate and are reported separately.
3. **Balance** (`0.15`) — final checkpoints from different seeds play both seats; score is
   `1 - |X wins - O wins| / decisive games`. A solver-proven forced win caps this at 0.25.
4. **Decisiveness** (`0.10`) — `1 - draw_rate` in strong-vs-strong play; halved if the solver proves
   perfect play is a draw.
5. **Tension** (`0.05`) — from the learned value head's trace in strong games: games not already
   decided mid-game and value lead changes.
6. **Diversity** (`0.05`) — fraction of legal first moves that are optimal according to the solver
   when solved, otherwise the fraction of first moves whose Q-value is within 0.1 of the best.

The ruleset score is the weighted sum; `interesting` is `score >= 0.58`. All thresholds and
weights live in `EvalConfig` and can be changed.

### Calibration benchmark

`autogamer benchmark --fidelity full` on the builtins (about two minutes on the development laptop):

| rank | score | depth | skill W | balance | dec | tension | div | ruleset |
|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | 0.737 | 6.0 | 0.79 | 0.95 | 1.00 | 1.00 | 0.08 | 6x6 5-in-row |
| 2 | 0.668 | 4.5 | 0.77 | 0.80 | 1.00 | 0.82 | 0.04 | 5x5 4-in-row |
| 3 | 0.665 | 5.0 | 0.72 | 0.80 | 1.00 | 0.53 | 0.04 | 5x5 4-in-row, place-then-move king |
| 4 | 0.638 | 4.5 | 0.64 | 0.97 | 0.97 | 0.86 | 0.12 | 4x4 3-in-row, custodial capture |
| 5 | 0.634 | 4.0 | 0.81 | 0.60 | 1.00 | 0.96 | 0.06 | 4x4 place-or-move step, custodial |
| 6 | 0.634 | 5.5 | 0.61 | 1.00 | 1.00 | 0.76 | 0.06 | 4x4 3-in-row, flip capture |
| 7 | 0.502 | 4.5 | 0.72 | 0.32 | 0.46 | 0.61 | 1.00 | tic-tac-toe (solved draw) |
| 8 | 0.463 | 2.0 | 0.57 | 0.65 | 1.00 | 0.86 | 0.06 | 4x4 3-in-row |
| 9 | 0.319 | 5.5 | 0.57 | 0.29 | 0.42 | 0.55 | 0.11 | misère tic-tac-toe (solved draw) |
| 10 | 0.266 | 3.0 | 0.23 | 0.58 | 0.60 | 0.92 | 0.04 | checkerboard movement/replacement |

Tic-tac-toe lands below the interesting threshold (solved, draw-dominated), the larger
k-in-a-row placement games score highest, and the replacement-movement game scores low because
training barely converts into wins. These are heuristic scores, not ground truth; the benchmark
command exists so the criteria can be recalibrated if the learner changes.

## Search loop

- **Proxy** evaluation (default 8 rounds, 1 seed, 14–20 arena games, 5k solver cap, ~1–3 s) screens
  fresh mutations; **full** evaluation (16 rounds, 2 seeds, 28–40 arena games, 20k solver cap,
  ~8–20 s) runs for seed builtins and promoted candidates.
- Parents are sampled from a quality-diversity archive (one incumbent per coarse descriptor bin:
  board-size bucket, objective, mode, capture, initial, misère, pie; softmax over score with
  temperature 0.12), with occasional random restarts.
- Mutations change 1–3 fields (board size, k, directions, objective, placement, movement, capture,
  mode, initial, pie, blockers, max turns, group adjacency) and are canonicalized and deduplicated.
- A batch of proxy candidates is promoted when the best reaches `promote_threshold` (0.5) or after
  five candidates since the last full evaluation; time remaining is checked against measured full
  evaluation time before promoting.
- Full evaluations save up to four strong-play sample games and the final model of each seed.

### Run artifacts

```
runs/<name>/
  state.sqlite            rulesets, evaluations (cached by hash+fidelity), lineage, meta
  models/<hash>_s<seed>.pt final models with model_config + ruleset
```

`show` reads the SQLite archive; `replay` steps through saved sample games with board diagrams;
`report` writes a self-contained HTML leaderboard (default `<run_dir>/report.html`) with the top 10
full evaluations, a criteria guide explaining each score, per-criterion bars, expandable details,
learning-curve charts and lineage. Reports from `eval`/`benchmark` are plain JSON.

## CLI

```
autogamer list-builtins
autogamer validate <ruleset> [--playouts 16]
autogamer eval <ruleset> [--fidelity full|proxy] [--rounds R] [--seeds S] [--games G]
                       [--out DIR] [--json] [--verbose]
autogamer benchmark [--fidelity full|proxy] [--out DIR]
autogamer search [--budget 5m] [--out DIR] [--seed 0] [--top 10]
                [--promote-threshold X] [--max-candidates N] [--builtins a,b]
autogamer show <run_dir> [--top 20] [--fidelity full|proxy|any] [--hash HASH] [--all]
autogamer report <run_dir> [--out FILE] [--top 10] [--open]
autogamer replay <run_dir> <hash> [--index 0] [--moves-only]
```

## Tests

```bash
.venv/bin/pytest
```

The suite covers ruleset canonicalization/mutation, engine rules (including the known 255,168
tic-tac-toe games and 5,478 states), the learner improving on tic-tac-toe, solver/ratings/metrics,
and a tiny end-to-end search with resume, `show`, and `replay`.

## Current limits / next steps

- Evaluations are relative to one fixed learner and capacity; a deeper game can look shallow if the
  learner cannot exploit it yet. Finalists could be re-checked at a second capacity or with the
  optional bootstrapped learner.
- No chance elements, asymmetric goals, or arbitrary graph boards yet (the grammar is modular so
  these fit as new fields/modules).
- Search runs in one process; parallel workers over candidates are not implemented yet.
- AlphaZero-style lookahead search is deliberately deferred; the arena/agent interfaces are kept
  separate from the learner so a search agent can be added later.
