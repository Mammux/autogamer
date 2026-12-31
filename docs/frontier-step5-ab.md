# Step 5 A/B — per-turn tempo and frontier seeding

Controlled 12-minute A/B (same seed 1, 4 workers each, separate cold caches,
concurrent, new LCB/search-eval/racing/diversity defaults). Top-3 full results
were verified after each run with the same held-out `verify_config`.

- **prev5**: old 13 classic builtin seeds only, no frontier seeds.
- **step5**: default seeded frontier — new builtins `tempo_4x4`,
  `hex_lines_4x4`, `hex_connect_5x5`, `graph_connect_3x3`, plus `simple_chess`
  and `mini_go_7x7` added via `frontier_builtins`.

## New mechanic: per-turn tempo

`setup.mode="tempo"` implements a true per-turn two-step tempo (distinct from
phase-based `place_then_move`): each turn starts with a placement step; after
placing, if the mover has any legal movement action they must move a stone on
the same turn (state `tempo_stage=1`), otherwise the turn passes; if no legal
placement exists the turn starts directly with movement. Placement or movement
that completes an objective wins immediately. Position keys include the tempo
stage; the learner receives a tempo-stage scalar feature; engine/JS/play-page/
feature parity and mutations all support the mode (pie, action points and phases
are disallowed with tempo). All new builtins validate and run full proxy evals.

## Results

| metric | prev5 | step5 | change |
|---|---:|---:|---:|
| proxies evaluated | 210 | 240 | **+14%** |
| full evaluations | 49 | 55 | +12% |
| unique programs | 209 | 237 | **+13%** |
| archive bins | 45 | 49 | +9% |
| full LCB mean / max | .409 / .606 | **.430 / .621** | +.021 / +.015 |
| full point mean / max | .543 / .760 | **.561 / .811** | +.018 / +.051 |
| core coverage / distinct features | 44/45 / 65 | **45/45 / 70** | +1 / +5 |
| families classic / go / pieces | 165 / 23 / 21 | 195 / 23 / 19 | classic up |
| topologies square / hex / graph | 194 / 7 / 8 | 165 / **60** / **12** | frontier shift |
| top full score | .606 | **.621** (hex territory misère) | +.015 |
| top verified score | .623 | .616 (hex territory misère) | ≈ equal, new frontier top |
| top verified delta | +.089 | **−.005** | best game far more stable |
| top-2 verified deltas | +.089 / −.034 | **−.005 / −.010** | frontier finals confirmed |
| top-3 verified mean | .537 | .495 | third candidate dropped on verify |
| raw top-10 duplicate bins | 0 | 1 | short-run variance |

## Interpretation

- **Frontier mechanics are now seeded and discovered:** hex programs jumped 7→60,
  graph 8→12, and the top full and top verified result is a hex territory-misère
  game (`full .621 → verified .616`, delta −.005). The second verified frontier
  candidate (expression-goal) also confirmed tightly (`full .578 → verified .568`).
- **Search breadth and quality improved modestly:** +14% proxies, +13% unique
  programs, full score mean and max both up, distinct features 65→70 and complete
  45/45 coverage.
- **Caveat:** top-3 verified mean was lower because the third prev/step candidate
  (gravity-flip pie) collapsed from .593 to .302 on verification; top-1 was
  essentially tied (.623 vs .616) but the step5 top is a genuinely new frontier
  game with a much smaller confirmation gap.
- New builtins all pass structural + playout validation and JS parity tests;
  the new tempo mode is reachable by mutation (`CLASSIC_MODES`) and seeded.
