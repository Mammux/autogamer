# Confirm-outcome operator bandit and frontier coverage

Follow-up to the `runs/dml-progress` 8h audit: adaptive operator weights had saturated at
the multiplicative cap (15/29 operators at 3.0) and frontier mechanics (reserve, chain
capture, regions, graph paths/movement/capture, piece/Go objectives, resources) were barely
reached by mutation even though coverage was complete.

## 1. Confirm-outcome bandit operator allocation

`autogamer/search/loop.py` now defaults to `operator_allocation="bandit"`:

- Per-island, per-operator stats track proxy attempts/valid counts, full evaluations,
  valid/good full outcomes and score sums, confirmed (held-out verified) evaluations,
  valid/good confirmed outcomes and score sums, plus weighted `successes`/`failures`.
- Each proposal builds operator multipliers by Thompson sampling from `Beta(prior + successes,
  prior + failures)` where prior = `operator_bandit_prior` (default 1.0), full good outcomes
  count 1, confirmed outcomes count `operator_confirm_weight` (default 2.0), and invalid
  outcomes count `operator_invalid_weight` (default 0.5).
- There is no hard cap/floor saturation: uncertainty shrinks naturally with outcomes and
  under-sampled operators keep exploring via their posterior variance. The legacy bounded
  multiplicative weights remain available with `--operator-allocation multiplicative`.
- Stats and posterior weights are persisted in run metadata (`operator_stats`,
  `island_operator_stats`) and restored on resume; `uniform_explore_prob` still periodically
  falls back to uniform base weights.
- `autogamer audit` reports `operator_bandit_stats` with valid rate, full/confirmed yield,
  posterior mean and uncertainty (legacy runs keep their old weight-saturation report).

## 2. Frontier coverage

- `reserve`: broadened to clear/normalize conflicting fields instead of rejecting most
  rulesets (classic mode/initial/movement/placement normalization; piece action-point/royal-check
  clearing), so drop mechanics are reachable from most classic/piece parents.
- `chain_capture`: broadened to fill movement/capture prerequisites, convert mode/initial when
  needed (hex uses mode=both with placement), and clear incompatible pie/phases/action-points/
  reserve mechanics.
- `regions`: now creates live regions plus territory objectives for classic/piece rulesets
  without regions (previously only mutated existing regions/territory).
- Search boosts under-represented frontier operators (`reserve`, `chain_capture`, `regions`,
  graph edges/terminals, promotion/displacement/resources) via `frontier_operator_boost=2.0`;
  random restarts occasionally apply frontier variants; base weights for frontier/Go/piece
  operators were raised.
- Three new builtins appended to the existing list without changing any existing
  JSON/hash/golden trace:
  - `graph_lines_4x4`: 4×4 grid graph, 4-path line objective, place+move, king/replacement,
    initial corners.
  - `piece_drop_4x4`: 4×4 royal piece variant with a droppable `P` reserve and
    capture-to-reserve.
  - `go_lines_5x5`: 5×5 Go line-objective variant (komi 0.5, simple ko).
- Default `frontier_builtins` now also seeds `piece_drop_4x4` and `go_lines_5x5`
  (`graph_lines_4x4` is a default classic seed).
- CLI flags: `--operator-allocation`, `--operator-bandit-prior`, `--frontier-operator-boost`.

## Verification

- Full suite with Node: **184 passed, 1 deselected** (known pre-existing stochastic
  `test_learn.py::test_learner_improves_against_random` threshold test).
- New tests cover bandit operator stats/audit output, legacy multiplicative mode, broadened
  reserve/chain/regions applicability, random frontier variants, and the three new builtins
  (validation + golden trace digests; all existing builtin digests unchanged).
- Cache schema stays `18`: evaluation semantics/features/validation did not change.
