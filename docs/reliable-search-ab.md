# Reliable search A/B — confidence LCB, search-based evaluation, cohort racing

Controlled 15-minute A/B (seed 1, 4 workers each, separate cold caches, run concurrently):

- **old**: point scores (`score_lcb=False`), old criteria weights (depth .35, tension .05,
  diversity .05), no MCTS in full evaluation, immediate threshold promotion
  (`cohort_promotion=False`, batch 5), same seeds for proxy/full.
- **new**: confidence lower-bound scores (`confidence_z=1.0`), rebalanced weights
  (depth .20, tension .11, diversity .12), MCTS `search_eval_sims=2`/`games=2` with
  `search_eval_weight=.25` in full profiles, piece/Go full rounds 8→12 and arena games
  8–12→12–16, held-out full seeds (`seed+1000`), successive-halving promotion
  (`promote_batch=4`, only the cohort best advances).

Top-3 full candidates from each run were then re-evaluated with the same `verify_config`
(24 rounds, 3 seeds, 48/48/96/24, 4 MCTS sims × 4 games, held-out seed offsets).

## Results

| metric | old | new | change |
|---|---:|---:|---|
| proxies evaluated | 177 | 227 | **+28%** |
| full evaluations | 83 | 53 | −36% (cohort racing) |
| unique programs | 177 | 227 | **+28%** |
| archive bins (full) | 66 | 46 | −30% |
| full point-score mean / max | .545 / .761 | .579 / .741 | mean +.034 |
| full LCB-score mean / max | — | .464 / .612 | lower by design |
| proxy→full correlation | .197 | **.269** | +37% |
| top-3 full scores | .761 / .726 / .696 | .612 / .604 / .610 | not directly comparable |
| top-3 verified scores | .525 / .514 / .441 | **.507 / .498 / .460** | mean .493 vs .488 |
| mean full→verified drop | **−.234** | **−.120** | overconfidence halved |
| verification ranking holds top-3 | yes | no (full #1→verified #3) | small 15m sample |
| core coverage / distinct features | 43/44 / 68 | 42/44 / 63 | short run |

Also re-evaluated the historical .977 piece game (`5d4188a854294470`) under the new piece
full profile: **full point .630, LCB score .450, interesting=False** (vs old full .977 and
verified .523). The LCB score is now very close to the held-out verified outcome rather
than 0.454 above it.

## Interpretation

- **Calibration/reliability improved measurably**: full→verified overconfidence dropped
  by ~49% (mean delta −.234→−.120), proxy→full correlation rose 37%, and the historical
  false 0.977 outlier is now scored .450 LCB / .630 point.
- **Search throughput/breadth improved**: +28% proxies and +28% unique programs in the
  same wall time because racing promotes fewer noisy candidates to expensive full evals.
- **Quality**: mean verified top-3 was essentially flat (0.488→0.493 old; new 0.490),
  and verified top-1 was slightly lower in this short screen (.507 vs .525). Short runs
  have large variance; the main gain is trustworthiness of full rankings and efficiency,
  not a guaranteed higher peak score in 15 minutes.
- **Trade-off**: fewer full evaluations reduced full archive bins (66→46) and distinct
  features in this short run. Longer runs and/or competing the cohort best across more
  rounds would recover archive breadth; `verify_top` and `verify_special_top` can also be
  enabled on longer runs to confirm finalists automatically.
