# Step 6 — in-loop confirmation and recalibrated evaluation

This step bundles two tightly coupled changes (one commit each):

1. **In-loop held-out confirmation** — high-scoring or top-archive full results must
   pass a held-out verify pass before they can enter the archive, become parents,
   receive positive operator reward, or be ranked as final best.
2. **Calibrated scoring v2** — criteria weights, planning weight and the
   `interesting` threshold are refit to held-out verified outcomes and benchmark
   anchors; reduction-profile piece/Go outputs receive a calibrated reliability
   factor; every record stores its calibration metadata/version.

## 1. In-loop confirmation

- `SearchConfig.confirm_in_loop` (enabled by default in the CLI, opt-in for
  programmatic/tiny runs) checks every valid full result against
  `confirm_threshold` (0.62) and against entering the top of the archive
  (`confirm_archive_top`, default 5; candidates must also clear
  `promote_threshold` so archive filling never confirms weak seed results).
  Confirmation is budget-guarded (`remaining >= estimate * 1.15`, with GO/piece
  estimates scaled for the much heavier verify profile), so expensive reduced-
  profile confirmations are deferred to final verification when they would
  overrun the search budget.
- Confirmation is a `fidelity="verified"` evaluation with the held-out
  `confirm_config` (larger model, more seeds/rounds; default `verify_config` with
  seed offset `+2000`) written under `models/verified/`.
- While a full result is **pending** it is marked in the full record with
  `confirmation.status="pending"` and is never parent-eligible or archived.
  Confirmed results are stored as `verified` records with `confirmation` and
  `verification` metadata; the original full record is annotated in place with
  the confirmed score/delta using `RunStore.update_record` (no extra row).
- Archive incumbents are replaced by the confirmed record, so a lower confirmed
  score demotes the incumbent and an invalid confirmation evicts it. Operator
  rewards use the confirmed score; unconfirmed/failed candidates cannot be
  selected as parents. If confirmation would overrun the search budget the full
  result is stored as `unconfirmed` (still excluded from archive/parent/final
  ranking) and `--verify-top` remains the final reporting pass.
- `autogamer audit` and HTML/CLI reports use the confirmed/effective score for
  ranking and display confirmation status counts and deltas.

## 2. Calibration analysis

Data used:

- 12 unique current-profile full→verified pairs from local search/history runs
  (same LCB/planning semantics, verified seeds independent), recomputed under
  each candidate score definition; verified-good is defined as verified score
  ≥ 0.55.
- One full `benchmark --fidelity full --include-pieces` pass over all 19
  builtins (seed 0, 4 workers) as the ordering/anchor sanity set.

### Fit

We minimized the full→verified score gap on the 12 pairs with a non-negative
simplex weight fit, ridge regularization toward the previous weights, and anchor
constraints that keep the solved tic-tac-toe draw below the high-ceiling anchors
and outside the interesting set. The chosen family-reliability factors and
planning weight were selected from the same held-out comparison.

| criterion | old weight | new weight |
|---|---:|---:|
| depth | 0.20 | 0.23 |
| skill | 0.30 | 0.15 |
| balance | 0.17 | 0.17 |
| decisiveness | 0.10 | 0.20 |
| tension | 0.11 | 0.11 |
| diversity | 0.12 | 0.14 |
| planning (`search_eval_weight`) | 0.25 | 0.05 |

`confidence_z` was evaluated approximately at 0.5/0.75/1.0/1.25/1.5: lower z
raised full/verified gaps and solved-game scores, while higher z changed pair
MAE only marginally (0.053→0.049) at the cost of lowering top scores; z=1.0 was
retained for reliable uncertainty control on small samples.

### Held-out metrics (12 full→verified pairs)

| metric | old scoring | new scoring |
|---|---:|---:|
| mean full←→verified bias | +0.090 | **+0.043** |
| mean absolute error | 0.105 | **0.053** |
| RMSE | 0.130 | **0.064** |
| Pearson correlation (full vs verified) | -0.182 | **+0.514** |
| Spearman rank correlation | -0.007 | **+0.147** |
| interesting threshold | 0.58 | **0.56** |
| verified-good flagged (precision) | 2/8 (0.25) | **9/11 (0.82)** |
| verified-good recall | 0.50 | **1.00** |

### Distribution and benchmark sanity

- On the existing 55-result step-5 search run, interesting rate moves from
  2/55 (3.6%) to 16/55 (29.1%); mean score 0.430→0.510, std 0.107→0.087
  (scores are shifted and slightly tighter on the recalibrated scale).
- On the 19-builtin benchmark, old scores had 0/19 interesting; new scores have
  exactly the top five high-ceiling anchors interesting (directional asymmetric,
  tempo, flip capture, hex connect, hex lines) at 0.58–0.63, with solved
  tic-tac-toe at 0.50 and misère/checker/piece/Go anchors below them.

### Special-family reliability calibration

Piece and Go full profiles are deliberately reduced (`piece_config`/`go_config`: 12 rounds,
2 seeds, 12–16 arena games vs classic 16 rounds / 28–40 games), so their scores have higher
variance in both directions. Two available special full→verified pairs show opposite raw
deviations under the new weights: `simple_chess` benchmark full 0.294 vs held-out verified 0.664,
while the historical piece record `5d4188a5` full 0.752 vs verified 0.475. Both were confirmed
with the larger verify profile. Instead of fitting a single biased multiplicative shift from one
noisy sample, reduced-profile full/test scores are **reliability-shrunk** toward the neutral 0.5
anchor with factor 0.80 (`0.5 + 0.80 * (score - 0.5)`); this pulls both the low simple-chess full
score and the high historical piece score toward their held-out targets while leaving classic,
proxy screens and verified targets raw. Benchmark special anchors remain clearly below the
high-ceiling classic/hex/tempo top five (`mini_go_7x7` 0.366, `simple_chess` 0.335).

## Metadata and cache

- `autogamer/eval/calibration.py` holds `CALIBRATION_VERSION="2"` and all
  constants (weights, planning weight, threshold, confirm/special thresholds,
  piece/Go reliability 0.80 and the shrink helper); `EvalConfig` defaults import them.
- Every valid evaluation record includes `calibration_version`, a `calibration`
  block (weights, planning weight, confidence z, interesting/good thresholds,
  family, fidelity, applied family factor) and
  `score_before_family_calibration`; reports render the calibration line/fact.
- `CACHE_SCHEMA_VERSION` bumped 13→14 because score semantics changed.

## Tests

- Full suite: **172 passed, 1 deselected** (known pre-existing
  `test_learn.py::test_learner_improves_against_random` threshold failure).
- New tests cover calibration constants/metadata/family-factor application,
  report formatting, in-loop confirmed-score ranking/audit, failure eviction and
  parent blocking, and archive removal.

## Controlled A/B

Controlled 12-minute A/B (seed 1, 4 workers, separate cold caches, same frontier
seeds, concurrent), with top-3 final held-out verification afterward (`--seed
2001`). `prev6` disables in-loop confirmation and forces old scoring weights
(.20/.30/.17/.10/.11/.12), planning weight .25, threshold .58 and no family
shrinkage; `step6` uses the new calibration defaults and in-loop confirmation.

| metric | prev6 (old scoring) | step6 (calibration v2 + confirm) | change |
|---|---:|---:|---:|
| elapsed | 730.5s | 727.6s | on budget |
| proxies evaluated | 204 | 125 | −39% (confirmation CPU) |
| full evaluations | 46 | 26 | −43% (confirmation CPU) |
| unique programs | 202 | 124 | −39% |
| archive bins | 42 | 22 | −48% |
| proxy→full correlation | .244 | **.268** | +.024 |
| full score mean / max | .435 / .604 | **.490 / .635** | calibration scale |
| interesting rate | 1/46 (2.2%) | **9/26 (34.6%)** | threshold fixed |
| confirmed quality mean / max | .439 / .644* | .480 / .608 | *final verified override |
| full→verified pair delta mean | +.050 | **−.003** | overconfidence removed |
| verified-good (≥.55) flagged | 1/3 (.33) | **4/6 (.67)** | calibration |
| final top-3 verified | .644 / .619 / .606 (mean .623) | .602 / .597 / .578 (mean .592) | −.031 |
| final top-3 deltas | +.040 / +.058 / +.052 | −.019 / −.013 / −.056 | tighter, slight under |
| coverage / distinct features | 45/45 / 70 | 43/45 / 67 | throughput cost |

Interpretation:

- **Calibration works on its target metrics:** held-out full→verified overconfidence
  drops from +.050 to −.003 on in-loop confirmed pairs, verified-good flagging
  improves from .33 to .67 recall, interesting is no longer dead (2.2%→34.6%),
  and proxy→full correlation edges up despite fewer fulls.
- **In-loop confirmation is compute-expensive at a 12-minute budget:** 8
  confirmations consumed enough worker time to cut proxies ~39% and fulls ~43%,
  which reduced coverage/bins and left the single-seed verified peak below
  prev6 (.602 vs .644). The guard correctly skipped/deferred expensive
  reduced-profile confirmations and late candidates (the raw .635 5x5 line game
  was deferred to final verification and landed at .578); all confirmed
  candidates were stable and unconfirmed/failed ones never became parents.
- **Trade-off:** step 6 prioritises trustworthy parent/final selection and
  calibration; its verified peak is expected to recover on longer budgets or
  with cheaper confirmation profiles. A single 12-minute seed is noisy; the
  paired multi-seed evaluation harness is the next planned step.
