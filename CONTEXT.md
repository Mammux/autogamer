# Autogamer — Handoff Context for Further Work

Last updated: 2027-01-02 (Phase 5 + AlphaZero + search verification + QD/islands + mechanic expansions + mutation coverage + bandit/frontier coverage work).

## Repository / branch / PR

- Repo: `Mammux/autogamer`
- Working branch: `feat/autogamer-mvp`
- Open PR: https://github.com/Mammux/autogamer/pull/2
- Default local test command:

```bash
.venv/bin/pytest -q
```

Current suite: **184 tests** (includes audit, topology/play-model, device, quick-viability/push-filter, auto-verification, LCB/search-evaluation, symmetry-dedup/graph-resize, tempo/frontier-builtin, calibration, in-loop confirmation, frontier wave-2 and bandit/frontier coverage). Note: on the Windows dev machine one pre-existing stochastic threshold test (`tests/test_learn.py::test_learner_improves_against_random`, expects >=60 wins, gets 57 under torch 2.16 CPU) fails independently of these changes; the remaining tests pass when Node is on PATH (with Node: 184 passed, 1 deselected).

`runs/` is gitignored. An untracked local `play/` directory may exist on the original machine; it is not part of this PR.

## Project goal

Autogamer explores board-game rule space. It represents games as canonical rule programs, trains small no-search self-play models (with an optional AlphaZero-style PUCT trainer), scores games for human-interest signals, evolves rules via quality-diversity search/islands, and renders standalone playable HTML pages and reports.

Everything is CLI-first with saved artifacts. Keep work on branch `feat/autogamer-mvp` (PR #2) and commit/push completed tasks.

## Core architecture

### Rule program language and mechanics

- `autogamer/rules/program.py` — canonical `autogamer.rule-ir` v2 JSON, canonicalization, validation hook, compiled plans, expression bytecode VM (`ProgramRuntime`), goal/territory primitives.
- `autogamer/rules/program_modules.py` — `sync_program_modules()` derives actions/triggers/objectives/legality/scoring/termination from base fields; summaries.
- `autogamer/rules/program_validate.py` — structural + random-playout validation.
- `autogamer/rules/expr.py` — bounded expression AST, primitives, bytecode compiler/VM.
- `autogamer/rules/geometry.py`, `complexity.py`, `constants.py`, `builders.py`, `builtin.py` — shared helpers, 26 builtins as program-native dicts (existing order/JSON/golden preserved; new `graph_lines_4x4`, `piece_drop_4x4`, `go_lines_5x5` appended). `BoardTopology` compiles square/hex(odd-r)/graph(edges) neighbours, rays, line windows, edge/terminal sets; `has_group_adj`, `has_connection_cells`, `connection_path_cells` are topology-aware. Builders accept `topology`, `edges`, `connect_from`/`connect_to`; square omits topology/edges from canonical JSON (hashes/golden unchanged).
- `autogamer/rules/program_ops.py` — program-native mutation operators, macro operators, base and module crossover.
- `autogamer/rules/program_mutate.py` — expression/module mutation (`mutate_program`).
- `autogamer/rules/search_mutate.py` — search-facing mutation/recombination wrappers; wires module mutation into the live path.
- `autogamer/rules/program_canonical.py` — board-symmetry canonicalization for supported classic programs (disabled when region/phase/custom module semantics make transform unsafe).

Supported rule features:

- Classic: line/group/majority/connect/expr/goal/territory objectives, placement/movement/capture (replacement/custodian/flip), initial corners/checker, pie rule, asymmetry per player, blocked cells, action points, phased objectives, **per-turn tempo mode** (`setup.mode="tempo"`: placement step then movement step every turn, `State.tempo_stage`, position keys include stage, scalar feature for learner/models, play page/JS/validation/mutations; pie/action_points/phases disallowed with tempo), complexity budget. Frontier builtins: `tempo_4x4`, `hex_lines_4x4`, `hex_connect_5x5`, `graph_connect_3x3`, `graph_race_3x3`, `graph_lines_4x4`; default search also seeds `simple_chess`/`mini_go_7x7`/`hex_chess_4x4`/`piece_drop_4x4`/`go_lines_5x5` via `frontier_builtins`. Non-square topologies: `hex` (odd-r, six neighbours, axes `h`/`d1`/`d2`, line/group/connect/goal/territory/classic movement+replacement/custodian+flip/Go supported; piece mode supported with axial hex step/ray deltas + resources/promotion/push/swap; gravity, initial setups, group_diagonal disallowed) and `graph` (explicit connected undirected `edges`, explicit `connect_from`/`connect_to` for connect; line objectives as simple edge paths length 3-4, classic step/king/any movement + replacement capture, initial corners/checker supported; slide/queen/custodian/flip/gravity/pieces deferred). Frontier wave-2 mechanics: reserve/drop pools (`setup.reserve` classic/piece, action ids `<N`, capture-to-reserve, position keys/scalars/JS/validation/mutations, `drop_duel_4x4`) and forced multi-capture chains (`setup.chain_capture`, `State.chain_cell`, continuation turn retention/legal-action restriction, position keys/scalars/JS/validation/mutations, `chain_capture_4x4`); builtins `graph_race_3x3`, `hex_chess_4x4` (also default frontier seed). Engine, expression runtime, validator, JS engine/play page, features (reserve/chain/topology trailing scalars only when enabled; square/base shapes unchanged), canonicalization (square D4 only; non-square no symmetry reduction), complexity/coverage (`topology:hex`/`graph`, `reserve`, `chain_capture`, `graph_line`), archive bins and descriptors include topology.
- Piece mode: up to 8×8, per-piece move patterns (leapers/rays/range/capture modes/relative orientation), royal capture, optional royal_check, promotion (`promotes_to`, `promotion_cells`), displacement (`push`/`swap`), cooldowns, max uses, goal/territory objectives, phased objectives, action points.
- Go mode: area/line/group/majority/territory objectives, komi, ko simple/superko/none, suicide, pass/consecutive passes, move-limit scoring.
- Expressions: line/group/connect/ring/stone_count/piece_count/area_score/royal_count/royal_attacked/has_legal_move/cell_owner/cell_is_edge/goal_cells/region_score/opponent, quantifiers/comparisons/arithmetic.

### Engine

- `autogamer/engine/game.py` — compiled `CompiledRules`, immutable `State`, legal action generation, step/termination resolution, triggers/effects, piece/Go/classic mechanics, piece resources, phases, action points, region scoring.
- Action ids: `0..N-1` place, `N..N+N*N-1` move, `N+N*N` pie swap/Go pass/action-point End turn depending on program mode.
- `State` carries p0/p1 bitboards, piece-type bitboards, passes, actions_left, sparse resources, phase/phase_plies.

### Learner

- `autogamer/learn/model.py` — shared per-cell CNN encoder + place/move/swap policy logits + value head.
- `autogamer/learn/features.py` - board planes, piece channels, 17-dim rule-context vector, optional action-point/phase/tempo/reserve/chain/topology scalar features, extra piece-resource channels only when resources exist.
- `autogamer/learn/device.py` — device resolution (`auto`, `cpu`, `cuda[:N]` incl. ROCm, `mps`, `xpu`, `dml[:N]` via optional `torch-directml`), `$AUTOGAMER_DEVICE`, labels/keys, `autogamer devices` probing. `auto` order: CUDA/ROCm → MPS → XPU → DirectML → CPU.
- `autogamer/learn/train.py` — default no-search Q learner (`algorithm="q"`); optional AlphaZero-style PUCT self-play (`algorithm="alphazero"`). `TrainingConfig.device` (default `auto`) places model/optimizer/target/past models on the resolved device; inference helper inputs/results cross device boundaries (`.to(dev)`, `.cpu().numpy()`); checkpoints remain CPU tensors. `TrainingResult.device` records the resolved label.
- `autogamer/learn/mcts.py` — batched PUCT MCTS (`run_mcts`, `search`, `root_policy`, `select_root_action`).
- AlphaZero is selectable but not default for search profiles: local full benchmark was slower/lower on most builtins; default remains fast no-search Q.

### Evaluation

- `autogamer/eval/evaluate.py` - validation, training seeds/rounds, arena matches, solver, utilization diagnostics, criteria scoring, search-verification pass. `EvalConfig.device` (default `auto`) propagates device; records store `training.device`/`config.device`. **Reliability scoring:** `score` is a confidence lower bound (LCB, `confidence_z=1.0`, `score_lcb=True`) across seeds/Wilson intervals; `score_point` keeps the raw weighted score; `criteria[name].lower_score`/`criteria_lower` hold lower values. Step-6 calibration (`autogamer/eval/calibration.py`, `CALIBRATION_VERSION="2"`) weights: depth .23, skill .15, balance .17, decisiveness .20, tension .11, diversity .14; planning weight `.05`; interesting threshold `.56`; confirm threshold `.62`; verify-special threshold `.45`; reduced-profile piece/Go full/test scores reliability-shrunk toward 0.5 by factor `.80` (proxy and verified stay raw); every record stores `calibration_version`, a `calibration` metadata block, and `score_before_family_calibration`. Full/verified profiles include MCTS planning (`search_eval_sims=2/games=2` full, `4/4` verify); piece/Go full profiles use 12 rounds and 12-16 arena games. Search verification also present in full records (`descriptors.search_verification`).
- Criteria: depth, skill, balance, decisiveness, tension, diversity; `planning` when `search_eval_sims > 0` (`search_eval_weight=.05`, calibrated).
- `autogamer/eval/arena.py` — Random/Greedy/Neural agents and batched `MCTSAgent`.
- `autogamer/eval/diagnostics.py` — rule utilization, behavior profile, tension/trajectory metrics.
- `autogamer/eval/solver.py`, `ratings.py` — exact solver (classic small games) and Elo fitting.
- Evaluation records contain `program_hash`, `program`, `summary`, criteria, descriptors (including `behavior`, `search_verification`), training metadata, sample games, config. No legacy `ruleset` fields.

### Search and storage

- `autogamer/search/loop.py` - budgeted proxy/full search, workers, shared cache, islands, migration, novelty/coverage-aware parent selection, **bandit operator allocation** (default `operator_allocation="bandit"`: per-island per-operator attempts/valid/full/full_good/confirmed/confirmed_good counts and Beta posterior Thompson sampling over full/confirmed outcomes; `operator_bandit_prior=1.0`, `operator_confirm_weight=2.0`, `operator_invalid_weight=0.5`; legacy `operator_allocation="multiplicative"` retains cap 3.0/floor 0.35/weak 0.15; `uniform_explore_prob=0.10`; stats persisted in `operator_stats`/`island_operator_stats` and resumed), `frontier_operator_boost=2.0` for under-represented frontier features, `max_special_share` 0.30 with per-special-family cap, quick viability prefilter, **cohort racing** (`cohort_promotion=True`, `promote_batch=4`), in-loop held-out confirmation (`confirm_in_loop` enabled by CLI; `confirm_threshold=.62`, `confirm_archive_top=5`: high/top-archive full results are re-evaluated with confirm/verify config before entering archive/parents/operator rewards/final ranking; pending/failed/unconfirmed excluded, confirmed verified score used, failed confirmations evict incumbents; full record annotated via `RunStore.update_record`), finalist auto-verification (`verify_top`/`verify_special_top`, default verify seeds `+2000`, special threshold `.45`), crossover. Step-4 diversity: behavior-bin novelty bonus on promotion (`bin_novelty_bonus=0.06`), duplicate-bin penalty for final best/auto-verify (`top_duplicate_penalty=0.04`), non-square topology exploration boost (`target_non_square_share=0.20`, boost 2.0) and Go/piece symmetry dedup keys. CLI `_cmd_search` uses held-out full seeds `seed+1000`; flags `--bin-novelty-bonus`, `--top-duplicate-penalty`, `--target-non-square-share`, `--topology-explore-boost`, `--operator-allocation`, `--operator-bandit-prior`, `--frontier-operator-boost`.
- `autogamer/search/archive.py` — structural/behavior bins, Pareto front, continuous behavior vectors, novelty distance.
- `autogamer/search/coverage.py` — feature taxonomy, `record_features`, `coverage_summary`, rarity scoring.
- `autogamer/search/store.py` — program-native SQLite schema v2 (`programs`, `evaluations.program_hash`, `lineage`, `ratings.program_hash`, `meta`); legacy DB raises migration hint.
- `autogamer/search/cache.py` - shared cache keyed by config fingerprint + program hash, schema version **18** (bumped for rejecting degenerate misere Go variants; previous 17 for the blocked-grid cache id-reuse fix, 16 for calibrated scoring/family-reliability/in-loop confirmation and frontier wave-2 reserve/chain mechanics).
- `autogamer/search/verify.py`, `worker.py` - finalist verification (supports `hashes`/`families`/`min_score` candidate filters) and process workers; `run_search` auto-verifies top all-family finalists (`verify_top`) and high-scoring special-family finalists (`verify_special_top`) using held-out verify seeds.
- SearchConfig supports: `islands`, `migration_*`, `island_selection`, novelty/coverage/crossover/module mutation probabilities, adaptive operator allocation (`operator_allocation`/bandit priors/weights), frontier operator boost, complexity budget.

### Play page, reports, CLI

- `autogamer/play_page.py` — self-contained HTML + generic JS engine/app, heuristic bot, **embedded trained-model opponent** (`PLAY_MODEL_JS` runs exported weights in JS; default opponent when a checkpoint is available), rule bullets, rating panel, replay/undo, goal/region highlights, promotion/push/swap/action-points/resources/phases support.
- `autogamer/learn/export.py` — `export_play_model()` loads a saved checkpoint, validates its program/feature dimensions, rounds weights to 8 significant digits and adds static feature metadata (rule-context vector, channel/scalar layout). `play` auto-detects `models/verified/` then `models/<hash>_s*.pt`; flags `--model CKPT`, `--seed N`, `--no-model`. Browser inference mirrors `PolicyValueNet` and `features.py`; parity tests are in `tests/test_play_model.py` (feature tensors, logits, value, greedy action across classic/Go/piece/resource/action-point/phase programs).
- `autogamer/audit.py`, `report.py`, `html_report.py` — `autogamer audit <run_dir> [--json] [--out]` post-hoc run audit (funnel/invalid reasons, quality/criteria means/top, proxy/full correlation, coverage/features/families/archive bins, lineage/islands/migrations, lineage-derived operator attempts/valid/full yield/scores, operator bandit stats with posterior mean/uncertainty or legacy weight stats, and attempt entropy); `run_search` persists `last_result` metadata. Pilot matrix in `docs/audit-pilot.md`; 2-hour before/after audit in `docs/audit-long.md`; 15-minute controlled LCB/search-eval/racing A/B in `docs/reliable-search-ab.md` (new: +28% proxies/unique programs, proxy→full correlation .197→.269, full→verified overconfidence −.234→−.120, historical .977 game now LCB .450/point .630 vs verified .523; slightly lower 15m verified top-1 .507 vs .525). Step-4 dedup/diversity/topology A/B in `docs/diversity-step4-ab.md` (vs prev: proxies/unique +21%, archive bins 46→53, proxy/full corr .186→.347, hex programs 26→52, non-square share 13.9%→21.6%, coverage 41→43/44, verified top-1 .507→.519; top-3 verified mean flat .480→.474). Step-5 tempo + frontier-seeding A/B in `docs/frontier-step5-ab.md` (vs prev5: proxies +14%, full mean/max .409/.606→.430/.621, coverage 44/45→45/45, distinct 65→70, hex 7→60, graph 8→12, top full .606→.621 hex territory-misère with verified .616 delta −.005; top verified .623→.616 ≈tied, top-3 mean lower due a gravity-flip candidate dropping .593→.302). Frontier wave-2 mechanics summary in `docs/frontier-wave2.md` (graph path-lines/initial/move-capture, hex piece mode, reserve/drop, chain capture; new builtins graph_race_3x3/hex_chess_4x4/drop_duel_4x4/chain_capture_4x4; full suite 179 passed, 1 deselected). Step-6 in-loop confirmation + calibration analysis in `docs/calibration-step6.md` (held-out full→verified pairs: bias +.090→+.043, MAE .105→.053, Pearson -.182→+.514, verified-good precision .25→.82 / recall .50→1.0; 19-builtin benchmark interesting 0/19→5/19 top high-ceiling anchors; 12m A/B: interesting 2.2%→34.6%, full→verified delta +.050→−.003, verified-good recall .33→.67, but confirmation CPU cut proxies 204→125 / fulls 46→26 and verified peak .644→.602 in this short single-seed run). Bandit allocation + frontier coverage in `docs/bandit-frontier.md` (Thompson/Beta operator stats, broadened reserve/chain/regions operators, frontier feature boost, new builtins `graph_lines_4x4`/`piece_drop_4x4`/`go_lines_5x5`; full suite 184 passed, 1 deselected).
- `autogamer/report.py`, `html_report.py` — terminal and HTML leaderboard reports.
- `autogamer/human_ratings.py` — rating normalization/summaries and ridge calibration.
- `autogamer/cli.py` — program-only commands plus explicit legacy migration tools. Key commands: `list-builtins`, `validate`, `eval`, `benchmark`, `search`, `verify`, `report`, `show`, `play`, `replay`, `rate`, `calibrate`, `import-ruleset`, `migrate-run`.
- Useful recent CLI flags: `--trainer q|alphazero`, `--search-sims`, `--eval-search-sims`, `--search-eval-games`, `--novelty-prob`, `--novelty-weight`, `--coverage-prob`, `--crossover-prob`, `--module-mutation-prob`, `--module-crossover-prob`, `--islands`, `--migration-*`, `--island-selection`, `--device auto|cpu|cuda[:N]|mps|xpu|dml[:N]`, `--channels C`, `--emb E`, `--hidden H`, `--qk-dim Q`, `--max-special-share F`, `--verify-special N`, `--verify-special-threshold X`, `--verify-top N`, `--verify-top-threshold X`, `--promote-batch K`, `--no-cohort-promotion`, `--operator-allocation bandit|multiplicative`, `--operator-bandit-prior P`, `--frontier-operator-boost F` (search), plus `autogamer devices [DEVICE]` and `autogamer audit <run_dir> [--json] [--out FILE]`. Topology mutation operators: `topology` (square↔hex↔graph preserving compatible rules), `graph_edges`, `graph_terminals`; graph line-path/movement/capture supported, graph sliding/custodian/flip and piece mode remain deferred.

### Legacy boundary

- `autogamer/legacy/` — old `Ruleset` authoring schema, one-way `program_from_ruleset`, legacy validation/mutations and old-run migration.
- Runtime engine, evaluation, search, reports and play page must NOT import `autogamer.legacy`; CLI imports it lazily only inside `import-ruleset` and `migrate-run`. An AST isolation test enforces this.
- `autogamer import-ruleset old.json --out program.json`
- `autogamer migrate-run <old_dir> --out <new_dir>`

## Important invariants

- Builtin program JSON/order and golden trace digests are regression-sensitive; new fields must be additive/omitted by default.
- Existing programs/store records remain compatible; legacy data moves only through explicit migration tooling.
- Bump `autogamer/search/cache.py:CACHE_SCHEMA_VERSION` whenever evaluation semantics/config/features change.
- JS engine changes require Python↔JS parity tests; `tests/test_mechanics.py` runs JSC and checks board/piece/resources/actions/phases/result/legal actions.
- Keep mutation results structurally valid, complexity budgeted, and canonical.
- Do not commit untracked local artifacts (`runs/`, `play/`).

## Tests worth knowing

- `tests/test_program_golden.py` — golden builtin traces.
- `tests/test_program_language.py` — program language/import/migration/runtime isolation.
- `tests/test_mechanics.py` — promotion, goal zones, JS parity helper (`_js_state`, `_assert_js_matches`).
- `tests/test_backlog.py` — territory, push/swap, action points, cooldown/uses, phased objectives + JS parity.
- `tests/test_alphazero.py` — MCTS/AZ trainer/search verification/planning.
- `tests/test_search.py`, `tests/test_mutation_coverage.py` — islands, novelty/coverage/archive, module mutation/crossover, macro operators.
- `tests/test_play_page.py`, `tests/test_play_model.py`, `tests/test_engine.py`, `tests/test_go.py`, `tests/test_piece_eval.py` - player/model-export/engine/family coverage.
- `tests/test_device.py` - device auto-selection order, DirectML stub resolution/names, CPU training device/checkpoint portability, eval device metadata, cache fingerprint device sensitivity, `devices`/`--device` CLI validation, and `--channels/--emb/--hidden/--qk-dim` parsing/override propagation into saved checkpoints.
- `tests/test_audit.py` - `audit` report/CLI smoke on a tiny search run (plus audit-v2 metrics exercised on long runs).
- Long runs retained locally (gitignored): `runs/audit-long/before` and `runs/audit-long/after`, with audit outputs `audit.txt`/`audit.json`; `docs/audit-long.md` has the comparison table and trade-off notes. The after top game `5d4188a854294470` (full 0.977, reduced piece profile) verified at **0.523** (delta −0.454, not interesting): depth .217 vs 1.0, balance .376 vs 1.0 (X 18.5% / O 79.8% strong-play), skill band 0 (61.9% win rate); verified record + cache retained. `main()` now sets stream `errors="replace"` to avoid cp1252 `UnicodeEncodeError` in verify/report output.
- `tests/test_topology.py` - hex/graph engine rules, Python↔JS parity (line, custodian, Go, graph connect/group/Go), validation restrictions, topology scalars, topology/graph mutation operators, Go/piece symmetry-key dedup, graph resize remapping, play-page rendering; `test_play_model.py` also checks JS model feature/logit parity for hex and graph. Builtin canonical hashes/golden traces remain unchanged (`symmetry_key` is a separate search/audit dedup key).

## Known limitations / good next steps

9. **GPU / DirectML validation**: validated on a real AMD Radeon RX 5700 XT (Windows 11) using a separate Python 3.12 env `.venv-dml` with `torch==2.4.1`, `torch-directml==0.2.5.dev240914`, `numpy<2` (torch-directml has no Python 3.13/3.14 wheels, so the main `.venv` stays Python 3.14 CPU). `autogamer devices`, `eval --device dml`, `eval` with auto→dml, 2-worker search (workers each resolve DML), checkpoints and play-page export all worked. DirectML train uses `_DirectMLAdam` in `train.py` to avoid PyTorch Adam's unsupported `lerp_` CPU fallback. **Benchmark:** pure training steps (8×8, batch 256, 1 CPU thread) are 2.9×–45.8× faster on DML for 32–256 channels (39→13.6 ms at 32ch; 861→18.8 ms at 256ch). End-to-end Q training is capped by CPU rollouts: `tic_tac_toe` 8 rounds×128 games×24 updates is 4.55s CPU vs 5.03s DML at 48ch, 7.30 vs 5.23 at 96ch, 10.34 vs 5.13 at 128ch, 18.69 vs 5.33 at 192ch; `simple_chess` (4×8×12) 7.44 vs 4.44 at 64ch and 13.85 vs 4.51 at 128ch. Crossover ≈90+ channels on small boards (~64 on chess); current default 32/48ch profiles stay CPU-optimal, so DML is best for larger custom networks. On Linux AMD use ROCm (shows up as `cuda`).
1. **Trained-model play page follow-ups**: checkpoint export, auto-detection and JS inference are implemented (greedy raw policy, matching the arena). Possible next steps: optional MCTS/search-strength play in browser, sampling/temperature UI, showing value estimates or policy confidence, or an explicit `export-model` command; the static `web/index.html` showcase page is still heuristic-only.
2. **AlphaZero / search evaluation tuning**: AZ is optional and slower/not default; `search_eval_sims` pass exists but benchmark/calibrate `planning` weight and verified defaults; consider MCTS arena agents for finalists only.
3. **Human feedback loop**: ratings are manual/post-hoc ridge calibration; no active playtest queue or pairwise preference model integrated into search.
4. **Grammar extensions still open**: hex/graph/arbitrary topologies, chance/hidden information, arbitrary general trigger scripting, per-turn place-then-move tempo distinct from phase-based mode, richer scoring/territory, more complex resource/ability mechanics.
5. **Mechanic restrictions to revisit**: action points disallow Go/pie/place_then_move; phases disallowed in Go; push/swap and piece resources currently piece-mode only; promotion targets non-royal only; phase/action-point combinations need more coverage.
6. **Mutation/search coverage**: recent work added goal/phase/macro operators, module mutation/crossover, rarity coverage selection, `coverage` reporting, confirm-outcome bandit operator allocation and frontier feature boosts/applicability. Still fixed vocabulary; next useful steps are richer module recombination, family conversion preserving mechanics, and longer empirical coverage audits.
7. **Islands**: single-machine subpopulations only; no distributed search; migration topology/tuning is basic.
8. **Criteria**: weights/threshold calibrated heuristically on builtins; human-rating datasets are sparse and linear calibration is simple.
10. **Topology deferred work**: hex canonical symmetry reduction (D6) and graph canonical labeling are disabled; graph `line` objectives, graph sliding moves/custodian/flip, piece mode on hex/graph, gravity on hex, and initial checker/corners on non-square are deferred. Graph uses the grid-embedded layout + scalar topology bits (no GNN). `_op_resize` does not yet preserve graph edges (validation rejects; resize returns None on graph).

## Starting the next OpenCode session elsewhere

1. Clone repo, checkout `feat/autogamer-mvp`.
2. Create env and install:
   ```bash
   python3 -m venv .venv
   .venv/bin/pip install -e '.[dev]'
   .venv/bin/pytest -q
   ```
3. Read `CONTEXT.md` and `README.md`; check `git log --oneline -8` and PR #2.
4. Pick a next item above, implement on the same branch, run full tests + JS syntax/parity tests where relevant, commit, push to PR #2.
