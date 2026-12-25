# Autogamer — Handoff Context for Further Work

Last updated: 2026-12-25 (Phase 5 + AlphaZero + search verification + QD/islands + mechanic expansions + mutation coverage work).

## Repository / branch / PR

- Repo: `Mammux/autogamer`
- Working branch: `feat/autogamer-mvp`
- Open PR: https://github.com/Mammux/autogamer/pull/2
- Default local test command:

```bash
.venv/bin/pytest -q
```

Current suite: **140 passed**.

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
- `autogamer/rules/geometry.py`, `complexity.py`, `constants.py`, `builders.py`, `builtin.py` — shared helpers, all 15 builtins as program-native dicts.
- `autogamer/rules/program_ops.py` — program-native mutation operators, macro operators, base and module crossover.
- `autogamer/rules/program_mutate.py` — expression/module mutation (`mutate_program`).
- `autogamer/rules/search_mutate.py` — search-facing mutation/recombination wrappers; wires module mutation into the live path.
- `autogamer/rules/program_canonical.py` — board-symmetry canonicalization for supported classic programs (disabled when region/phase/custom module semantics make transform unsafe).

Supported rule features:

- Classic: line/group/majority/connect/expr/goal/territory objectives, placement/movement/capture (replacement/custodian/flip), initial corners/checker, pie rule, asymmetry per player, blocked cells, action points, phased objectives, complexity budget.
- Piece mode: up to 8×8, per-piece move patterns (leapers/rays/range/capture modes/relative orientation), royal capture, optional royal_check, promotion (`promotes_to`, `promotion_cells`), displacement (`push`/`swap`), cooldowns, max uses, goal/territory objectives, phased objectives, action points.
- Go mode: area/line/group/majority/territory objectives, komi, ko simple/superko/none, suicide, pass/consecutive passes, move-limit scoring.
- Expressions: line/group/connect/ring/stone_count/piece_count/area_score/royal_count/royal_attacked/has_legal_move/cell_owner/cell_is_edge/goal_cells/region_score/opponent, quantifiers/comparisons/arithmetic.

### Engine

- `autogamer/engine/game.py` — compiled `CompiledRules`, immutable `State`, legal action generation, step/termination resolution, triggers/effects, piece/Go/classic mechanics, piece resources, phases, action points, region scoring.
- Action ids: `0..N-1` place, `N..N+N*N-1` move, `N+N*N` pie swap/Go pass/action-point End turn depending on program mode.
- `State` carries p0/p1 bitboards, piece-type bitboards, passes, actions_left, sparse resources, phase/phase_plies.

### Learner

- `autogamer/learn/model.py` — shared per-cell CNN encoder + place/move/swap policy logits + value head.
- `autogamer/learn/features.py` — board planes, piece channels, 17-dim rule-context vector, optional action-point/phase scalar features, extra piece-resource channels only when resources exist.
- `autogamer/learn/train.py` — default no-search Q learner (`algorithm="q"`); optional AlphaZero-style PUCT self-play (`algorithm="alphazero"`).
- `autogamer/learn/mcts.py` — batched PUCT MCTS (`run_mcts`, `search`, `root_policy`, `select_root_action`).
- AlphaZero is selectable but not default for search profiles: local full benchmark was slower/lower on most builtins; default remains fast no-search Q.

### Evaluation

- `autogamer/eval/evaluate.py` — validation, training seeds/rounds, arena matches, solver, utilization diagnostics, criteria scoring, optional search-verification finalist pass.
- Criteria: depth, skill, balance, decisiveness, tension, diversity; optional `planning` when `search_eval_sims > 0` (`search_eval_weight`).
- `autogamer/eval/arena.py` — Random/Greedy/Neural agents and batched `MCTSAgent`.
- `autogamer/eval/diagnostics.py` — rule utilization, behavior profile, tension/trajectory metrics.
- `autogamer/eval/solver.py`, `ratings.py` — exact solver (classic small games) and Elo fitting.
- Evaluation records contain `program_hash`, `program`, `summary`, criteria, descriptors (including `behavior`, `search_verification`), training metadata, sample games, config. No legacy `ruleset` fields.

### Search and storage

- `autogamer/search/loop.py` — budgeted proxy/full search, workers, shared cache, island populations, migration, novelty/coverage-aware parent selection, adaptive operator weights, crossover.
- `autogamer/search/archive.py` — structural/behavior bins, Pareto front, continuous behavior vectors, novelty distance.
- `autogamer/search/coverage.py` — feature taxonomy, `record_features`, `coverage_summary`, rarity scoring.
- `autogamer/search/store.py` — program-native SQLite schema v2 (`programs`, `evaluations.program_hash`, `lineage`, `ratings.program_hash`, `meta`); legacy DB raises migration hint.
- `autogamer/search/cache.py` — shared cache keyed by config fingerprint + program hash, schema version **9**.
- `autogamer/search/verify.py`, `worker.py` — finalist verification and process workers.
- SearchConfig supports: `islands`, `migration_*`, `island_selection`, novelty/coverage/crossover/module mutation probabilities, adaptive operator weights, complexity budget.

### Play page, reports, CLI

- `autogamer/play_page.py` — self-contained HTML + generic JS engine/app, heuristic bot, rule bullets, rating panel, replay/undo, goal/region highlights, promotion/push/swap/action-points/resources/phases support. **Heuristic bot only; trained checkpoint export to browser is not implemented yet.**
- `autogamer/report.py`, `html_report.py` — terminal and HTML leaderboard reports.
- `autogamer/human_ratings.py` — rating normalization/summaries and ridge calibration.
- `autogamer/cli.py` — program-only commands plus explicit legacy migration tools. Key commands: `list-builtins`, `validate`, `eval`, `benchmark`, `search`, `verify`, `report`, `show`, `play`, `replay`, `rate`, `calibrate`, `import-ruleset`, `migrate-run`.
- Useful recent CLI flags: `--trainer q|alphazero`, `--search-sims`, `--eval-search-sims`, `--search-eval-games`, `--novelty-prob`, `--novelty-weight`, `--coverage-prob`, `--crossover-prob`, `--module-mutation-prob`, `--module-crossover-prob`, `--islands`, `--migration-*`, `--island-selection`.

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
- `tests/test_play_page.py`, `tests/test_engine.py`, `tests/test_go.py`, `tests/test_piece_eval.py` — player/engine/family coverage.

## Known limitations / good next steps

1. **Trained-model play page**: export saved checkpoint (`models/*.pt`) and reimplement network inference in browser (or local server), including rule context/feature parity. Currently play page bot is heuristic.
2. **AlphaZero / search evaluation tuning**: AZ is optional and slower/not default; `search_eval_sims` pass exists but benchmark/calibrate `planning` weight and verified defaults; consider MCTS arena agents for finalists only.
3. **Human feedback loop**: ratings are manual/post-hoc ridge calibration; no active playtest queue or pairwise preference model integrated into search.
4. **Grammar extensions still open**: hex/graph/arbitrary topologies, chance/hidden information, arbitrary general trigger scripting, per-turn place-then-move tempo distinct from phase-based mode, richer scoring/territory, more complex resource/ability mechanics.
5. **Mechanic restrictions to revisit**: action points disallow Go/pie/place_then_move; phases disallowed in Go; push/swap and piece resources currently piece-mode only; promotion targets non-royal only; phase/action-point combinations need more coverage.
6. **Mutation/search coverage**: recent work added goal/phase/macro operators, module mutation/crossover, rarity coverage selection and `coverage` reporting. Still fixed vocabulary; next useful steps are coverage-driven operator weights, richer module recombination, family conversion preserving mechanics, and longer empirical coverage audits.
7. **Islands**: single-machine subpopulations only; no distributed search; migration topology/tuning is basic.
8. **Criteria**: weights/threshold calibrated heuristically on builtins; human-rating datasets are sparse and linear calibration is simple.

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
