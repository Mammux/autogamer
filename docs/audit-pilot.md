# Search audit pilot — 2026-12-26

Command: `autogamer search --budget 5m --seed 1 --workers 2 ...` on the local CPU
(`runs/audit-pilot/`), audited with `autogamer audit <run_dir>`.

The four configurations ran concurrently, so all four paid for evaluating the same 13
classic builtin seeds (`cache_hits=0`); this is a pilot, not a clean comparison of
steady-state throughput. Budgets overran by about 5–20% due to in-flight evaluations.

| config | proxy (valid/invalid) | full (valid) | promoted | wall | interesting full | full mean / max | core coverage | distinct features | families | archive bins | lineage with parent |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|
| baseline | 25 (25/0) | 6 (6) | 6 | 314.9s | 4/6 (66.7%) | 0.577 / 0.651 | 23/44 (52.3%) | 36 | classic 24, go 1 | 5 | 11 |
| exploration | 36 (34/2) | 9 (9) | 9 | 326.1s | 3/9 (33.3%) | 0.539 / 0.621 | **27/44 (61.4%)** | **46** | classic 28, go 4, pieces 2 | 8 | 19 |
| islands (4) | 13 (13/0) | 12 (12) | 12 | 358.5s | 4/12 (33.3%) | 0.515 / 0.718 | 13/44 (29.5%) | 18 | classic 13 | **12** | 0 |
| module-heavy | 22 (22/0) | 7 (7) | 7 | 315.2s | 4/7 (57.1%) | **0.604 / 0.750** | 14/44 (31.8%) | 20 | classic 22 | 6 | 9 |

Config deltas:
- **exploration**: `novelty_prob=0.25`, `coverage_prob=0.25`, `novelty_weight=0.05`, `crossover_prob=0.08`.
- **islands**: `islands=4`, `migration_every=5`, `migration_count=1`.
- **module-heavy**: `module_mutation_prob=0.35`, `module_crossover_prob=0.75`, `crossover_prob=0.10`.

## Findings

1. **Five minutes is mostly seed warm-up.** Every config evaluates the 13 classic builtins
   first (13 seed attempts); most full evaluations are seeded builtins. Islands spent its
   whole run on 13 proxies + 12 full seed evaluations and evaluated zero mutations, so it
   had no lineage and never triggered a migration.
2. **Exploration-heavy settings gave the best rule-space coverage** (27/44 core features,
   46 distinct features, 23 mutations evaluated vs 12 in baseline), including first
   reaches into Go and piece families. It traded a little mean full score (0.539 vs
   0.577) and interesting-rate on this tiny sample for breadth.
3. **Module-heavy search found the single best full score** (0.750: 4×4 3-in-row misère
   with flip capture, 0.726 second variant) and module mutations gave 2 fulls from 4
   attempts, but it had the narrowest coverage (31.8%) because most time went to module
   rewrites rather than family/topology exploration.
4. **Islands need longer budgets or cheaper seeding.** Four islands × separate seed pools
   multiplied initial full evaluations (12 fulls) and starved mutation/migration; per-island
   seed handling and migration checks need tuning before using islands for short searches.
5. **Operator utilization is sparse in 5 minutes.** Beyond seeds, only a handful of
   operators got attempts (`capture`, `module`, `directions`, `convert_family`,
   `objective_expr`, ...). Many mechanics remain unreached: action points, phases, goal
   zones, territory, scoring, pie, cooldown/limited uses, displacement, royal check.
   No crashes occurred; only 2 invalid mutations (one initial-terminal, one immediate-win).
6. **Family conversion is still rare.** `convert_family` had 1 attempt in baseline and 5 in
   exploration; Go/piece candidates came mostly from exploration's broader sampling.

## Recommendations / next steps

- Use longer runs for real audits (e.g. 15–30 min per config) and run configs sequentially
  with a shared warmed cache (or pre-seed the cache once) to remove duplicated seed work.
- Consider making the default search more exploration-heavy (or schedule novelty/coverage
  to rise after seed warm-up) and reduce per-island seed full evaluations.
- Revisit island migration cadence/seed policy before relying on islands in short budgets.
- Add topology and other unreached mechanics to coverage expectations (topology was added
  after this pilot; `topology:hex` / `topology:graph` are now searchable via mutation).
- Track operator attempts separately from lineage so invalid/duplicate proposals that never
  produce records are visible in the audit.
