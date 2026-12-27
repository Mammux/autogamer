# Long search audit — 2h before/after (2026-12-26)

Both runs used the same command/config and separate cold caches:

```powershell
autogamer search --budget 2h --seed 1 --workers 4 --out runs/audit-long/<before|after> --cache runs/audit-long/cache-<name>.sqlite
autogamer audit runs/audit-long/<before|after> --out ... --json
```

CPU only, default `SearchConfig`. Before: 7218.4 s; after: 7213.9 s.

## Improvements made after the before-run audit

1. **Adaptive operator weights kept from saturating/collapsing** (`autogamer/search/loop.py`):
   weight cap `3.0` (was `5.0`), floor `0.35` (was `0.1`), decay only on invalid or
   `< 0.15` results (was `< promote_threshold - 0.15 = 0.35`, which penalised Go/piece
   families), and 10% of proposals use uniform base operator weights
   (`uniform_explore_prob=0.10`).
2. **Cheap viability prefilter** (`rules/search_mutate.py:program_quick_viable`): rejects
   already-terminal starts, no-legal-action starts, and first-player immediate wins before
   proxy evaluation; also applied to random restarts. Evaluation worker still does full
   validation.
3. **Piece push legality fix** (`engine/game.py`, `play_page.py`): an action reachable from
   multiple piece patterns with different push destinations now uses the same effect for
   legal-action filtering as for application, removing the `illegal push destination`
   evaluation errors.
4. **Coverage/audit fixes**: `initial:pieces` now derived from `initial_pieces`; audit adds
   proxy/full correlation, operator weight stats (cap/floor/saturation) and normalized
   operator attempt entropy.

## Headline before/after

| metric | before | after | change |
|---|---:|---:|---:|
| proxy evaluations (valid / invalid) | 1044 (992 / 52) | 1534 (1526 / 8) | +47% evals; validity 95.0% → 99.5% |
| full evaluations (valid) | 546 (546) | 759 (759) | +39% |
| unique valid programs | 992 | 1526 | +54% |
| archive bins | 407 | 538 | +32% |
| families (valid programs) | classic 827, go 106, pieces 59 | classic 867, go 184, pieces 475 | pieces 8×, go 1.7× |
| core coverage / distinct features | 44/44, 69 | 44/44, 69 | saturated |
| full mean / median / max | 0.574 / 0.602 / 0.786 | 0.571 / 0.591 / 0.977 | mean ≈same, peak +24% |
| full >= 0.58 (interesting) | 316 / 546 (57.9%) | 403 / 759 (53.1%) | +27% count, −4.8pp rate |
| criteria means (depth/bal/dec/tension/div) | .28/.57/.99/.68/.35 | .36/.49/.98/.67/.42 | depth +.08, diversity +.07, balance −.08 |
| operator weight mean / max / at cap | 2.88 / 5.00 / 10 of 34 | 2.48 / 3.00 / 19 of 36 | saturated high weights eliminated |
| operator attempt entropy (normalized) | 0.817 | 0.852 | more even operator mix |
| proxy/full score correlation | 0.114 | 0.014 | proxy remains a weak predictor |

## Family-level full results

| family | before n / mean / max / >=0.58 | after n / mean / max / >=0.58 |
|---|---|---|
| classic | 492 / 0.593 / 0.787 / 62.8% | 452 / 0.551 / 0.766 / 45.8% |
| go | 41 / 0.350 / 0.672 / 9.8% | 74 / 0.366 / 0.742 / 10.8% |
| pieces | 13 / 0.534 / 0.683 / 23.1% | 233 / 0.675 / 0.977 / 80.7% |

Operator attempts shifted accordingly: `convert_family` 55 → 267, `piece_moves` 3 → 78,
`piece_layout` 1 → 51, `piece_objective` 1 → 47, `promotion` 1 → 30, `macro_pieces` 0 → 7,
`go_komi` 2 → 8; Go-specific operators remain modest.

## Verdict

**Clear wins:** candidate throughput (+47% evals), validity (99.5% vs 95.0%, no evaluation
errors), family balance (pieces 59 → 475 programs), archive breadth (+32% bins), absolute
number of interesting full games (+27%), peak score (0.786 → 0.977, a piece ruleset with
resources), and operator balance (entropy 0.817 → 0.852, no weights pinned at 5.0).

**Trade-offs / regressions to watch:** overall interesting *rate* fell 57.9% → 53.1% because
piece/Go volume grew while classic hit rate fell (62.8% → 45.8% classic fulls); overall mean
is essentially flat (−0.003) and median slightly lower; balance criterion mean dropped.
The 0.977 top game comes from the reduced `piece_config` profile (8 rounds, 2 seeds), so it
should be checked with `autogamer verify` before treating it as a headline game. Proxy/full
score correlation is still very low (0.014), so proxy promotion remains noisy.

**Next tuning ideas:** per-family promotion/exploration quotas or a slightly higher promotion
bar for weak families, keeping the operator-weight cap/floor but tuning `uniform_explore_prob`,
and checking top candidates with `verify`. The long-run audit command and both run directories
(`runs/audit-long/before`, `runs/audit-long/after`, gitignored) are retained locally for follow-up.

## Verification of the 0.977 top game

`autogamer verify runs/audit-long/after --top 1` re-evaluated hash `5d4188a854294470`
(`3x4 territory-goal pieces=[A,B,C,D] ... resources=[D(cd=2)]`) with the deeper
`verify_config` (24 rounds, 3 seeds, 48/48/96/24 network, 32–56 arena games):

- **Full score: 0.977 → verified score: 0.523 (delta −0.454), no longer above the 0.58
  interesting threshold.**
- Full-profile depth credited 7/7 improving rounds; verified depth credits only 5 (robust
  over 3 seeds) and scores 0.217.
- Full-profile balance showed 50/50 seat split; verified strong play is heavily seat-biased
  (X 18.5% wins, O 79.8% wins) → balance 0.376.
- Verified skill win rate is 61.9% (223W/98L/39D across 360 gap games), below the 70–90%
  target band → skill criterion 0.
- Decisiveness (.982), tension (.856) and diversity (.463) remain reasonable; utilization
  multiplier stays 1.0.

The 0.977 result was therefore a small-profile (8 rounds, 2 seeds, 32-channel) overestimate.
This confirms the earlier caveat about reduced piece profiles and argues for verifying
piece/Go finalists explicitly (or using deeper profiles for high-scoring special-family
candidates) before promoting them as headline games. The verify run is cached in
`runs/audit-long/cache-verify.sqlite` and the verified record is stored in the run database.

Also fixed a Windows console crash while printing verification tables: `main()` now configures
stdout/stderr with `errors="replace"` so Unicode arrows/checks do not raise
`UnicodeEncodeError` on cp1252 consoles.

## Follow-up changes after verification

- **Auto-verify special finalists in CLI search**: `--verify-special N` (default 1) verifies
  the top N piece/Go full results with score >= `--verify-special-threshold` (default 0.75)
  after the search loop, stores verified records, and records full→verified deltas in
  `last_result.auto_verified`/audit output. `SearchConfig.verify_special_top` defaults to 0
  for programmatic/tiny runs.
- **Family share cap**: `SearchConfig.max_special_share` (default 0.30; CLI
  `--max-special-share`) limits evaluated piece/Go candidates so classic search keeps at
  least ~70% of candidates instead of the after-run's 43% special share.
- **Operator base-weight boosts** for high-yield but under-tried operators (`regions`,
  `resources`, `displacement`, `promotion`, `piece_set`, `check_layout/objective`,
  `check_toggle`, Go objective/ko/komi/suicide/passes, graph edges/terminals), and a small
  reduction of `convert_family` base weight (2.5 → 2.0) to moderate family churn.
- `verify_run(..., hashes=..., families=..., min_score=...)` now supports narrowed
  verification candidate sets and is used by auto-verification.
- A 5-minute smoke run (`runs/audit-changes/pilot`, 62 proxies / 20 fulls, 100% valid,
  top classic 0.691) confirmed the capped/boosted search works end-to-end; no special
  candidate reached the 0.75 auto-verify threshold in that short smoke.
- Tests: auto-verification of a special finalist (tiny `simple_chess` search) passes; device/
  verify/search/mutation/topology test groups pass before the full-suite rerun.
