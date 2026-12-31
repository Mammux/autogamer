# Step 4 A/B — dedup, behavior-bin novelty and topology exploration

Controlled 15-minute A/B on the post-PR-#4 code (same seed 1, 4 workers each,
separate cold caches, concurrent). Top-3 full candidates from each run were
verified afterward with the same held-out `verify_config`.

- **prev**: new reliability settings with diversity knobs disabled
  (`bin_novelty_bonus=0`, `top_duplicate_penalty=0`, `topology_explore_boost=0`).
- **step4**: defaults `bin_novelty_bonus=0.06`, `top_duplicate_penalty=0.04`,
  `target_non_square_share=0.20`, `topology_explore_boost=2.0`, plus Go/piece
  symmetry dedup keys and graph resize support. (The A/B run used a prototype
  that canonicalized special hashes; the final implementation keeps authored
  program identity unchanged and applies symmetry dedup only to search/audit
  keys, preserving builtin golden hashes.)

## Results

| metric | prev | step4 | change |
|---|---:|---:|---:|
| proxies evaluated | 223 | 270 | **+21%** |
| full evaluations | 50 | 63 | +26% |
| unique programs | 223 | 269 | **+21%** |
| archive bins (full) | 46 | 53 | **+15%** |
| proxy→full correlation | .186 | **.347** | **+87%** |
| families (classic / go / pieces) | 191 / 18 / 14 | 212 / 35 / 22 | more balanced |
| topologies (square / hex / graph) | 192 / 26 / 5 | 211 / 52 / 6 | hex doubled; non-square 13.9%→21.6% |
| core coverage / distinct features | 41/44 / 62 | 43/44 / 64 | +2 each |
| full LCB mean / max | .469 / .610 | .426 / .584 | lower by stricter diversity mix |
| full point mean / max | .576 / .741 | .558 / .766 | mean −.018, max +.025 |
| interesting fulls (LCB ≥ .58) | 5 | 1 | stricter LCB + harder games |
| top-3 verified scores | .507 / .498 / .436 | **.519** / .487 / .416 | best +.012 (hex game) |
| top-3 verified mean | .480 | .474 | ≈ flat |
| mean full→verified drop | −.125 | **−.103** | slightly better calibrated |
| raw top-10 duplicate bins | 1 | 2 | penalty affects final best/auto-verify, not raw listing |

## Interpretation

- **Clear diversity/breadth wins:** +21% proxies and unique programs, +15% archive
  bins (reversing the previous drop from 66→46), proxy→full correlation +87%,
  Go/pieces and hex exploration all up, and coverage back up to 43/44.
- **Topology effect is measurable:** hex share doubled (26→52) and non-square
  programs reached 21.6% after the 20% target boost; graph candidates remain rare
  (6) because graph rules are harder to keep valid/viable.
- **Quality is roughly flat, with a better verified peak:** verified top-1 improved
  .507→.519 (a hex connection/expression game), top-3 mean was essentially
  unchanged, and full→verified overconfidence edged down. Mean point score dipped
  slightly because more search budget went to diverse/topology/special games.
- **Remaining gap:** raw top-10 listing still shows duplicate behavior bins because
  the duplicate penalty is used for final best/auto-verify selection, not for the
  raw score display in `show`/audit top lists. Applying a diversity-adjusted ranking
  to presentation (or canonical behavior dedup across bins) is a natural follow-up.

Tests added for Go/piece symmetry keys, graph resize remapping, and preserved
builtin canonical hashes; full suite re-run in the PR.
