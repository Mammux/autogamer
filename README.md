# autogamer

An application for exploring a solution space of simple board-game rulesets in the vein of
tic-tac-toe. Each candidate ruleset is trained from scratch with a small no-search self-play
network, then scored on criteria meant to capture what makes a game interesting for humans:

1. **Depth** — how many training rounds keep making the model stronger.
2. **Skill sensitivity** — how often a better-trained model beats a less-trained one (ideally
   70–90% of games, with draws reported separately).
3. **Supporting criteria** — balance between seats, decisiveness, tension, and opening diversity
   that keep rulesets from collapsing into forced wins, draw-fests, or luck boxes.

Promising rulesets are mutated and re-evaluated in an evolution loop with a quality-diversity
archive, cached evaluations, and saved artifacts (rulesets, metric curves, sample games).

## Status

Under construction. See `autogamer/` and `tests/`.

## Development

```bash
python3 -m venv .venv
.venv/bin/pip install -e '.[dev]'
.venv/bin/pytest
```
