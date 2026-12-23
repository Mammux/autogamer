import json

import numpy as np

from autogamer.rules import (
    BUILTINS,
    Ruleset,
    canonical_key,
    canonical_ruleset,
    mutate,
    normalize,
    propose_mutation,
    random_ruleset,
    ruleset_from_dict,
    ruleset_hash,
    ruleset_to_dict,
    structural_errors,
)
from autogamer.rules.geometry import initial_bitboards, line_window_masks
from autogamer.rules.validate import structural_errors as validate_structural
from autogamer.rules.schema import summary
from autogamer.rules import (
    PlayerRules,
    canonical_key as ckey,
    effective_player_rules,
    is_asymmetric,
    with_player_rules,
)


def test_builtins_are_structurally_valid():
    for name, rs in BUILTINS.items():
        errs = validate_structural(rs)
        assert errs == [], f"{name}: {errs}"


def test_normalize_drops_irrelevant_fields():
    rs = Ruleset(
        width=3,
        height=3,
        win_type="line",
        k=3,
        directions=("v", "h", "h"),
        movement="slide",
        mode="place",
        max_turns=18,
    )
    n = normalize(rs)
    assert n.directions == ("h", "v")
    assert n.movement is None


def test_roundtrip_dict():
    rs = BUILTINS["custodian_4x4"]
    assert ruleset_from_dict(ruleset_to_dict(rs)) == rs
    d = ruleset_to_dict(rs)
    d["extra"] = 1
    try:
        ruleset_from_dict(d)
    except ValueError:
        pass
    else:
        raise AssertionError("unknown fields should be rejected")


def test_canonical_dedupes_symmetries():
    a = BUILTINS["tic_tac_toe"]
    # mirror + rotate a blocked-cell ruleset
    rs1 = Ruleset(width=4, height=4, k=3, blocked=(5, 10), mode="place", max_turns=32)
    rs2 = Ruleset(width=4, height=4, k=3, blocked=(5, 10), mode="place", max_turns=32)
    assert canonical_key(rs1) == canonical_key(rs2)
    assert ruleset_hash(a) == ruleset_hash(
        Ruleset(width=3, height=3, k=3, directions=("d2", "h", "v", "d1"), mode="place", max_turns=18)
    )


def test_canonical_blocked_cells_and_directions():
    # rotate 4x4 90 degrees: cell (1,0)=1 -> (3,1), row-major index 7
    rs1 = Ruleset(width=4, height=4, k=3, blocked=(1,), directions=("h",), mode="place", max_turns=32)
    rs2 = Ruleset(width=4, height=4, k=3, blocked=(7,), directions=("v",), mode="place", max_turns=32)
    assert canonical_key(rs1) == canonical_key(rs2)


def test_canonical_handles_non_square_transpose():
    rs1 = Ruleset(width=3, height=4, k=3, blocked=(1,), directions=("h",), mode="place", max_turns=24)
    rs2 = Ruleset(width=4, height=3, k=3, blocked=(4,), directions=("v",), mode="place", max_turns=24)
    assert canonical_key(rs1) == canonical_key(rs2)
    assert canonical_ruleset(rs1).width in (3, 4)


def test_mutations_produce_valid_or_none():
    rng = np.random.default_rng(0)
    base = BUILTINS["tic_tac_toe"]
    seen = set()
    for _ in range(100):
        cand = propose_mutation(base, rng)
        if cand is None:
            continue
        assert structural_errors(cand) == []
        seen.add(canonical_key(cand))
    assert len(seen) > 5


def test_random_rulesets() -> None:
    rng = np.random.default_rng(1)
    for _ in range(40):
        rs = random_ruleset(rng)
        assert structural_errors(rs) == []


def test_asymmetric_rules_roundtrip_and_summary():
    rs = BUILTINS["unequal_lines_5x5"]
    assert is_asymmetric(rs)
    assert rs.p0_rules is not None and rs.p1_rules is not None
    assert rs.p0_rules.k == 4 and rs.p1_rules.k == 5
    d = ruleset_to_dict(rs)
    assert "p0_rules" in d and "p1_rules" in d
    rs2 = ruleset_from_dict(d)
    assert rs2 == rs
    assert "asym:" in summary(rs) and "goal X=" in summary(rs)
    # symmetric rulesets still omit the nested fields and keep their shape
    ttt = ruleset_to_dict(BUILTINS["tic_tac_toe"])
    assert "p0_rules" not in ttt and "p1_rules" not in ttt
    assert effective_player_rules(rs, 1).k == 5


def test_canonicalization_preserves_player_identity_and_setup():
    # rotation maps X's horizontal goal to a vertical one for both players
    a = with_player_rules(
        Ruleset(width=4, height=4, mode="place", max_turns=32),
        PlayerRules(k=3, directions=("h",), placement="any"),
        PlayerRules(k=4, directions=("h",), placement="any"),
    )
    b = with_player_rules(
        Ruleset(width=4, height=4, mode="place", max_turns=32),
        PlayerRules(k=3, directions=("v",), placement="any"),
        PlayerRules(k=4, directions=("v",), placement="any"),
    )
    assert ckey(a) == ckey(b)
    # swapping which player has the easier goal is a different game
    swapped = with_player_rules(
        Ruleset(width=4, height=4, mode="place", max_turns=32),
        PlayerRules(k=4, directions=("h",), placement="any"),
        PlayerRules(k=3, directions=("h",), placement="any"),
    )
    assert ckey(a) != ckey(swapped)

    # initial corners are labelled: a rotated blocker next to the other corner is different
    c1 = Ruleset(
        width=3, height=3, blocked=(1,), k=3, mode="both", movement="step",
        initial="corners", max_turns=18,
    )
    c2 = Ruleset(
        width=3, height=3, blocked=(7,), k=3, mode="both", movement="step",
        initial="corners", max_turns=18,
    )
    assert ckey(c1) != ckey(c2)
    # gravity orientation matters too: blocked at (1,0) vs its 90-degree rotation
    g1 = Ruleset(
        width=4, height=4, blocked=(1,), k=3, mode="place", placement="gravity", max_turns=32
    )
    g2 = Ruleset(
        width=4, height=4, blocked=(7,), k=3, mode="place", placement="gravity", max_turns=32
    )
    assert ckey(g1) != ckey(g2)


def test_asymmetric_mutation_and_random_sampling():
    rng = np.random.default_rng(3)
    base = BUILTINS["four_in_row_5x5"]
    found_asym = False
    for _ in range(150):
        cand = propose_mutation(base, rng)
        if cand is None:
            continue
        assert structural_errors(cand) == []
        if is_asymmetric(cand):
            found_asym = True
    assert found_asym
    asym_count = 0
    for _ in range(80):
        rs = random_ruleset(rng)
        assert structural_errors(rs) == []
        if is_asymmetric(rs):
            asym_count += 1
    assert asym_count > 0


def test_simple_chess_builtin_and_piece_roundtrip():
    rs = BUILTINS["simple_chess"]
    assert structural_errors(rs) == []
    assert rs.mode == "pieces" and rs.win_type == "royal"
    assert len(rs.pieces) == 6 and len(rs.initial_pieces) == 32
    assert rs.repetition_limit is None
    d = ruleset_to_dict(rs)
    assert d["mode"] == "pieces" and len(d["pieces"]) == 6 and len(d["initial_pieces"]) == 32
    assert d["repetition_limit"] is None
    assert ruleset_from_dict(d) == rs
    assert "royal-capture" in summary(rs) and "mode=pieces" in summary(rs)
    # classic rulesets still serialize without the new fields
    ttt = ruleset_to_dict(BUILTINS["tic_tac_toe"])
    assert "pieces" not in ttt and "initial_pieces" not in ttt and "repetition_limit" not in ttt
    assert ruleset_hash(rs) == ruleset_hash(ruleset_from_dict(d))


def test_piece_grammar_validation():
    from autogamer.rules import MovePattern, PieceDef
    from autogamer.rules.validate import structural_errors as errs_of

    def base(**kw):
        defaults = dict(
            width=4,
            height=4,
            mode="pieces",
            win_type="royal",
            repetition_limit=None,
            pieces=(
                PieceDef("K", (MovePattern(steps=((1, 0), (0, 1), (-1, 0), (0, -1))),), royal=True),
            ),
            initial_pieces=((0, 0, "K"), (1, 15, "K")),
            max_turns=32,
        )
        defaults.update(kw)
        return Ruleset(**defaults)

    assert errs_of(base()) == []
    assert any("piece" in e for e in errs_of(Ruleset(width=4, height=4, mode="pieces", max_turns=32)))
    assert any("mode=pieces" in e for e in errs_of(base(mode="place")))
    # piece mode normalizes away repetition draws rather than keeping a limit
    assert normalize(base(repetition_limit=3)).repetition_limit is None
    assert any("royal" in e for e in errs_of(base(pieces=(PieceDef("Q", (MovePattern(rays=((1, 0),)),)),))))
    assert any("duplicate" in e for e in errs_of(base(pieces=(
        PieceDef("K", (MovePattern(steps=((1, 0),)),), royal=True),
        PieceDef("K", (MovePattern(steps=((0, 1),)),)),
    ))))
    assert any("unknown piece" in e for e in errs_of(base(initial_pieces=((0, 0, "K"), (1, 15, "Q")))))
    assert any("share a cell" in e for e in errs_of(base(initial_pieces=((0, 0, "K"), (1, 0, "K")))))
    assert any("blocked" in e for e in errs_of(base(blocked=(0,))))
    assert any("zero" in e or "pattern" in e for e in errs_of(base(pieces=(
        PieceDef("K", (MovePattern(steps=((0, 0),)),), royal=True),
    ))))
    assert any("capture" in e for e in errs_of(base(pieces=(
        PieceDef("K", (MovePattern(steps=((1, 0),), capture="bogus"),), royal=True),
    ))))


def test_piece_canonicalization_preserves_layout_orientation():
    from autogamer.rules import MovePattern, PieceDef

    rs = Ruleset(
        width=4,
        height=4,
        mode="pieces",
        pieces=(
            PieceDef("K", (MovePattern(steps=((1, 0), (0, 1), (-1, 0), (0, -1))),), royal=True),
            PieceDef("R", (MovePattern(rays=((1, 0), (-1, 0), (0, 1), (0, -1))),)),
        ),
        initial_pieces=((0, 0, "K"), (0, 6, "R"), (1, 15, "K")),
        max_turns=32,
        repetition_limit=None,
    )
    # piece layouts keep their authored orientation (important for display)
    assert canonical_ruleset(rs) == normalize(rs)
    assert ruleset_hash(rs) == ruleset_hash(
        Ruleset(
            width=4,
            height=4,
            mode="pieces",
            pieces=(
                PieceDef("R", (MovePattern(rays=((1, 0), (-1, 0), (0, 1), (0, -1))),)),
                PieceDef("K", (MovePattern(steps=((1, 0), (0, 1), (-1, 0), (0, -1))),), royal=True),
            ),
            initial_pieces=((1, 15, "K"), (0, 6, "R"), (0, 0, "K")),
            max_turns=32,
            repetition_limit=None,
        )
    )
    # a different initial layout has a different hash
    other = Ruleset(
        width=4,
        height=4,
        mode="pieces",
        pieces=(
            PieceDef("K", (MovePattern(steps=((1, 0), (0, 1), (-1, 0), (0, -1))),), royal=True),
            PieceDef("R", (MovePattern(rays=((1, 0), (-1, 0), (0, 1), (0, -1))),)),
        ),
        initial_pieces=((0, 0, "K"), (0, 5, "R"), (1, 15, "K")),
        max_turns=32,
        repetition_limit=None,
    )
    assert ruleset_hash(rs) != ruleset_hash(other)


def test_line_window_masks_and_initial_stones():
    rs = BUILTINS["tic_tac_toe"]
    masks = line_window_masks(rs)
    assert len(masks) == 8
    assert all(m.bit_count() == 3 for m in masks)
    p0, p1 = initial_bitboards(BUILTINS["checker_war_4x4"])
    assert p0.bit_count() == 8 and p1.bit_count() == 8
