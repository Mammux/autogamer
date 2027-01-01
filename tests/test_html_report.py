import os
import re
from html.parser import HTMLParser

import pytest

from autogamer.cli import main
from autogamer.eval.evaluate import DEFAULT_WEIGHTS
from autogamer.html_report import generate_report, render_report
from autogamer.search.store import RunStore
from autogamer.rules import build_program


def _record(score, hash_, summary="test ruleset", lineage_mutation=None):
    return {
        "program_hash": hash_,
        "program": build_program(width=5, height=5, win_type="line", k=4, mode="place", max_turns=50),
        "summary": summary,
        "valid": True,
        "errors": [],
        "fidelity": "full",
        "score": score,
        "interesting": score >= 0.58,
        "duration_s": 12.3,
        "criteria": {
            "depth": {
                "score": 0.4,
                "count": 6.0,
                "frac": 0.4,
                "solved_factor": 1.0,
                "per_seed_counts": [6, 6],
                "mean_curve": [-10.0, 80.0, 130.0, 210.0, 250.0],
                "min_gain": 35.0,
            },
            "skill": {
                "band_score": 0.9,
                "win_rate": 0.8,
                "draw_rate": 0.02,
                "loss_rate": 0.18,
                "wins": 80,
                "losses": 18,
                "draws": 2,
            },
            "balance": {
                "score": 0.85,
                "raw": 0.85,
                "p0_win_rate": 0.55,
                "p1_win_rate": 0.38,
                "draw_rate": 0.07,
                "solver_forced_win": False,
            },
            "decisiveness": {"score": 0.93, "draw_rate": 0.07},
            "tension": {"score": 0.7, "games_with_trace": 40},
            "diversity": {
                "score": 0.3,
                "viable_fraction": 0.3,
                "viable_openings": [3, 3],
                "solver_optimal_fraction": None,
            },
        },
        "descriptors": {
            "board": "5x5",
            "win_type": "line",
            "k": 4,
            "mode": "place",
            "capture": None,
            "misere": False,
            "solver": {"solved": False, "value": None, "states": 20001, "reason": "cap", "optimal_actions": None},
            "strong_mean_length": 9.5,
            "random": {"draw_rate": 0.1, "mean_length": 16.0},
            "strong_games": 40,
        },
        "training": {"rounds": 16, "seeds": 2, "train_overrides": {}},
        "sample_games": [],
        "config": {
            "weights": dict(DEFAULT_WEIGHTS),
            "interesting_threshold": 0.58,
            "depth_min_gain": 35.0,
        },
    }


class _TagBalance(HTMLParser):
    VOID = {"meta", "link", "br", "hr", "img", "input", "path", "line", "circle", "stop", "polyline"}

    def __init__(self):
        super().__init__()
        self.stack = []
        self.errors = []

    def handle_starttag(self, tag, attrs):
        if tag not in self.VOID:
            self.stack.append(tag)

    def handle_startendtag(self, tag, attrs):
        pass

    def handle_endtag(self, tag):
        if tag in self.VOID:
            return
        if not self.stack or self.stack[-1] != tag:
            # allow implicit closes of <p>/<li> to be reported as errors for our template style
            self.errors.append(f"unexpected </{tag}> with stack tail {self.stack[-3:]}")
            return
        self.stack.pop()


def test_report_renders_top_ten_with_criteria_and_security(tmp_path):
    run_dir = str(tmp_path / "my-run")
    store = RunStore(run_dir)
    # 12 valid full records with distinct scores plus invalid and proxy noise
    for i in range(12):
        summary = "<script>alert(1)</script> ruleset 11" if i == 11 else f"ruleset {i:02d}"
        rec = _record(0.1 + i * 0.05, f"h{i:02d}", summary=summary)
        store.save_record(rec, parent_hash="parent00" if i == 11 else None, mutation=(
            {"type": "mutate", "changed": {"k": [3, 4], "capture": [None, "flip"]}} if i == 11 else None
        ))
    bad = _record(0.99, "bad", summary="invalid ruleset should not appear")
    bad["valid"] = False
    bad["score"] = 0.0
    store.save_record(bad)
    store.save_record(_record(0.999, "proxy", summary="proxy should not appear") | {"fidelity": "proxy"})
    store.close()

    out = generate_report(run_dir)
    assert out == os.path.join(run_dir, "report.html")
    text = open(out, encoding="utf-8").read()

    # top 10 only, sorted by score, invalid/proxy excluded
    cards = re.findall(r'<details class="result', text)
    assert len(cards) == 10
    positions = [text.index(f"ruleset {i:02d}") for i in range(11, 1, -1)]
    assert positions == sorted(positions)
    assert "ruleset 00" not in text
    assert "proxy should not appear" not in text
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in text
    assert "<script>alert(1)</script>" not in text
    # criterion explanation cards and weights
    for name in ("Depth", "Skill sensitivity", "Balance", "Decisiveness", "Tension", "Diversity"):
        assert name in text
    assert f"{round(DEFAULT_WEIGHTS['depth'] * 100)}% weight" in text
    assert f"{round(DEFAULT_WEIGHTS['skill'] * 100)}% weight" in text
    # per-result details: chart, facts, lineage, metric explanations
    assert text.count("<svg") == 10
    assert "parent00" in text
    assert "k: 3 → 4" in text
    assert "capture: none → flip" in text
    assert "stronger model wins 80%" in text
    assert "random = 0" in text
    assert "Criteria breakdown" in text
    assert text.count('class="crit-card c-') == 6
    # basic HTML tag balance
    parser = _TagBalance()
    parser.feed(text)
    assert not parser.errors, parser.errors[:3]
    assert not parser.stack, parser.stack[:5]


def test_report_empty_and_proxy_fallback(tmp_path, capsys):
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    out = generate_report(str(empty_dir))
    text = open(out, encoding="utf-8").read()
    assert "No valid evaluations in this run yet" in text
    assert "<details class=\"result" not in text

    proxy_dir = tmp_path / "only-proxy"
    store = RunStore(str(proxy_dir))
    rec = _record(0.44, "p1", summary="proxy screen ruleset")
    rec["fidelity"] = "proxy"
    store.save_record(rec)
    store.close()
    out2 = generate_report(str(proxy_dir))
    text2 = open(out2, encoding="utf-8").read()
    assert "proxy screen ruleset" in text2
    assert "no full evaluations yet" in text2

    # CLI reports missing directory cleanly
    rc = main(["report", str(tmp_path / "does-not-exist")])
    assert rc == 1
    assert "not found" in capsys.readouterr().err


def test_report_cli_writes_file(tmp_path, capsys):
    run_dir = str(tmp_path / "cli-run")
    store = RunStore(run_dir)
    store.save_record(_record(0.66, "abc123", summary="cli ruleset"))
    store.close()
    out = str(tmp_path / "out" / "leaderboard.html")
    rc = main(["report", run_dir, "--out", out, "--top", "5"])
    assert rc == 0
    printed = capsys.readouterr().out.strip()
    assert printed == out
    text = open(out, encoding="utf-8").read()
    assert "cli ruleset" in text
    assert "abc123" in text


def test_render_report_handles_missing_criteria_fields():
    rec = {
        "program_hash": "minimal",
        "summary": "minimal ruleset",
        "valid": True,
        "fidelity": "full",
        "score": 0.2,
        "criteria": {},
        "descriptors": {},
        "training": {},
        "config": {},
    }
    html_text = render_report("demo", [rec], {"run_name": "demo", "full": 1, "valid_full": 1})
    assert "minimal ruleset" in html_text
    assert "No learning curve recorded" in html_text
    assert "Score 0.00 of 1" in html_text or "0.00" in html_text
