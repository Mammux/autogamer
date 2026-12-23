"""Command-line interface."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import webbrowser
from typing import Any

import torch

from autogamer import __version__
from autogamer.engine import compile_rules
from autogamer.eval.evaluate import evaluate_ruleset, full_config, proxy_config
from autogamer.html_report import generate_report
from autogamer.report import format_game, format_record, format_show_table
from autogamer.rules import (
    BUILTINS,
    Ruleset,
    ruleset_from_dict,
    ruleset_to_dict,
)
from autogamer.rules.schema import summary
from autogamer.rules.validate import structural_errors, validate_ruleset
from autogamer.search import RunStore, SearchConfig, parse_budget, run_search


def _load_ruleset(spec: str) -> Ruleset:
    if spec in BUILTINS:
        return BUILTINS[spec]
    if os.path.exists(spec):
        with open(spec) as f:
            data = json.load(f)
        return ruleset_from_dict(data)
    raise SystemExit(
        f"unknown ruleset {spec!r}: not a builtin ({', '.join(sorted(BUILTINS))}) and not a file"
    )


def _cmd_list_builtins(args: argparse.Namespace) -> int:
    for name, rs in BUILTINS.items():
        print(f"{name:22s} {summary(rs)}")
    return 0


def _cmd_validate(args: argparse.Namespace) -> int:
    rs = _load_ruleset(args.ruleset)
    errs = structural_errors(rs)
    print(summary(rs))
    print(json.dumps(ruleset_to_dict(rs), indent=2))
    if errs:
        print("structural errors:")
        for e in errs:
            print(" -", e)
        return 1
    ok, verrs, stats = validate_ruleset(rs, playouts=args.playouts, seed=args.seed)
    print(f"valid={ok} errors={verrs}")
    print(json.dumps(stats, indent=2))
    return 0 if ok else 1


def _cmd_eval(args: argparse.Namespace) -> int:
    rs = _load_ruleset(args.ruleset)
    if args.fidelity == "proxy":
        cfg = proxy_config()
    else:
        cfg = full_config()
    if args.rounds is not None:
        cfg.rounds = args.rounds
    if args.seeds is not None:
        cfg.seeds = args.seeds
    if args.games is not None:
        cfg.games_anchor = args.games
        cfg.games_ladder = args.games
        cfg.games_gap = args.games
        cfg.games_strong = args.games
    if args.no_solver:
        cfg.use_solver = False
    cfg.seed_base = args.seed
    model_dir = os.path.join(args.out, "models") if args.out else None
    t0 = time.time()
    rec = evaluate_ruleset(
        rs,
        cfg,
        save_games=True,
        model_dir=model_dir,
        progress=(lambda msg: print(msg, file=sys.stderr)) if args.verbose else None,
    )
    elapsed = time.time() - t0
    if args.out:
        os.makedirs(args.out, exist_ok=True)
        path = os.path.join(args.out, f"{rec['ruleset_hash']}.json")
        with open(path, "w") as f:
            json.dump(rec, f, indent=2)
        print(f"saved report: {path}", file=sys.stderr)
    if args.json:
        print(json.dumps(rec))
    else:
        print(format_record(rec, detailed=True))
        print(f"elapsed: {elapsed:.1f}s")
    return 0


def _cmd_benchmark(args: argparse.Namespace) -> int:
    cfg = proxy_config() if args.fidelity == "proxy" else full_config()
    cfg.seed_base = args.seed
    records: list[dict[str, Any]] = []
    for name, rs in BUILTINS.items():
        t0 = time.time()
        rec = evaluate_ruleset(rs, cfg, save_games=args.fidelity == "full")
        rec["benchmark_name"] = name
        records.append(rec)
        print(
            f"{name:22s} {time.time() - t0:5.1f}s score={rec['score']:.3f}",
            file=sys.stderr,
            flush=True,
        )
    records.sort(key=lambda r: r.get("score", 0.0), reverse=True)
    print(format_show_table(records))
    if args.out:
        os.makedirs(args.out, exist_ok=True)
        path = os.path.join(args.out, f"benchmark-{args.fidelity}.json")
        with open(path, "w") as f:
            json.dump(records, f)
        print(f"saved benchmark: {path}", file=sys.stderr)
    return 0


def _cmd_report(args: argparse.Namespace) -> int:
    try:
        path = generate_report(args.run_dir, out_path=args.out, top=args.top)
    except FileNotFoundError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    print(path)
    if args.open:
        webbrowser.open("file://" + os.path.abspath(path))
    return 0


def _cmd_search(args: argparse.Namespace) -> int:
    budget = parse_budget(args.budget)
    out_dir = args.out or os.path.join("runs", time.strftime("run-%Y%m%d-%H%M%S"))
    cfg = SearchConfig(budget_seconds=budget, seed=args.seed)
    cfg.proxy_config.seed_base = args.seed
    cfg.full_config.seed_base = args.seed
    if args.promote_threshold is not None:
        cfg.promote_threshold = args.promote_threshold
    if args.max_candidates is not None:
        cfg.max_candidates = args.max_candidates
    if args.builtins:
        cfg.builtins = [b.strip() for b in args.builtins.split(",") if b.strip()]
    print(f"search run: {out_dir} (budget {budget:.0f}s, seed {args.seed})", file=sys.stderr)
    result = run_search(out_dir, cfg, progress=lambda msg: print(msg, file=sys.stderr, flush=True))
    print(f"done in {result['elapsed_seconds']:.1f}s: "
          f"+{result['new_evaluations']['proxy']} proxy, +{result['new_evaluations']['full']} full, "
          f"archive bins={result['archive_bins']}")
    store = RunStore(out_dir)
    top = store.top(args.top, fidelity="full")
    print(format_show_table(top))
    store.close()
    return 0


def _cmd_show(args: argparse.Namespace) -> int:
    store = RunStore(args.run_dir)
    fidelity = None if args.fidelity == "any" else args.fidelity
    recs = store.records(fidelity=fidelity, valid_only=args.valid_only)
    # de-duplicate across fidelities, preferring full
    best_by_hash: dict[str, dict[str, Any]] = {}
    for r in recs:
        h = r["ruleset_hash"]
        cur = best_by_hash.get(h)
        if cur is None or (r.get("fidelity") == "full" and cur.get("fidelity") != "full"):
            best_by_hash[h] = r
    recs = sorted(best_by_hash.values(), key=lambda r: r.get("score", 0.0), reverse=True)
    if args.top:
        recs = recs[: args.top]
    print(f"run: {args.run_dir}  (proxy={store.count('proxy')}, full={store.count('full')})")
    print(format_show_table(recs))
    if args.hash:
        rec = store.record_for(args.hash)
        if rec is None:
            print(f"no record for {args.hash}", file=sys.stderr)
            return 1
        print()
        print(format_record(rec))
        lin = store.lineage(args.hash)
        if lin:
            print(f"lineage: parent={lin['parent_hash']} mutation={json.dumps(lin['mutation'])}")
    store.close()
    return 0


def _cmd_replay(args: argparse.Namespace) -> int:
    store = RunStore(args.run_dir)
    rec = store.record_for(args.hash)
    if rec is None:
        print(f"no record for {args.hash}", file=sys.stderr)
        return 1
    games = rec.get("sample_games", [])
    print(format_record(rec, detailed=False))
    if not games:
        print("\nno saved sample games for this hash (only full evaluations save games)")
        store.close()
        return 0
    idx = args.index % len(games)
    game = games[idx]
    rs = ruleset_from_dict(rec["ruleset"])
    compiled = compile_rules(rs)
    print(f"\nsample game {idx + 1}/{len(games)}:")
    print(format_game(compiled, game, show_boards=not args.moves_only))
    store.close()
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="autogamer", description="Explore board-game rulesets with small self-play models.")
    p.add_argument("--version", action="version", version=__version__)
    sub = p.add_subparsers(dest="command", required=True)

    sp = sub.add_parser("list-builtins", help="list the hand-written seed rulesets")
    sp.set_defaults(func=_cmd_list_builtins)

    sp = sub.add_parser("validate", help="validate a ruleset and print random-playout stats")
    sp.add_argument("ruleset")
    sp.add_argument("--playouts", type=int, default=16)
    sp.add_argument("--seed", type=int, default=0)
    sp.set_defaults(func=_cmd_validate)

    sp = sub.add_parser("eval", help="fully evaluate one ruleset")
    sp.add_argument("ruleset", help="builtin name or path to a ruleset JSON file")
    sp.add_argument("--fidelity", choices=["full", "proxy"], default="full")
    sp.add_argument("--rounds", type=int, default=None)
    sp.add_argument("--seeds", type=int, default=None)
    sp.add_argument("--games", type=int, default=None, help="override all arena game counts")
    sp.add_argument("--seed", type=int, default=0)
    sp.add_argument("--no-solver", action="store_true")
    sp.add_argument("--out", default=None, help="directory for report JSON and saved final models")
    sp.add_argument("--json", action="store_true")
    sp.add_argument("--verbose", action="store_true")
    sp.set_defaults(func=_cmd_eval)

    sp = sub.add_parser("benchmark", help="evaluate all builtin rulesets and print a ranking table")
    sp.add_argument("--fidelity", choices=["full", "proxy"], default="proxy")
    sp.add_argument("--seed", type=int, default=0)
    sp.add_argument("--out", default=None, help="directory for the benchmark JSON")
    sp.set_defaults(func=_cmd_benchmark)

    sp = sub.add_parser("search", help="run a time-budgeted ruleset evolution search")
    sp.add_argument("--budget", default="5m", help="e.g. 90s, 10m, 2h")
    sp.add_argument("--out", default=None, help="run directory (reuse to resume/add budget)")
    sp.add_argument("--seed", type=int, default=0)
    sp.add_argument("--top", type=int, default=10)
    sp.add_argument("--promote-threshold", type=float, default=None)
    sp.add_argument("--max-candidates", type=int, default=None)
    sp.add_argument("--builtins", default=None, help="comma-separated subset of builtin seed rulesets")
    sp.set_defaults(func=_cmd_search)

    sp = sub.add_parser("report", help="generate a standalone HTML leaderboard page for a run")
    sp.add_argument("run_dir")
    sp.add_argument("--out", default=None, help="output HTML path (default: <run_dir>/report.html)")
    sp.add_argument("--top", type=int, default=10, help="number of top full evaluations to show")
    sp.add_argument("--open", action="store_true", help="open the generated report in the browser")
    sp.set_defaults(func=_cmd_report)

    sp = sub.add_parser("show", help="show the archive of a search run")
    sp.add_argument("run_dir")
    sp.add_argument("--top", type=int, default=20)
    sp.add_argument("--fidelity", choices=["full", "proxy", "any"], default="full")
    sp.add_argument("--hash", default=None, help="also print full details for this ruleset hash")
    sp.add_argument("--all", dest="valid_only", action="store_false", help="include invalid records")
    sp.set_defaults(func=_cmd_show)

    sp = sub.add_parser("replay", help="replay a saved sample game from a run")
    sp.add_argument("run_dir")
    sp.add_argument("hash")
    sp.add_argument("--index", type=int, default=0)
    sp.add_argument("--moves-only", action="store_true")
    sp.set_defaults(func=_cmd_replay)
    return p


def main(argv: list[str] | None = None) -> int:
    torch.set_num_threads(1)
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
