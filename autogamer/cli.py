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
from autogamer.audit import audit_run, format_audit
from autogamer.engine import compile_rules
from autogamer.eval.calibration import (
    DEFAULT_CONFIRM_THRESHOLD,
    DEFAULT_VERIFY_SPECIAL_THRESHOLD,
)
from autogamer.eval.evaluate import (
    EvalConfig,
    evaluate_program,
    full_config,
    go_config,
    piece_config,
    proxy_config,
    verify_config,
)
from autogamer.html_report import generate_report
from autogamer.human_ratings import calibrate_weights
from autogamer.learn.device import describe_device, device_rows, resolve_device
from autogamer.play_page import generate_play_page
from autogamer.report import (
    format_benchmark_markdown,
    format_game,
    format_record,
    format_show_table,
    format_verification_summary,
    format_verification_table,
)
from autogamer.rules import BUILTINS
from autogamer.rules.program import (
    canonical_program,
    compile_program,
    program_hash,
)
from autogamer.rules.program_modules import program_summary
from autogamer.rules.program_validate import validate_program_playable
from autogamer.search import RunStore, SearchConfig, parse_budget, run_search
from autogamer.search.cache import default_cache_path
from autogamer.search.verify import verify_run


def _load_program(spec: str) -> dict[str, Any]:
    if spec in BUILTINS:
        return canonical_program(BUILTINS[spec])
    if os.path.exists(spec):
        with open(spec) as f:
            data = json.load(f)
        if isinstance(data, dict) and data.get("schema") == "autogamer.rule-ir":
            return canonical_program(data)
        raise SystemExit(
            f"{spec} is not a rule program (expected schema 'autogamer.rule-ir'); "
            "use `autogamer import-ruleset` for legacy ruleset JSON"
        )
    raise SystemExit(
        f"unknown rule program {spec!r}: not a builtin ({', '.join(sorted(BUILTINS))}) and not a file"
    )


def _cmd_list_builtins(args: argparse.Namespace) -> int:
    for name, program in BUILTINS.items():
        print(f"{name:22s} {program_summary(program)}")
    return 0


def _cmd_validate(args: argparse.Namespace) -> int:
    prog = _load_program(args.program)
    print(program_summary(prog))
    print(json.dumps(prog, indent=2, sort_keys=True))
    if getattr(args, "program", False):
        print(f"program_hash: {program_hash(prog)}")
        print(json.dumps(compile_program(prog), indent=2, sort_keys=True))
    ok, verrs, stats = validate_program_playable(
        prog, playouts=args.playouts, seed=args.seed
    )
    print(f"valid={ok} errors={verrs}")
    print(json.dumps(stats, indent=2))
    return 0 if ok else 1


def _positive_int(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"expected a positive integer, got {value!r}") from exc
    if parsed <= 0:
        raise argparse.ArgumentTypeError(f"expected a positive integer, got {value!r}")
    return parsed


_MODEL_CAPACITY_ARGS = ("channels", "emb", "hidden", "qk_dim")


def _apply_search_eval_options(cfg: EvalConfig, args: argparse.Namespace) -> None:
    sims = getattr(args, "eval_search_sims", None)
    if sims is not None:
        cfg.search_eval_sims = int(sims)
    games = getattr(args, "search_eval_games", None)
    if games is not None:
        cfg.search_eval_games = int(games)


def _apply_training_options(cfg: EvalConfig, args: argparse.Namespace) -> None:
    trainer = getattr(args, "trainer", None)
    if trainer:
        cfg.train_overrides["algorithm"] = trainer
    sims = getattr(args, "search_sims", None)
    if sims is not None:
        cfg.train_overrides["search_sims"] = int(sims)


def _apply_model_options(cfg: EvalConfig, args: argparse.Namespace) -> None:
    for name in _MODEL_CAPACITY_ARGS:
        value = getattr(args, name, None)
        if value is not None:
            cfg.train_overrides[name] = int(value)


def _apply_device_option(cfg: EvalConfig, args: argparse.Namespace) -> None:
    device = getattr(args, "device", None)
    if device:
        cfg.device = str(device)


def _device_error(cfg: EvalConfig) -> str | None:
    # "auto" never fails at validation time; each worker resolves it locally
    # (and avoids initialising CUDA in the parent before process forking).
    if str(cfg.device).strip().lower() in ("", "auto"):
        return None
    try:
        resolve_device(cfg.device)
    except (RuntimeError, ValueError) as exc:
        return str(exc)
    return None


def _cmd_devices(args: argparse.Namespace) -> int:
    requested = getattr(args, "device", None)
    for name, ok, detail in device_rows():
        status = "available" if ok else "unavailable"
        print(f"{name:5s} {status:11s} {detail}")
    try:
        selected = resolve_device(requested or "auto")
    except (RuntimeError, ValueError) as exc:
        print(f"device error: {exc}", file=sys.stderr)
        return 1
    label = "requested" if requested else "auto"
    print(f"{label} -> {describe_device(selected)}")
    return 0


def _cmd_eval(args: argparse.Namespace) -> int:
    program = _load_program(args.program)
    mode = (program.get("setup") or {}).get("mode", "place")
    if mode == "go":
        cfg = go_config(fidelity="proxy" if args.fidelity == "proxy" else "full")
    elif mode == "pieces" or (program.get("setup") or {}).get("pieces"):
        cfg = piece_config(fidelity="proxy" if args.fidelity == "proxy" else "full")
    elif args.fidelity == "proxy":
        cfg = proxy_config()
    else:
        cfg = full_config()
    _apply_training_options(cfg, args)
    _apply_model_options(cfg, args)
    _apply_search_eval_options(cfg, args)
    _apply_device_option(cfg, args)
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
    err = _device_error(cfg)
    if err:
        print(f"device error: {err}", file=sys.stderr)
        return 1
    model_dir = os.path.join(args.out, "models") if args.out else None
    t0 = time.time()
    progress = (lambda msg: print(msg, file=sys.stderr)) if args.verbose else None
    rec = evaluate_program(
        program, cfg, save_games=True, model_dir=model_dir, progress=progress
    )
    elapsed = time.time() - t0
    if args.out:
        os.makedirs(args.out, exist_ok=True)
        path = os.path.join(args.out, f"{rec['program_hash']}.json")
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
    _apply_training_options(cfg, args)
    _apply_model_options(cfg, args)
    _apply_search_eval_options(cfg, args)
    _apply_device_option(cfg, args)
    cfg.seed_base = args.seed
    err = _device_error(cfg)
    if err:
        print(f"device error: {err}", file=sys.stderr)
        return 1
    records: list[dict[str, Any]] = []
    for name, program in BUILTINS.items():
        setup = program.get("setup") or {}
        is_go = setup.get("mode") == "go"
        is_piece = setup.get("mode") == "pieces" or bool(setup.get("pieces"))
        if (is_piece or is_go) and not getattr(args, "include_pieces", False):
            continue
        t0 = time.time()
        if is_go:
            pcfg = go_config(fidelity=cfg.fidelity, seed_base=args.seed)
            _apply_training_options(pcfg, args)
            _apply_model_options(pcfg, args)
            _apply_search_eval_options(pcfg, args)
            _apply_device_option(pcfg, args)
            rec = evaluate_program(program, pcfg, save_games=args.fidelity == "full")
        elif is_piece:
            pcfg = piece_config(fidelity=cfg.fidelity, seed_base=args.seed)
            _apply_training_options(pcfg, args)
            _apply_model_options(pcfg, args)
            _apply_search_eval_options(pcfg, args)
            _apply_device_option(pcfg, args)
            rec = evaluate_program(program, pcfg, save_games=args.fidelity == "full")
        else:
            rec = evaluate_program(program, cfg, save_games=args.fidelity == "full")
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
        with open(path, "w", encoding="utf-8") as f:
            json.dump(records, f)
        md_path = os.path.join(args.out, f"benchmark-{args.fidelity}.md")
        with open(md_path, "w", encoding="utf-8") as f:
            f.write(format_benchmark_markdown(records) + "\n")
        print(f"saved benchmark: {path} and {md_path}", file=sys.stderr)
    return 0


def _cmd_audit(args: argparse.Namespace) -> int:
    try:
        report = audit_run(args.run_dir)
    except FileNotFoundError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    text = format_audit(report)
    if args.out:
        out_dir = os.path.dirname(os.path.abspath(args.out))
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(text + "\n")
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        print(text)
        if args.out:
            print(f"\nsaved audit report: {args.out}", file=sys.stderr)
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
    # proxy screens use the base seed; full/confirmation evaluations use a
    # held-out seed offset so promotion/confirmation is not fitted to the same
    # training seeds as the proxy stage.
    full_seed = int(args.seed) + 1000
    cfg.proxy_config.seed_base = args.seed
    cfg.full_config.seed_base = full_seed
    cfg.go_proxy_config = go_config("proxy", seed_base=args.seed)
    cfg.go_full_config = go_config("full", seed_base=full_seed)
    cfg.piece_proxy_config = piece_config("proxy", seed_base=args.seed)
    cfg.piece_full_config = piece_config("full", seed_base=full_seed)
    confirm_seed = int(args.seed) + 2000
    cfg.confirm_config = verify_config(seed_base=confirm_seed)
    for profile in (
        cfg.proxy_config,
        cfg.full_config,
        cfg.go_proxy_config,
        cfg.go_full_config,
        cfg.piece_proxy_config,
        cfg.piece_full_config,
        cfg.confirm_config,
    ):
        _apply_training_options(profile, args)
        _apply_model_options(profile, args)
        _apply_search_eval_options(profile, args)
        _apply_device_option(profile, args)
    err = _device_error(cfg.proxy_config)
    if err:
        print(f"device error: {err}", file=sys.stderr)
        return 1
    if getattr(args, "novelty_prob", None) is not None:
        cfg.novelty_prob = float(args.novelty_prob)
    if getattr(args, "novelty_weight", None) is not None:
        cfg.novelty_weight = float(args.novelty_weight)
    if getattr(args, "crossover_prob", None) is not None:
        cfg.crossover_prob = float(args.crossover_prob)
    if getattr(args, "coverage_prob", None) is not None:
        cfg.coverage_prob = float(args.coverage_prob)
    if getattr(args, "module_mutation_prob", None) is not None:
        cfg.module_mutation_prob = float(args.module_mutation_prob)
    if getattr(args, "module_crossover_prob", None) is not None:
        cfg.module_crossover_prob = float(args.module_crossover_prob)
    if getattr(args, "islands", None) is not None:
        cfg.islands = max(1, int(args.islands))
    if getattr(args, "migration_interval", None) is not None:
        cfg.migration_interval_s = float(args.migration_interval)
    if getattr(args, "migration_every", None) is not None:
        cfg.migration_every = int(args.migration_every)
    if getattr(args, "migration_count", None) is not None:
        cfg.migration_count = int(args.migration_count)
    if getattr(args, "migration_mode", None) is not None:
        cfg.migration_mode = str(args.migration_mode)
    if getattr(args, "island_selection", None) is not None:
        cfg.island_selection = str(args.island_selection)
    cfg.workers = max(1, int(args.workers))
    if getattr(args, "max_special_share", None) is not None:
        cfg.max_special_share = float(args.max_special_share)
    if getattr(args, "verify_special", None) is not None:
        cfg.verify_special_top = max(0, int(args.verify_special))
    if getattr(args, "verify_special_threshold", None) is not None:
        cfg.verify_special_threshold = float(args.verify_special_threshold)
    if getattr(args, "verify_top", None) is not None:
        cfg.verify_top = max(0, int(args.verify_top))
    if getattr(args, "verify_top_threshold", None) is not None:
        cfg.verify_top_threshold = float(args.verify_top_threshold)
    cfg.confirm_in_loop = not bool(getattr(args, "no_confirm_in_loop", False))
    if getattr(args, "confirm_threshold", None) is not None:
        cfg.confirm_threshold = float(args.confirm_threshold)
    if getattr(args, "confirm_archive_top", None) is not None:
        cfg.confirm_archive_top = max(1, int(args.confirm_archive_top))
    if getattr(args, "promote_batch", None) is not None:
        cfg.promote_batch = max(1, int(args.promote_batch))
    if getattr(args, "no_cohort_promotion", False):
        cfg.cohort_promotion = False
    if getattr(args, "bin_novelty_bonus", None) is not None:
        cfg.bin_novelty_bonus = float(args.bin_novelty_bonus)
    if getattr(args, "top_duplicate_penalty", None) is not None:
        cfg.top_duplicate_penalty = float(args.top_duplicate_penalty)
    if getattr(args, "target_non_square_share", None) is not None:
        cfg.target_non_square_share = float(args.target_non_square_share)
    if getattr(args, "topology_explore_boost", None) is not None:
        cfg.topology_explore_boost = float(args.topology_explore_boost)
    if getattr(args, "operator_allocation", None) is not None:
        cfg.operator_allocation = str(args.operator_allocation)
    if getattr(args, "operator_bandit_prior", None) is not None:
        cfg.operator_bandit_prior = float(args.operator_bandit_prior)
    if getattr(args, "frontier_operator_boost", None) is not None:
        cfg.frontier_operator_boost = float(args.frontier_operator_boost)
    cache_path = None if args.no_cache else (args.cache or default_cache_path())
    cfg.cache_path = cache_path
    if args.promote_threshold is not None:
        cfg.promote_threshold = args.promote_threshold
    if args.max_candidates is not None:
        cfg.max_candidates = args.max_candidates
    if args.builtins:
        cfg.builtins = [b.strip() for b in args.builtins.split(",") if b.strip()]
    print(
        f"search run: {out_dir} (budget {budget:.0f}s, seed {args.seed}, workers {cfg.workers}"
        + (f", cache {cache_path}" if cache_path else ", no shared cache")
        + ")",
        file=sys.stderr,
    )
    result = run_search(out_dir, cfg, progress=lambda msg: print(msg, file=sys.stderr, flush=True))
    print(f"done in {result['elapsed_seconds']:.1f}s: "
          f"+{result['new_evaluations']['proxy']} proxy, +{result['new_evaluations']['full']} full, "
          f"{result['new_evaluations'].get('cache_hits', 0)} cache hits, "
          f"archive bins={result['archive_bins']}")
    store = RunStore(out_dir)
    verified_map = {
        r["program_hash"]: r
        for r in store.records(fidelity="verified", valid_only=True)
    }
    ranked = []
    for r in store.records(fidelity="full", valid_only=True):
        h_r = str(r.get("program_hash") or "")
        if h_r in verified_map:
            ranked.append(verified_map[h_r])
            continue
        status = str((r.get("confirmation") or {}).get("status", ""))
        if status in ("pending", "failed", "unconfirmed"):
            continue
        ranked.append(r)
    ranked.sort(key=lambda r: float(r.get("score", 0.0)), reverse=True)
    print(format_show_table(ranked[: args.top], verified=verified_map or None))
    store.close()
    auto_verified = result.get("auto_verified") or []
    if auto_verified:
        print("\nAuto-verified special-family finalists:")
        for item in auto_verified:
            full_s = float(item.get("full_score") or 0.0)
            ver_s = float(item.get("verified_score") or 0.0)
            delta = float(item.get("delta") or 0.0)
            print(
                f"  {item.get('hash')} full={full_s:.3f} verified={ver_s:.3f} "
                f"delta={delta:+.3f}  {item.get('summary', '')}"
            )
    return 0


def _cmd_verify(args: argparse.Namespace) -> int:
    if not os.path.isdir(args.run_dir):
        print(f"run directory not found: {args.run_dir}", file=sys.stderr)
        return 1
    cfg = verify_config()
    _apply_training_options(cfg, args)
    _apply_model_options(cfg, args)
    _apply_search_eval_options(cfg, args)
    _apply_device_option(cfg, args)
    if args.rounds is not None:
        cfg.rounds = args.rounds
    if args.seeds is not None:
        cfg.seeds = args.seeds
    if args.games is not None:
        cfg.games_anchor = args.games
        cfg.games_ladder = args.games
        cfg.games_gap = args.games
        cfg.games_strong = args.games
    cfg.seed_base = args.seed
    err = _device_error(cfg)
    if err:
        print(f"device error: {err}", file=sys.stderr)
        return 1
    cache_path = None if args.no_cache else (args.cache or default_cache_path())
    result = verify_run(
        args.run_dir,
        top=args.top,
        cfg=cfg,
        workers=max(1, int(args.workers)),
        cache_path=cache_path,
        progress=(lambda msg: print(msg, file=sys.stderr, flush=True)),
    )
    records = result["records"]
    if not records:
        print("no full evaluations to verify in this run", file=sys.stderr)
        return 1
    print(format_verification_table(records))
    summary = format_verification_summary(result["meta"])
    if summary:
        print(summary)
    return 0


def _cmd_show(args: argparse.Namespace) -> int:
    store = RunStore(args.run_dir)
    fidelity = None if args.fidelity == "any" else args.fidelity
    recs = store.records(fidelity=fidelity, valid_only=args.valid_only)
    verified_records = store.records(fidelity="verified", valid_only=True)
    verified_records.sort(key=lambda r: r.get("score", 0.0), reverse=True)
    verified_map = {r["program_hash"]: r for r in verified_records}
    verification_meta = store.get_meta("verification")
    rating_summaries = store.rating_summary()
    # de-duplicate across fidelities, preferring verified, then full
    priority = {"verified": 3, "full": 2, "proxy": 1}
    best_by_hash: dict[str, dict[str, Any]] = {}
    for r in recs:
        h = r["program_hash"]
        cur = best_by_hash.get(h)
        if cur is None or priority.get(r.get("fidelity"), 0) > priority.get(cur.get("fidelity"), 0):
            best_by_hash[h] = r
    recs = sorted(best_by_hash.values(), key=lambda r: r.get("score", 0.0), reverse=True)
    if args.top:
        recs = recs[: args.top]
    print(
        f"run: {args.run_dir}  (proxy={store.count('proxy')}, full={store.count('full')}, "
        f"verified={store.count('verified')})"
    )
    print(
        format_show_table(
            recs,
            verified=verified_map if args.fidelity != "verified" else None,
            ratings=rating_summaries or None,
        )
    )
    if verified_records and args.fidelity != "verified":
        print("\nVerified finalists (deeper pass, larger model):")
        print(format_verification_table(verified_records))
        summary = format_verification_summary(verification_meta)
        if summary:
            print(summary)
    elif verified_records and args.fidelity == "verified":
        summary = format_verification_summary(verification_meta)
        if summary:
            print(summary)
    if args.hash:
        if args.fidelity == "any":
            rec = store.record_for(args.hash)
        else:
            rec = store.record_for(args.hash, fidelity=args.fidelity)
        if rec is None:
            print(f"no record for {args.hash}", file=sys.stderr)
            return 1
        print()
        print(format_record(rec))
        if args.hash in verified_map:
            v = verified_map[args.hash].get("verification") or {}
            print(
                f"verified: score {verified_map[args.hash].get('score', 0.0):.3f} "
                f"vs full {v.get('full_score', 0.0):.3f} · "
                f"rank {v.get('full_rank')} → {v.get('verified_rank')} "
                f"(delta {v.get('delta', 0.0):+.3f})"
            )
        lin = store.lineage(args.hash)
        if lin:
            print(f"lineage: parent={lin['parent_hash']} mutation={json.dumps(lin['mutation'])}")
        rating = rating_summaries.get(args.hash)
        if rating:
            avg = rating.get("enjoyment_avg")
            avg_txt = f"{avg:.2f}/5" if avg is not None else "n/a"
            print(
                f"human rating: {avg_txt} from {rating['count']} rating(s), "
                f"would play again {rating.get('would_play_again_rate', 0) * 100:.0f}%, "
                f"fairness={rating.get('fairness')} verdict={rating.get('verdict')}"
            )
    store.close()
    return 0


def _cmd_rate(args: argparse.Namespace) -> int:
    store = RunStore(args.run_dir)
    try:
        imported = 0
        if args.import_path:
            with open(args.import_path, encoding="utf-8") as f:
                data = json.load(f)
            items = data if isinstance(data, list) else [data]
            for item in items:
                store.add_rating(item)
                imported += 1
            print(f"imported {imported} rating(s)")
        if args.hash:
            if args.hash not in store.known_hashes():
                print(f"no evaluated program with hash {args.hash}", file=sys.stderr)
                return 1
            rating = {
                "program_hash": args.hash,
                "enjoyment": args.enjoyment,
                "would_play_again": bool(args.would_play_again),
                "fairness": args.fairness,
                "verdict": args.verdict,
                "comment": args.comment or "",
            }
            saved = store.add_rating(rating)
            print(f"rated {saved['program_hash']}: enjoyment={saved['enjoyment']} "
                  f"would_play_again={saved['would_play_again']} fairness={saved['fairness']} "
                  f"verdict={saved['verdict']}")
        if args.export_path:
            ratings = store.ratings()
            out_dir = os.path.dirname(os.path.abspath(args.export_path))
            if out_dir:
                os.makedirs(out_dir, exist_ok=True)
            with open(args.export_path, "w", encoding="utf-8") as f:
                json.dump(ratings, f, indent=2)
            print(f"exported {len(ratings)} rating(s) to {args.export_path}")
        if not args.import_path and not args.hash and not args.export_path:
            print("nothing to do: pass --hash, --import, or --export", file=sys.stderr)
            return 1
        if not args.hash and not args.import_path:
            summaries = store.rating_summary()
            for h, s in sorted(summaries.items()):
                avg = s.get("enjoyment_avg")
                print(
                    f"{h}  n={s['count']}  enjoyment={avg if avg is None else round(avg, 2)}  "
                    f"again={s.get('would_play_again_rate')}"
                )
        return 0
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"rating error: {exc}", file=sys.stderr)
        return 1
    finally:
        store.close()


def _cmd_calibrate(args: argparse.Namespace) -> int:
    store = RunStore(args.run_dir)
    try:
        records = store.records(fidelity=None, valid_only=True)
        summaries = store.rating_summary()
        result = calibrate_weights(records, summaries, alpha=args.alpha)
        store.set_meta("calibrated_weights", result)
        print(json.dumps(result, indent=2))
        if result["samples"] == 0:
            print(
                "No rated evaluations found. Rate games via the play page or "
                "`autogamer rate <run> <program_hash> --enjoyment N`, then rerun calibrate.",
                file=sys.stderr,
            )
            return 1
        return 0
    finally:
        store.close()


def _cmd_play(args: argparse.Namespace) -> int:
    try:
        path = generate_play_page(
            args.run_dir,
            args.hash,
            out_path=args.out,
            model_path=args.model,
            seed=args.seed,
            include_model=not args.no_model,
        )
    except FileNotFoundError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    except KeyError as exc:
        print(str(exc).strip("'"), file=sys.stderr)
        return 1
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    print(path)
    if args.open:
        webbrowser.open("file://" + os.path.abspath(path))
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
    if rec.get("program") is None:
        print(f"record {args.hash} has no program; migrate the run first", file=sys.stderr)
        store.close()
        return 1
    compiled = compile_rules(rec["program"])
    print(f"\nsample game {idx + 1}/{len(games)}:")
    print(format_game(compiled, game, show_boards=not args.moves_only))
    store.close()
    return 0


def _cmd_import_ruleset(args: argparse.Namespace) -> int:
    from autogamer.legacy.migrate import import_ruleset_program

    with open(args.ruleset, encoding="utf-8") as f:
        data = json.load(f)
    try:
        program = import_ruleset_program(data)
    except Exception as exc:
        print(f"import error: {exc}", file=sys.stderr)
        return 1
    text = json.dumps(program, indent=2, sort_keys=True)
    if args.out:
        out_dir = os.path.dirname(os.path.abspath(args.out))
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(text)
        print(f"wrote rule program: {args.out}")
    else:
        print(text)
    return 0


def _cmd_migrate_run(args: argparse.Namespace) -> int:
    from autogamer.legacy.migrate import migrate_run

    progress = (lambda msg: print(msg, file=sys.stderr)) if not args.quiet else None
    try:
        result = migrate_run(args.old_dir, args.out, progress=progress)
    except Exception as exc:
        print(f"migration error: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, indent=2))
    return 0


def _add_model_options(sp: argparse.ArgumentParser) -> None:
    sp.add_argument("--channels", type=_positive_int, default=None,
                    help="network conv/embedding capacity override (default: 32, verify 48)")
    sp.add_argument("--emb", type=_positive_int, default=None,
                    help="network cell/context embedding size override (default: 32, verify 48)")
    sp.add_argument("--hidden", type=_positive_int, default=None,
                    help="value-head hidden layer size override (default: 64, verify 96)")
    sp.add_argument("--qk-dim", dest="qk_dim", type=_positive_int, default=None,
                    help="move attention projection size override (default: 16, verify 24)")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="autogamer", description="Explore board-game rule programs with small self-play models.")
    p.add_argument("--version", action="version", version=__version__)
    sub = p.add_subparsers(dest="command", required=True)

    sp = sub.add_parser("list-builtins", help="list the hand-written seed rule programs")
    sp.set_defaults(func=_cmd_list_builtins)

    sp = sub.add_parser("devices", help="show available training devices and the selected auto device")
    sp.add_argument(
        "device",
        nargs="?",
        default=None,
        help="optional device spec to test, e.g. dml, cuda:0, cpu",
    )
    sp.set_defaults(func=_cmd_devices)

    sp = sub.add_parser("validate", help="validate a rule program and print random-playout stats")
    sp.add_argument("program", help="builtin name or path to a rule-program JSON file")
    sp.add_argument("--playouts", type=int, default=16)
    sp.add_argument("--seed", type=int, default=0)
    sp.add_argument("--program", action="store_true", help="also print canonical rule-program IR and compiled bytecode plan")
    sp.set_defaults(func=_cmd_validate)

    sp = sub.add_parser("eval", help="fully evaluate one rule program")
    sp.add_argument("program", help="builtin name or path to a rule-program JSON file")
    sp.add_argument("--fidelity", choices=["full", "proxy"], default="full")
    sp.add_argument("--rounds", type=int, default=None)
    sp.add_argument("--seeds", type=int, default=None)
    sp.add_argument("--games", type=int, default=None, help="override all arena game counts")
    sp.add_argument("--seed", type=int, default=0)
    sp.add_argument("--no-solver", action="store_true")
    sp.add_argument("--trainer", choices=["q", "alphazero"], default=None,
                    help="self-play trainer (default: profile default; alphazero enables PUCT search)")
    sp.add_argument("--search-sims", type=int, default=None,
                    help="MCTS simulations per move for alphazero training")
    sp.add_argument("--eval-search-sims", type=int, default=None,
                    help="MCTS simulations per move for search-assisted evaluation (0 disables)")
    sp.add_argument("--search-eval-games", type=int, default=None,
                    help="games per match for search-assisted evaluation")
    sp.add_argument("--device", default=None,
                    help="training/inference device: auto, cpu, cuda[:N], mps, xpu, dml[:N] (default: auto or $AUTOGAMER_DEVICE)")
    _add_model_options(sp)
    sp.add_argument("--out", default=None, help="directory for report JSON and saved final models")
    sp.add_argument("--json", action="store_true")
    sp.add_argument("--verbose", action="store_true")
    sp.set_defaults(func=_cmd_eval)

    sp = sub.add_parser("benchmark", help="evaluate all builtin rule programs and print a ranking table")
    sp.add_argument("--fidelity", choices=["full", "proxy"], default="proxy")
    sp.add_argument("--seed", type=int, default=0)
    sp.add_argument("--out", default=None, help="directory for the benchmark JSON")
    sp.add_argument("--include-pieces", action="store_true", help="also benchmark special-rule programs (piece and Go builtins)")
    sp.add_argument("--trainer", choices=["q", "alphazero"], default=None,
                    help="self-play trainer (default: profile default; alphazero enables PUCT search)")
    sp.add_argument("--search-sims", type=int, default=None,
                    help="MCTS simulations per move for alphazero training")
    sp.add_argument("--eval-search-sims", type=int, default=None,
                    help="MCTS simulations per move for search-assisted evaluation (0 disables)")
    sp.add_argument("--search-eval-games", type=int, default=None,
                    help="games per match for search-assisted evaluation")
    sp.add_argument("--device", default=None,
                    help="training/inference device: auto, cpu, cuda[:N], mps, xpu, dml[:N] (default: auto or $AUTOGAMER_DEVICE)")
    _add_model_options(sp)
    sp.set_defaults(func=_cmd_benchmark)

    sp = sub.add_parser("search", help="run a time-budgeted rule-program evolution search")
    sp.add_argument("--budget", default="5m", help="e.g. 90s, 10m, 2h")
    sp.add_argument("--out", default=None, help="run directory (reuse to resume/add budget)")
    sp.add_argument("--seed", type=int, default=0)
    sp.add_argument("--top", type=int, default=10)
    sp.add_argument("--promote-threshold", type=float, default=None)
    sp.add_argument("--max-candidates", type=int, default=None)
    sp.add_argument("--builtins", default=None, help="comma-separated subset of builtin seed rule programs")
    sp.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1), help="parallel evaluation workers")
    sp.add_argument("--cache", default=None, help="shared evaluation cache path (default: per-user cache)")
    sp.add_argument("--no-cache", action="store_true", help="disable the shared evaluation cache")
    sp.add_argument("--trainer", choices=["q", "alphazero"], default=None,
                    help="self-play trainer for all profiles (default: profile default)")
    sp.add_argument("--search-sims", type=int, default=None,
                    help="MCTS simulations per move for alphazero training")
    sp.add_argument("--eval-search-sims", type=int, default=None,
                    help="MCTS simulations per move for search-assisted evaluation (0 disables)")
    sp.add_argument("--search-eval-games", type=int, default=None,
                    help="games per match for search-assisted evaluation")
    sp.add_argument("--device", default=None,
                    help="training/inference device: auto, cpu, cuda[:N], mps, xpu, dml[:N] (default: auto or $AUTOGAMER_DEVICE)")
    _add_model_options(sp)
    sp.add_argument("--novelty-prob", type=float, default=None,
                    help="probability of novelty-based parent selection")
    sp.add_argument("--novelty-weight", type=float, default=None,
                    help="novelty bonus added to exploit parent scores")
    sp.add_argument("--crossover-prob", type=float, default=None,
                    help="probability of recombining two archive parents")
    sp.add_argument("--coverage-prob", type=float, default=None,
                    help="probability of coverage-rarity parent selection")
    sp.add_argument("--module-mutation-prob", type=float, default=None,
                    help="probability of mutating a derived rule module/expression")
    sp.add_argument("--module-crossover-prob", type=float, default=None,
                    help="probability that a crossover exchanges derived modules instead of base fields")
    sp.add_argument("--islands", type=int, default=None,
                    help="number of island subpopulations (default: 1)")
    sp.add_argument("--migration-interval", type=float, default=None,
                    help="seconds between island migration events")
    sp.add_argument("--migration-every", type=int, default=None,
                    help="candidate evaluations between island migration events")
    sp.add_argument("--migration-count", type=int, default=None,
                    help="elites migrated per island per event")
    sp.add_argument("--migration-mode", choices=["ring", "random"], default=None)
    sp.add_argument("--island-selection", choices=["least_recent", "uniform"], default=None)
    sp.add_argument(
        "--max-special-share", type=float, default=0.30,
        help="cap the share of evaluated candidates from reduced-profile piece/Go families (default 0.30; <0 disables)",
    )
    sp.add_argument(
        "--verify-special", type=int, default=1,
        help="auto-verify this many top high-scoring piece/Go full results after search (default 1; 0 disables)",
    )
    sp.add_argument(
        "--verify-special-threshold", type=float, default=DEFAULT_VERIFY_SPECIAL_THRESHOLD,
        help=f"minimum full score for auto-verification of special-family finalists (default {DEFAULT_VERIFY_SPECIAL_THRESHOLD})",
    )
    sp.add_argument(
        "--verify-top", type=int, default=1,
        help="auto-verify the top N full results (all families) with held-out seeds after search (default 1; 0 disables)",
    )
    sp.add_argument(
        "--verify-top-threshold", type=float, default=0.0,
        help="minimum full score for top-result auto-verification (default 0.0)",
    )
    sp.add_argument(
        "--no-confirm-in-loop", action="store_true",
        help="disable in-loop held-out confirmation of high/top-archive full results",
    )
    sp.add_argument(
        "--confirm-threshold", type=float, default=None,
        help=f"minimum full score that triggers in-loop confirmation (default {DEFAULT_CONFIRM_THRESHOLD})",
    )
    sp.add_argument(
        "--confirm-archive-top", type=int, default=None,
        help="full results that would enter this top archive rank are confirmed (default 5)",
    )
    sp.add_argument(
        "--promote-batch", type=int, default=None,
        help="proxy cohort size for successive-halving promotion (default 4)",
    )
    sp.add_argument(
        "--no-cohort-promotion", action="store_true",
        help="promote every proxy >= promote_threshold immediately instead of racing cohorts",
    )
    sp.add_argument(
        "--bin-novelty-bonus", type=float, default=None,
        help="bonus for promoting proxies from under-represented behavior bins (default 0.06)",
    )
    sp.add_argument(
        "--top-duplicate-penalty", type=float, default=None,
        help="score penalty per extra top/full result in the same behavior bin (default 0.04)",
    )
    sp.add_argument(
        "--target-non-square-share", type=float, default=None,
        help="target share of hex/graph programs; topology operator is boosted below it (default 0.20)",
    )
    sp.add_argument(
        "--topology-explore-boost", type=float, default=None,
        help="multiplicative topology/graph operator boost when below target share (default 2.0)",
    )
    sp.add_argument(
        "--operator-allocation", choices=["bandit", "multiplicative"], default=None,
        help="adaptive operator allocation: Thompson-sampled Beta posteriors over full/confirmed outcomes (default bandit) or legacy multiplicative weights",
    )
    sp.add_argument(
        "--operator-bandit-prior", type=float, default=None,
        help="Beta prior pseudo-count for bandit operator allocation (default 1.0)",
    )
    sp.add_argument(
        "--frontier-operator-boost", type=float, default=None,
        help="multiplicative boost for under-represented frontier mutation operators (default 2.0; <=1 disables)",
    )
    sp.set_defaults(func=_cmd_search)

    sp = sub.add_parser("verify", help="re-evaluate top finalists with more seeds/rounds and a larger model")
    sp.add_argument("run_dir")
    sp.add_argument("--top", type=int, default=5)
    sp.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    sp.add_argument("--cache", default=None)
    sp.add_argument("--no-cache", action="store_true")
    sp.add_argument("--rounds", type=int, default=None)
    sp.add_argument("--seeds", type=int, default=None)
    sp.add_argument("--games", type=int, default=None, help="override all arena game counts")
    sp.add_argument("--seed", type=int, default=0)
    sp.add_argument("--trainer", choices=["q", "alphazero"], default=None,
                    help="self-play trainer (default: profile default)")
    sp.add_argument("--search-sims", type=int, default=None,
                    help="MCTS simulations per move for alphazero training")
    sp.add_argument("--eval-search-sims", type=int, default=None,
                    help="MCTS simulations per move for search-assisted evaluation (0 disables)")
    sp.add_argument("--search-eval-games", type=int, default=None,
                    help="games per match for search-assisted evaluation")
    sp.add_argument("--device", default=None,
                    help="training/inference device: auto, cpu, cuda[:N], mps, xpu, dml[:N] (default: auto or $AUTOGAMER_DEVICE)")
    _add_model_options(sp)
    sp.set_defaults(func=_cmd_verify)

    sp = sub.add_parser("audit", help="audit a search run: funnel, quality, coverage, operators, lineage")
    sp.add_argument("run_dir")
    sp.add_argument("--json", action="store_true", help="print the full audit report as JSON")
    sp.add_argument("--out", default=None, help="also write the text audit report to this file")
    sp.set_defaults(func=_cmd_audit)

    sp = sub.add_parser("report", help="generate a standalone HTML leaderboard page for a run")
    sp.add_argument("run_dir")
    sp.add_argument("--out", default=None, help="output HTML path (default: <run_dir>/report.html)")
    sp.add_argument("--top", type=int, default=10, help="number of top full evaluations to show")
    sp.add_argument("--open", action="store_true", help="open the generated report in the browser")
    sp.set_defaults(func=_cmd_report)

    sp = sub.add_parser("show", help="show the archive of a search run")
    sp.add_argument("run_dir")
    sp.add_argument("--top", type=int, default=20)
    sp.add_argument("--fidelity", choices=["full", "proxy", "verified", "any"], default="full")
    sp.add_argument("--hash", default=None, help="also print full details for this program hash")
    sp.add_argument("--all", dest="valid_only", action="store_false", help="include invalid records")
    sp.set_defaults(func=_cmd_show)

    sp = sub.add_parser("play", help="generate a standalone playable HTML page for any evaluated program")
    sp.add_argument("run_dir")
    sp.add_argument("hash", help="program hash from show")
    sp.add_argument("--out", default=None, help="output HTML path (default: <run_dir>/play-<hash>.html)")
    sp.add_argument(
        "--model",
        default=None,
        metavar="CKPT",
        help="embed this saved checkpoint (.pt) instead of auto-detecting one in the run",
    )
    sp.add_argument(
        "--seed",
        type=int,
        default=None,
        help="which saved seed checkpoint to embed when auto-detecting",
    )
    sp.add_argument(
        "--no-model",
        action="store_true",
        help="do not embed a trained model; keep the heuristic-only page",
    )
    sp.add_argument("--open", action="store_true", help="open the generated page in the browser")
    sp.set_defaults(func=_cmd_play)

    sp = sub.add_parser("replay", help="replay a saved sample game from a run")
    sp.add_argument("run_dir")
    sp.add_argument("hash")
    sp.add_argument("--index", type=int, default=0)
    sp.add_argument("--moves-only", action="store_true")
    sp.set_defaults(func=_cmd_replay)

    sp = sub.add_parser("rate", help="attach human playtest ratings to a run and import/export them")
    sp.add_argument("run_dir")
    sp.add_argument("hash", nargs="?", default=None, help="program hash to rate")
    sp.add_argument("--enjoyment", type=int, choices=[1, 2, 3, 4, 5], default=None)
    sp.add_argument("--would-play-again", action="store_true")
    sp.add_argument("--fairness", choices=["balanced", "first", "second"], default=None)
    sp.add_argument("--verdict", choices=["just_right", "too_random", "too_solved", "too_complex"], default=None)
    sp.add_argument("--comment", default=None)
    sp.add_argument("--import", dest="import_path", default=None, help="JSON file with one rating or a list of ratings")
    sp.add_argument("--export", dest="export_path", default=None, help="write all ratings to this JSON file")
    sp.set_defaults(func=_cmd_rate)

    sp = sub.add_parser("calibrate", help="fit criteria weights to human ratings in a run")
    sp.add_argument("run_dir")
    sp.add_argument("--alpha", type=float, default=1.0, help="ridge regularization strength")
    sp.set_defaults(func=_cmd_calibrate)

    sp = sub.add_parser("import-ruleset", help="convert legacy ruleset JSON to a rule program")
    sp.add_argument("ruleset", help="path to legacy ruleset JSON")
    sp.add_argument("--out", default=None, help="write program JSON to this path")
    sp.set_defaults(func=_cmd_import_ruleset)

    sp = sub.add_parser("migrate-run", help="migrate a legacy run directory to the program-native schema")
    sp.add_argument("old_dir")
    sp.add_argument("--out", required=True, help="new run directory")
    sp.add_argument("--quiet", action="store_true")
    sp.set_defaults(func=_cmd_migrate_run)
    return p


def main(argv: list[str] | None = None) -> int:
    # Windows consoles may default to cp1252, which cannot encode arrows/checks
    # used by report/verify output; replace unencodable characters instead of crashing.
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            try:
                reconfigure(errors="replace")
            except Exception:
                pass
    torch.set_num_threads(1)
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
