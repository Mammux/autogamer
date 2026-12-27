"""Finalist verification: re-evaluate top results with a deeper, larger-model pass."""

from __future__ import annotations

import os
import time
from concurrent.futures import ALL_COMPLETED, Future, ProcessPoolExecutor, wait
from typing import Any, Callable

from autogamer.eval.evaluate import EvalConfig, verify_config
from autogamer.search.cache import EvalCache, config_fingerprint
from autogamer.search.loop import SyncExecutor
from autogamer.search.store import RunStore
from autogamer.search.worker import error_record, evaluate_worker


def _record_family(rec: dict[str, Any]) -> str:
    prog = rec.get("program") or {}
    setup = prog.get("setup") or {}
    mode = setup.get("mode", "place")
    if mode == "go":
        return "go"
    if mode == "pieces" or setup.get("pieces"):
        return "pieces"
    return "classic"


def verify_run(
    run_dir: str,
    top: int = 5,
    cfg: EvalConfig | None = None,
    workers: int = 1,
    cache_path: str | None = None,
    progress: Callable[[str], None] | None = None,
    *,
    hashes: list[str] | None = None,
    families: tuple[str, ...] | None = None,
    min_score: float | None = None,
) -> dict[str, Any]:
    """Re-evaluate the run's top full results with ``cfg`` (default ``verify_config``).

    Verified records are stored with fidelity ``verified`` alongside the original
    full records, annotated with the original score/rank and the verified rank.
    Optional ``hashes`` or ``families``/``min_score`` narrow the candidates (used by
    search-time auto-verification of high-scoring special-family finalists).
    """
    cfg = cfg or verify_config()
    workers = max(1, int(workers))
    store = RunStore(run_dir)
    full_valid = store.records(fidelity="full", valid_only=True)
    full_valid.sort(
        key=lambda r: (float(r.get("score", 0.0)), str(r.get("program_hash", ""))),
        reverse=True,
    )
    if hashes is not None:
        wanted = set(str(h) for h in hashes)
        candidates = [r for r in full_valid if str(r.get("program_hash")) in wanted]
    elif families is not None:
        fam_set = set(str(f) for f in families)
        candidates = [
            r
            for r in full_valid
            if _record_family(r) in fam_set
            and (min_score is None or float(r.get("score", 0.0)) >= float(min_score))
        ][: max(0, top)]
    else:
        candidates = full_valid[: max(0, top)]
    if not candidates:
        store.close()
        return {
            "run_dir": run_dir,
            "records": [],
            "meta": {
                "top": top,
                "full_order": [],
                "verified_order": [],
                "ranking_holds": None,
                "top_holds": None,
                "considered": 0,
                "valid_verified": 0,
            },
        }

    def log(msg: str) -> None:
        if progress is not None:
            progress(msg)

    models_dir = os.path.join(run_dir, "models", "verified")
    cache = EvalCache(cache_path) if cache_path else None
    fingerprint = config_fingerprint(cfg)
    executor = ProcessPoolExecutor(max_workers=workers) if workers > 1 else SyncExecutor()
    collected: dict[str, dict[str, Any]] = {}
    inflight: dict[Future, dict[str, Any]] = {}

    try:
        for idx, rec in enumerate(candidates):
            h = rec["program_hash"]
            hit: dict[str, Any] | None = None
            if cache is not None:
                hit = cache.get(fingerprint, h, "verified")
            if hit is not None:
                hit = dict(hit)
                hit["cache_hit"] = True
                hit["duration_s"] = 0.0
                if cache is not None:
                    cache.restore_models(fingerprint, h, models_dir, cfg.seeds)
                collected[h] = hit
                log(f"verified {h} score={hit.get('score', 0.0):.3f} (cached) {rec.get('summary', '')}")
                continue
            payload = {
                "program": rec.get("program"),
                "config": cfg.to_dict(),
                "model_dir": models_dir,
            }
            fut = executor.submit(evaluate_worker, payload)
            inflight[fut] = {
                "hash": h,
                "program": rec.get("program"),
                "summary": rec.get("summary", ""),
                "full_score": float(rec.get("score", 0.0)),
            }

        if inflight:
            wait(list(inflight.keys()), return_when=ALL_COMPLETED)
            for fut in list(inflight.keys()):
                meta = inflight.pop(fut)
                h = meta["hash"]
                try:
                    raw = fut.result()
                except BaseException as exc:
                    raw = error_record(cfg.to_dict(), exc, program=meta.get("program"))
                    raw["duration_s"] = 0.0
                if cache is not None:
                    cache.put(fingerprint, h, raw)
                    cache.store_models(fingerprint, h, models_dir, cfg.seeds)
                collected[h] = raw
                log(
                    f"verified {h} score={raw.get('score', 0.0):.3f} "
                    f"({raw.get('duration_s', 0.0)}s) {raw.get('summary', '')}"
                )
    finally:
        try:
            executor.shutdown(wait=True, cancel_futures=False)
        finally:
            if cache is not None:
                cache.close()

    # annotate records and compute rankings among the verified finalists
    verified_valid = [
        collected[r["program_hash"]]
        for r in candidates
        if r["program_hash"] in collected and collected[r["program_hash"]].get("valid")
    ]
    verified_order = [
        r["program_hash"]
        for r in sorted(
            verified_valid,
            key=lambda r: (float(r.get("score", 0.0)), str(r.get("program_hash", ""))),
            reverse=True,
        )
    ]
    verified_rank = {h: i + 1 for i, h in enumerate(verified_order)}
    full_order = [r["program_hash"] for r in candidates if r["program_hash"] in verified_rank]
    records_out: list[dict[str, Any]] = []
    for idx, cand in enumerate(candidates):
        h = cand["program_hash"]
        rec = collected.get(h)
        if rec is None:
            continue
        orig_score = float(cand.get("score", 0.0))
        rec["verification"] = {
            "full_score": orig_score,
            "full_rank": idx + 1,
            "verified_score": float(rec.get("score", 0.0)),
            "verified_rank": verified_rank.get(h),
            "delta": round(float(rec.get("score", 0.0)) - orig_score, 6),
        }
        store.save_record(rec)
        records_out.append(rec)
    ranking_holds = full_order == verified_order
    top_holds = bool(full_order) and full_order[:1] == verified_order[:1]
    meta = {
        "top": top,
        "generated_at": time.time(),
        "full_order": full_order,
        "verified_order": verified_order,
        "ranking_holds": ranking_holds,
        "top_holds": top_holds,
        "considered": len(candidates),
        "valid_verified": len(verified_valid),
        "config": cfg.to_dict(),
    }
    store.set_meta("verification", meta)
    store.close()
    records_out.sort(key=lambda r: (r.get("verification", {}).get("verified_rank") or 10**9))
    return {"run_dir": run_dir, "records": records_out, "meta": meta}
