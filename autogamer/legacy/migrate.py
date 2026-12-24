"""One-way import of legacy ruleset JSON and migration of legacy run DBs."""

from __future__ import annotations

import json
import os
import sqlite3
import time
from typing import Any, Callable

from autogamer.rules.program import canonical_program, program_hash
from autogamer.rules.program_canonical import canonicalize_program
from autogamer.rules.program_modules import program_summary

from .importer import program_from_ruleset
from .schema import ruleset_from_dict


def import_ruleset_program(data: dict[str, Any]) -> dict[str, Any]:
    """Convert a legacy Ruleset JSON object to a canonical rule program."""
    rs = ruleset_from_dict(data)
    return canonicalize_program(program_from_ruleset(rs))


def _convert_record(rec: dict[str, Any]) -> tuple[dict[str, Any], str | None]:
    old_hash = rec.get("ruleset_hash") or rec.get("legacy_ruleset_hash") or ""
    if rec.get("program") is not None:
        prog = canonical_program(rec["program"])
    elif rec.get("ruleset") is not None:
        rs = ruleset_from_dict(rec["ruleset"])
        prog = canonicalize_program(program_from_ruleset(rs))
    else:
        raise ValueError("record has neither program nor ruleset")
    p_hash = program_hash(prog)
    new_rec = dict(rec)
    new_rec["program"] = prog
    new_rec["program_hash"] = p_hash
    new_rec.pop("ruleset", None)
    new_rec.pop("ruleset_hash", None)
    new_rec.pop("legacy_ruleset_hash", None)
    if not new_rec.get("summary"):
        new_rec["summary"] = program_summary(prog)
    descriptors = new_rec.get("descriptors")
    if isinstance(descriptors, dict):
        descriptors = dict(descriptors)
        rp = descriptors.get("rule_program")
        if isinstance(rp, dict):
            rp = dict(rp)
            rp["hash"] = p_hash
            descriptors["rule_program"] = rp
        new_rec["descriptors"] = descriptors
    return new_rec, old_hash or None


def migrate_run(
    old_dir: str,
    out_dir: str,
    progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Migrate an old legacy run database into a program-native RunStore."""
    from autogamer.search.store import RunStore

    old_db = os.path.join(old_dir, "state.sqlite")
    if not os.path.exists(old_db):
        raise FileNotFoundError(f"no state.sqlite in {old_dir}")
    old = sqlite3.connect(old_db)
    old.row_factory = sqlite3.Row
    try:
        tables = {
            r["name"]
            for r in old.execute("SELECT name FROM sqlite_master WHERE type='table'")
        }
        if "evaluations" not in tables:
            raise ValueError("legacy database has no evaluations table")
        cols = {str(r["name"]) for r in old.execute("PRAGMA table_info(evaluations)")}
        hash_col = "ruleset_hash" if "ruleset_hash" in cols else "program_hash"
        eval_rows = old.execute(
            f"SELECT id, {hash_col} AS old_hash, record_json FROM evaluations ORDER BY id"
        ).fetchall()
        lineage_rows = []
        if "lineage" in tables:
            lineage_rows = old.execute(
                "SELECT child_hash, parent_hash, mutation FROM lineage"
            ).fetchall()
        rating_rows = []
        if "ratings" in tables:
            rating_cols = {str(r["name"]) for r in old.execute("PRAGMA table_info(ratings)")}
            if "json" in rating_cols:
                rating_rows = old.execute("SELECT json FROM ratings ORDER BY id").fetchall()
        meta_rows = []
        if "meta" in tables:
            meta_rows = old.execute("SELECT key, value FROM meta").fetchall()
    finally:
        old.close()

    os.makedirs(out_dir, exist_ok=True)
    store = RunStore(out_dir)
    alias: dict[str, str] = {}
    migrated_records = 0
    skipped = 0
    try:
        for row in eval_rows:
            rec = json.loads(row["record_json"])
            try:
                new_rec, old_hash = _convert_record(rec)
            except Exception as exc:
                skipped += 1
                if progress:
                    progress(f"skip record {row['id']}: {exc}")
                continue
            p_hash = str(new_rec["program_hash"])
            if old_hash:
                alias[str(old_hash)] = p_hash
            if row["old_hash"]:
                alias[str(row["old_hash"])] = p_hash
            store.save_record(new_rec)
            migrated_records += 1

        lineage_migrated = 0
        for row in lineage_rows:
            child = alias.get(str(row["child_hash"]), str(row["child_hash"]))
            parent = row["parent_hash"]
            if parent is not None:
                parent = alias.get(str(parent), str(parent))
            store.conn.execute(
                "INSERT INTO lineage(child_hash, parent_hash, mutation) VALUES (?, ?, ?) "
                "ON CONFLICT(child_hash) DO UPDATE SET parent_hash=excluded.parent_hash, mutation=excluded.mutation",
                (child, parent, row["mutation"]),
            )
            lineage_migrated += 1
        store.conn.commit()

        ratings_migrated = 0
        for row in rating_rows:
            rating = json.loads(row["json"])
            old_h = str(rating.get("program_hash") or rating.get("ruleset_hash") or "")
            new_h = alias.get(old_h)
            if not new_h:
                continue
            rating["program_hash"] = new_h
            rating.pop("ruleset_hash", None)
            store.add_rating(rating)
            ratings_migrated += 1

        for row in meta_rows:
            key = str(row["key"])
            if key in ("schema_version",):
                continue
            try:
                store.set_meta(key, json.loads(row["value"]))
            except Exception:
                pass
        if progress:
            progress(
                f"migrated {migrated_records} records, {lineage_migrated} lineage rows, "
                f"{ratings_migrated} ratings ({skipped} skipped)"
            )
        return {
            "old_dir": old_dir,
            "out_dir": out_dir,
            "records": migrated_records,
            "lineage": lineage_migrated,
            "ratings": ratings_migrated,
            "skipped": skipped,
            "aliases": len(alias),
        }
    finally:
        store.close()


__all__ = ["import_ruleset_program", "migrate_run"]
