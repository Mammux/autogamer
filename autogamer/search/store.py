"""SQLite-backed store for a search run (resumable, cached evaluations)."""

from __future__ import annotations

import json
import os
import sqlite3
import time
from typing import Any


class RunStore:
    def __init__(self, run_dir: str):
        self.run_dir = run_dir
        os.makedirs(run_dir, exist_ok=True)
        self.db_path = os.path.join(run_dir, "state.sqlite")
        self.conn = sqlite3.connect(self.db_path)
        self.conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        self.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS rulesets (
                hash TEXT PRIMARY KEY,
                json TEXT NOT NULL,
                summary TEXT NOT NULL,
                created_at REAL NOT NULL
            );
            CREATE TABLE IF NOT EXISTS evaluations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ruleset_hash TEXT NOT NULL,
                fidelity TEXT NOT NULL,
                score REAL NOT NULL,
                valid INTEGER NOT NULL,
                record_json TEXT NOT NULL,
                created_at REAL NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_eval_hash ON evaluations(ruleset_hash);
            CREATE INDEX IF NOT EXISTS idx_eval_fidelity ON evaluations(fidelity, score);
            CREATE TABLE IF NOT EXISTS lineage (
                child_hash TEXT PRIMARY KEY,
                parent_hash TEXT,
                mutation TEXT
            );
            CREATE TABLE IF NOT EXISTS meta (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS ratings (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ruleset_hash TEXT NOT NULL,
                json TEXT NOT NULL,
                created_at REAL NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_ratings_hash ON ratings(ruleset_hash);
            CREATE TABLE IF NOT EXISTS hash_aliases (
                alias TEXT PRIMARY KEY,
                primary_hash TEXT NOT NULL
            );
            """
        )
        self.conn.commit()

    def resolve_hash(self, value: str) -> str:
        row = self.conn.execute(
            "SELECT primary_hash FROM hash_aliases WHERE alias=?", (value,)
        ).fetchone()
        return str(row["primary_hash"]) if row else value

    def _register_alias(self, alias: str | None, primary: str) -> None:
        if not alias or alias == primary:
            return
        self.conn.execute(
            "INSERT INTO hash_aliases(alias, primary_hash) VALUES (?, ?) "
            "ON CONFLICT(alias) DO UPDATE SET primary_hash=excluded.primary_hash",
            (alias, primary),
        )

    def close(self) -> None:
        self.conn.close()

    def set_meta(self, key: str, value: Any) -> None:
        self.conn.execute(
            "INSERT INTO meta(key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
            (key, json.dumps(value)),
        )
        self.conn.commit()

    def get_meta(self, key: str, default: Any = None) -> Any:
        row = self.conn.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
        return json.loads(row["value"]) if row else default

    def save_record(
        self,
        record: dict[str, Any],
        parent_hash: str | None = None,
        mutation: dict[str, Any] | None = None,
    ) -> None:
        h = str(record.get("program_hash") or record["ruleset_hash"])
        now = time.time()
        self.conn.execute(
            "INSERT INTO rulesets(hash, json, summary, created_at) VALUES (?, ?, ?, ?) "
            "ON CONFLICT(hash) DO UPDATE SET json=excluded.json, summary=excluded.summary",
            (h, json.dumps(record.get("ruleset", {})), record.get("summary", ""), now),
        )
        self.conn.execute(
            "INSERT INTO evaluations(ruleset_hash, fidelity, score, valid, record_json, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (
                h,
                record.get("fidelity", "full"),
                float(record.get("score", 0.0)),
                1 if record.get("valid") else 0,
                json.dumps(record),
                now,
            ),
        )
        self._register_alias(record.get("legacy_ruleset_hash"), h)
        self._register_alias(record.get("ruleset_hash"), h)
        self._register_alias(record.get("program_hash"), h)
        if parent_hash is not None or mutation is not None:
            parent_resolved = self.resolve_hash(parent_hash) if parent_hash else None
            self.conn.execute(
                "INSERT INTO lineage(child_hash, parent_hash, mutation) VALUES (?, ?, ?) "
                "ON CONFLICT(child_hash) DO UPDATE SET parent_hash=excluded.parent_hash, mutation=excluded.mutation",
                (h, parent_resolved, json.dumps(mutation or {})),
            )
        self.conn.commit()

    def has(self, ruleset_hash: str, fidelity: str) -> bool:
        h = self.resolve_hash(ruleset_hash)
        row = self.conn.execute(
            "SELECT 1 FROM evaluations WHERE ruleset_hash=? AND fidelity=? LIMIT 1",
            (h, fidelity),
        ).fetchone()
        return row is not None

    def known_hashes(self) -> set[str]:
        return {r["ruleset_hash"] for r in self.conn.execute("SELECT DISTINCT ruleset_hash FROM evaluations")}

    def records(
        self,
        fidelity: str | None = None,
        hash_: str | None = None,
        valid_only: bool = False,
        latest_only: bool = True,
    ) -> list[dict[str, Any]]:
        clauses = []
        params: list[Any] = []
        if fidelity is not None:
            clauses.append("fidelity=?")
            params.append(fidelity)
        if hash_ is not None:
            clauses.append("ruleset_hash=?")
            params.append(self.resolve_hash(hash_))
        if valid_only:
            clauses.append("valid=1")
        where = (" WHERE " + " AND ".join(clauses)) if clauses else ""
        rows = self.conn.execute(
            f"SELECT id, record_json FROM evaluations{where} ORDER BY id", params
        ).fetchall()
        records = [json.loads(r["record_json"]) for r in rows]
        if latest_only:
            by_key: dict[tuple[str, str], dict] = {}
            for rec in records:
                by_key[(rec["ruleset_hash"], rec.get("fidelity", ""))] = rec
            records = list(by_key.values())
        return records

    def record_for(self, ruleset_hash: str, fidelity: str | None = None) -> dict[str, Any] | None:
        recs = self.records(fidelity=fidelity, hash_=ruleset_hash)
        if not recs:
            return None
        if fidelity is None:
            # prefer full over proxy if no fidelity was requested
            recs.sort(
                key=lambda r: (r.get("fidelity") == "full", r.get("score", 0.0)),
                reverse=True,
            )
            return recs[0]
        recs.sort(key=lambda r: r.get("score", 0.0))
        return recs[-1]

    def top(self, n: int = 10, fidelity: str = "full", valid_only: bool = True) -> list[dict[str, Any]]:
        recs = self.records(fidelity=fidelity, valid_only=valid_only)
        recs.sort(key=lambda r: r.get("score", 0.0), reverse=True)
        return recs[:n]

    def lineage(self, child_hash: str) -> dict[str, Any] | None:
        child_hash = self.resolve_hash(child_hash)
        row = self.conn.execute(
            "SELECT child_hash, parent_hash, mutation FROM lineage WHERE child_hash=?",
            (child_hash,),
        ).fetchone()
        if not row:
            return None
        return {
            "child_hash": row["child_hash"],
            "parent_hash": row["parent_hash"],
            "mutation": json.loads(row["mutation"]) if row["mutation"] else {},
        }

    def add_rating(self, rating: dict[str, Any]) -> dict[str, Any]:
        from autogamer.human_ratings import normalize_rating

        clean = normalize_rating(rating)
        self.conn.execute(
            "INSERT INTO ratings(ruleset_hash, json, created_at) VALUES (?, ?, ?)",
            (clean["ruleset_hash"], json.dumps(clean), time.time()),
        )
        self.conn.commit()
        return clean

    def ratings(self, ruleset_hash: str | None = None) -> list[dict[str, Any]]:
        if ruleset_hash is None:
            rows = self.conn.execute(
                "SELECT json FROM ratings ORDER BY id"
            ).fetchall()
        else:
            rows = self.conn.execute(
                "SELECT json FROM ratings WHERE ruleset_hash=? ORDER BY id",
                (ruleset_hash,),
            ).fetchall()
        return [json.loads(r["json"]) for r in rows]

    def rating_summary(self, ruleset_hash: str | None = None) -> dict[str, dict[str, Any]]:
        from autogamer.human_ratings import summarize_ratings

        grouped: dict[str, list[dict[str, Any]]] = {}
        for rec in self.ratings(ruleset_hash):
            grouped.setdefault(rec["ruleset_hash"], []).append(rec)
        return {h: summarize_ratings(recs) for h, recs in grouped.items()}

    def count(self, fidelity: str | None = None) -> int:
        if fidelity is None:
            return int(self.conn.execute("SELECT COUNT(*) FROM evaluations").fetchone()[0])
        return int(
            self.conn.execute("SELECT COUNT(*) FROM evaluations WHERE fidelity=?", (fidelity,)).fetchone()[0]
        )
