"""SQLite-backed store for a search run (program-native schema v2)."""

from __future__ import annotations

import json
import os
import sqlite3
import time
from typing import Any

SCHEMA_VERSION = 2


class RunStore:
    def __init__(self, run_dir: str):
        self.run_dir = run_dir
        os.makedirs(run_dir, exist_ok=True)
        self.db_path = os.path.join(run_dir, "state.sqlite")
        self.conn = sqlite3.connect(self.db_path)
        self.conn.row_factory = sqlite3.Row
        self._check_schema()
        self._init_schema()

    def _check_schema(self) -> None:
        row = self.conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='evaluations'"
        ).fetchone()
        if row is not None:
            cols = {
                str(r["name"])
                for r in self.conn.execute("PRAGMA table_info(evaluations)").fetchall()
            }
            if "program_hash" not in cols:
                self.conn.close()
                raise RuntimeError(
                    f"{self.db_path} uses the legacy ruleset schema; "
                    "run `autogamer migrate-run <run_dir> --out <new_dir>` first"
                )

    def _init_schema(self) -> None:
        self.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS programs (
                hash TEXT PRIMARY KEY,
                json TEXT NOT NULL,
                summary TEXT NOT NULL,
                created_at REAL NOT NULL
            );
            CREATE TABLE IF NOT EXISTS evaluations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                program_hash TEXT NOT NULL,
                fidelity TEXT NOT NULL,
                score REAL NOT NULL,
                valid INTEGER NOT NULL,
                record_json TEXT NOT NULL,
                created_at REAL NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_eval_hash ON evaluations(program_hash);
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
                program_hash TEXT NOT NULL,
                json TEXT NOT NULL,
                created_at REAL NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_ratings_hash ON ratings(program_hash);
            """
        )
        self.conn.execute(
            "INSERT INTO meta(key, value) VALUES ('schema_version', ?) "
            "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
            (json.dumps(SCHEMA_VERSION),),
        )
        self.conn.commit()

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
        if not record.get("program_hash"):
            raise ValueError("evaluation record needs program_hash")
        if record.get("program") is None:
            raise ValueError("evaluation record needs program")
        h = str(record["program_hash"])
        now = time.time()
        self.conn.execute(
            "INSERT INTO programs(hash, json, summary, created_at) VALUES (?, ?, ?, ?) "
            "ON CONFLICT(hash) DO UPDATE SET json=excluded.json, summary=excluded.summary",
            (h, json.dumps(record["program"]), record.get("summary", ""), now),
        )
        self.conn.execute(
            "INSERT INTO evaluations(program_hash, fidelity, score, valid, record_json, created_at) "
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
        if parent_hash is not None or mutation is not None:
            self.conn.execute(
                "INSERT INTO lineage(child_hash, parent_hash, mutation) VALUES (?, ?, ?) "
                "ON CONFLICT(child_hash) DO UPDATE SET parent_hash=excluded.parent_hash, mutation=excluded.mutation",
                (h, parent_hash, json.dumps(mutation or {})),
            )
        self.conn.commit()

    def update_record(
        self,
        program_hash: str,
        fidelity: str,
        patch: dict[str, Any],
    ) -> dict[str, Any] | None:
        """Merge ``patch`` into the latest stored record for a hash/fidelity.

        Used to annotate in-loop confirmation state on the original full record
        without adding another evaluation row (which would inflate counts).
        """
        row = self.conn.execute(
            "SELECT id, record_json FROM evaluations "
            "WHERE program_hash=? AND fidelity=? ORDER BY id DESC LIMIT 1",
            (program_hash, fidelity),
        ).fetchone()
        if row is None:
            return None
        rec = json.loads(row["record_json"])
        rec.update(patch)
        self.conn.execute(
            "UPDATE evaluations SET record_json=? WHERE id=?",
            (json.dumps(rec), row["id"]),
        )
        self.conn.commit()
        return rec

    def has(self, program_hash: str, fidelity: str) -> bool:
        row = self.conn.execute(
            "SELECT 1 FROM evaluations WHERE program_hash=? AND fidelity=? LIMIT 1",
            (program_hash, fidelity),
        ).fetchone()
        return row is not None

    def known_hashes(self) -> set[str]:
        return {
            r["program_hash"]
            for r in self.conn.execute("SELECT DISTINCT program_hash FROM evaluations")
        }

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
            clauses.append("program_hash=?")
            params.append(hash_)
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
                by_key[(rec["program_hash"], rec.get("fidelity", ""))] = rec
            records = list(by_key.values())
        return records

    def record_for(self, program_hash: str, fidelity: str | None = None) -> dict[str, Any] | None:
        recs = self.records(fidelity=fidelity, hash_=program_hash)
        if not recs:
            return None
        if fidelity is None:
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
            "INSERT INTO ratings(program_hash, json, created_at) VALUES (?, ?, ?)",
            (clean["program_hash"], json.dumps(clean), time.time()),
        )
        self.conn.commit()
        return clean

    def ratings(self, program_hash: str | None = None) -> list[dict[str, Any]]:
        if program_hash is None:
            rows = self.conn.execute("SELECT json FROM ratings ORDER BY id").fetchall()
        else:
            rows = self.conn.execute(
                "SELECT json FROM ratings WHERE program_hash=? ORDER BY id",
                (program_hash,),
            ).fetchall()
        return [json.loads(r["json"]) for r in rows]

    def rating_summary(self, program_hash: str | None = None) -> dict[str, dict[str, Any]]:
        from autogamer.human_ratings import summarize_ratings

        grouped: dict[str, list[dict[str, Any]]] = {}
        for rec in self.ratings(program_hash):
            grouped.setdefault(rec["program_hash"], []).append(rec)
        return {h: summarize_ratings(recs) for h, recs in grouped.items()}

    def count(self, fidelity: str | None = None) -> int:
        if fidelity is None:
            return int(self.conn.execute("SELECT COUNT(*) FROM evaluations").fetchone()[0])
        return int(
            self.conn.execute(
                "SELECT COUNT(*) FROM evaluations WHERE fidelity=?", (fidelity,)
            ).fetchone()[0]
        )
