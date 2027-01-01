"""Shared on-disk evaluation cache, keyed by evaluation config fingerprint + program hash."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import sqlite3
import time
from typing import Any

from autogamer.eval.evaluate import EvalConfig

# Bump whenever evaluation semantics or the model architecture change so old
# cached results are not silently mixed with new ones.
CACHE_SCHEMA_VERSION = "14"


def default_cache_path() -> str:
    base = os.environ.get("AUTOGAMER_CACHE_DIR")
    if not base:
        base = os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache")
        base = os.path.join(base, "autogamer")
    return os.path.join(base, "evaluations.sqlite")


def config_fingerprint(cfg: EvalConfig) -> str:
    payload = cfg.to_dict()
    payload["_schema"] = CACHE_SCHEMA_VERSION
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:20]


def cacheable_record(record: dict[str, Any]) -> bool:
    """Validation failures are deterministic and cacheable; runtime errors are not."""
    if record.get("valid"):
        return True
    for err in record.get("errors") or []:
        if str(err).startswith("evaluation error:"):
            return False
    return True


class EvalCache:
    """SQLite cache of evaluation records plus the final model files of full/verified evals."""

    def __init__(self, path: str):
        self.path = path
        parent = os.path.dirname(os.path.abspath(path))
        if parent:
            os.makedirs(parent, exist_ok=True)
        self.models_dir = os.path.join(parent, "autogamer_models")
        os.makedirs(self.models_dir, exist_ok=True)
        self.conn = sqlite3.connect(path, timeout=30.0)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS program_cache (
                fingerprint TEXT NOT NULL,
                program_hash TEXT NOT NULL,
                fidelity TEXT NOT NULL,
                score REAL NOT NULL,
                valid INTEGER NOT NULL,
                record_json TEXT NOT NULL,
                created_at REAL NOT NULL,
                PRIMARY KEY (fingerprint, program_hash, fidelity)
            )
            """
        )
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()

    def get(self, fingerprint: str, program_hash: str, fidelity: str) -> dict[str, Any] | None:
        row = self.conn.execute(
            "SELECT record_json FROM program_cache WHERE fingerprint=? AND program_hash=? AND fidelity=?",
            (fingerprint, program_hash, fidelity),
        ).fetchone()
        if row is None:
            return None
        return json.loads(row["record_json"])

    def put(self, fingerprint: str, program_hash: str, record: dict[str, Any]) -> None:
        if not cacheable_record(record):
            return
        clean = json.loads(json.dumps(record))
        clean.pop("cache_hit", None)
        clean.pop("duration_s", None)
        self.conn.execute(
            "INSERT INTO program_cache(fingerprint, program_hash, fidelity, score, valid, record_json, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?) "
            "ON CONFLICT(fingerprint, program_hash, fidelity) DO UPDATE SET "
            "score=excluded.score, valid=excluded.valid, record_json=excluded.record_json, created_at=excluded.created_at",
            (
                fingerprint,
                program_hash,
                record.get("fidelity", ""),
                float(record.get("score", 0.0)),
                1 if record.get("valid") else 0,
                json.dumps(clean),
                time.time(),
            ),
        )
        self.conn.commit()

    def _model_path(self, fingerprint: str, program_hash: str, seed: int) -> str:
        return os.path.join(self.models_dir, f"{fingerprint}__{program_hash}__s{seed}.pt")

    def store_models(self, fingerprint: str, program_hash: str, from_dir: str, seeds: int) -> None:
        if not from_dir:
            return
        for seed in range(seeds):
            src = os.path.join(from_dir, f"{program_hash}_s{seed}.pt")
            if os.path.exists(src):
                try:
                    shutil.copy2(src, self._model_path(fingerprint, program_hash, seed))
                except OSError:
                    pass

    def restore_models(self, fingerprint: str, program_hash: str, to_dir: str | None, seeds: int) -> int:
        if not to_dir:
            return 0
        os.makedirs(to_dir, exist_ok=True)
        restored = 0
        for seed in range(seeds):
            src = self._model_path(fingerprint, program_hash, seed)
            if os.path.exists(src):
                try:
                    shutil.copy2(src, os.path.join(to_dir, f"{program_hash}_s{seed}.pt"))
                    restored += 1
                except OSError:
                    pass
        return restored

    def count(self) -> int:
        return int(self.conn.execute("SELECT COUNT(*) FROM program_cache").fetchone()[0])
