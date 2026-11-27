"""SQLite persistence layer for projects, consents, samples, training jobs, audit logs, and alerts."""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Dict, Iterator, List, Optional

from app.config import DB_PATH


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def init_db() -> None:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with get_conn() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS projects (
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                speaker_name TEXT NOT NULL,
                language TEXT NOT NULL DEFAULT 'ar-en',
                description TEXT DEFAULT '',
                consent_verified INTEGER NOT NULL DEFAULT 0,
                status TEXT NOT NULL DEFAULT 'created',
                architecture TEXT DEFAULT 'sv2tts',
                model_path TEXT DEFAULT '',
                metrics_json TEXT DEFAULT '{}',
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS consents (
                id TEXT PRIMARY KEY,
                project_id TEXT NOT NULL,
                signer_name TEXT NOT NULL,
                consent_phrase TEXT NOT NULL,
                proof_sha256 TEXT NOT NULL,
                encrypted_proof_path TEXT NOT NULL,
                verified_at TEXT NOT NULL,
                FOREIGN KEY (project_id) REFERENCES projects(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS samples (
                id TEXT PRIMARY KEY,
                project_id TEXT NOT NULL,
                filename TEXT NOT NULL,
                encrypted_path TEXT NOT NULL,
                sha256 TEXT NOT NULL,
                duration_sec REAL NOT NULL,
                sample_rate INTEGER NOT NULL,
                rms_db REAL NOT NULL,
                snr_db REAL NOT NULL,
                f0_hz REAL NOT NULL,
                spectral_centroid_hz REAL NOT NULL,
                embedding_json TEXT NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY (project_id) REFERENCES projects(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS training_jobs (
                id TEXT PRIMARY KEY,
                project_id TEXT NOT NULL,
                architecture TEXT NOT NULL,
                epochs INTEGER NOT NULL,
                learning_rate REAL NOT NULL,
                current_epoch INTEGER NOT NULL DEFAULT 0,
                loss REAL DEFAULT 0.0,
                similarity REAL DEFAULT 0.0,
                estimated_mos REAL DEFAULT 0.0,
                status TEXT NOT NULL DEFAULT 'queued',
                error_message TEXT DEFAULT '',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                FOREIGN KEY (project_id) REFERENCES projects(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS audit_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                action TEXT NOT NULL,
                project_id TEXT DEFAULT '',
                actor_ip TEXT DEFAULT '',
                details_json TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS abuse_alerts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                project_id TEXT NOT NULL,
                actor_ip TEXT NOT NULL,
                severity TEXT NOT NULL,
                risk_score INTEGER NOT NULL,
                reasons_json TEXT NOT NULL,
                text_sha256 TEXT NOT NULL,
                blocked INTEGER NOT NULL
            );
            """
        )


@contextmanager
def get_conn() -> Iterator[sqlite3.Connection]:
    conn = sqlite3.connect(str(DB_PATH), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def row_to_dict(row: Optional[sqlite3.Row]) -> Optional[Dict[str, Any]]:
    if row is None:
        return None
    d = dict(row)
    for k in ("metrics_json", "embedding_json", "details_json", "reasons_json"):
        if k in d and isinstance(d[k], str):
            try:
                d[k.replace("_json", "")] = json.loads(d[k])
            except Exception:
                d[k.replace("_json", "")] = {}
    return d


def log_audit(action: str, project_id: str = "", actor_ip: str = "", details: Optional[Dict[str, Any]] = None) -> None:
    with get_conn() as conn:
        conn.execute(
            "INSERT INTO audit_logs (timestamp, action, project_id, actor_ip, details_json) VALUES (?, ?, ?, ?, ?)",
            (utc_now(), action, project_id, actor_ip, json.dumps(details or {})),
        )


def log_abuse_alert(
    project_id: str,
    actor_ip: str,
    severity: str,
    risk_score: int,
    reasons: List[str],
    text_sha256: str,
    blocked: bool,
) -> Dict[str, Any]:
    ts = utc_now()
    with get_conn() as conn:
        cur = conn.execute(
            """
            INSERT INTO abuse_alerts (timestamp, project_id, actor_ip, severity, risk_score, reasons_json, text_sha256, blocked)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (ts, project_id, actor_ip, severity, risk_score, json.dumps(reasons), text_sha256, 1 if blocked else 0),
        )
        alert_id = cur.lastrowid
    return {
        "id": alert_id,
        "timestamp": ts,
        "project_id": project_id,
        "actor_ip": actor_ip,
        "severity": severity,
        "risk_score": risk_score,
        "reasons": reasons,
        "text_sha256": text_sha256,
        "blocked": blocked,
    }
