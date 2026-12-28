"""SQLite repository for health records, alerts, and users, plus CSV history logging."""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional, Tuple, Union

import pandas as pd

from cardynex_core.config import DEFAULT_DB_PATH
from cardynex_core.schemas import AlertRecord, HealthRecord


class HealthRepository:
    """Thread-safe, configurable SQLite store defaulting to in-memory processing (`:memory:`)."""

    def __init__(self, db_path: Union[str, Path] = DEFAULT_DB_PATH) -> None:
        self._is_memory = str(db_path) == ":memory:"
        self.db_path = Path(db_path) if not self._is_memory else Path(":memory:")
        if not self._is_memory:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(
            ":memory:" if self._is_memory else str(self.db_path),
            check_same_thread=False,
        )
        self._initialize_schema()

    @property
    def is_in_memory(self) -> bool:
        return self._is_memory

    def _initialize_schema(self) -> None:
        cursor = self._conn.cursor()
        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT UNIQUE,
                name TEXT,
                email TEXT,
                password BLOB
            )
            """
        )
        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS health_records (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT,
                timestamp TEXT,
                heart_rate REAL,
                blood_pressure REAL,
                cholesterol REAL,
                risk_probability REAL,
                recommendation TEXT
            )
            """
        )
        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS alerts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT,
                timestamp TEXT,
                severity TEXT,
                message TEXT
            )
            """
        )
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> "HealthRepository":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    # -----------------------------
    # Health Records
    # -----------------------------

    def save_health_record(
        self,
        username: str,
        heart_rate: float,
        blood_pressure: float,
        cholesterol: float,
        risk_probability: float,
        recommendation: str,
        timestamp: Optional[str] = None,
    ) -> HealthRecord:
        ts = timestamp or datetime.now(timezone.utc).isoformat()
        cursor = self._conn.cursor()
        cursor.execute(
            """
            INSERT INTO health_records (
                username, timestamp, heart_rate, blood_pressure,
                cholesterol, risk_probability, recommendation
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                username,
                ts,
                float(heart_rate),
                float(blood_pressure),
                float(cholesterol),
                float(risk_probability),
                recommendation,
            ),
        )
        self._conn.commit()
        return HealthRecord(
            id=cursor.lastrowid,
            username=username,
            timestamp=ts,
            heart_rate=float(heart_rate),
            blood_pressure=float(blood_pressure),
            cholesterol=float(cholesterol),
            risk_probability=float(risk_probability),
            recommendation=recommendation,
        )

    def get_health_records(self, username: str) -> List[HealthRecord]:
        cursor = self._conn.cursor()
        cursor.execute(
            """
            SELECT id, username, timestamp, heart_rate, blood_pressure,
                   cholesterol, risk_probability, recommendation
            FROM health_records
            WHERE username = ?
            ORDER BY id ASC
            """,
            (username,),
        )
        rows = cursor.fetchall()
        return [
            HealthRecord(
                id=row[0],
                username=row[1],
                timestamp=row[2],
                heart_rate=float(row[3]),
                blood_pressure=float(row[4]),
                cholesterol=float(row[5]),
                risk_probability=float(row[6]),
                recommendation=row[7],
            )
            for row in rows
        ]

    # -----------------------------
    # Alerts
    # -----------------------------

    def create_alert(
        self,
        username: str,
        severity: str,
        message: str,
        timestamp: Optional[str] = None,
    ) -> AlertRecord:
        ts = timestamp or datetime.now(timezone.utc).isoformat()
        cursor = self._conn.cursor()
        cursor.execute(
            """
            INSERT INTO alerts (username, timestamp, severity, message)
            VALUES (?, ?, ?, ?)
            """,
            (username, ts, severity, message),
        )
        self._conn.commit()
        return AlertRecord(
            id=cursor.lastrowid,
            username=username,
            timestamp=ts,
            severity=severity,
            message=message,
        )

    def get_alerts(self, username: str) -> List[AlertRecord]:
        cursor = self._conn.cursor()
        cursor.execute(
            """
            SELECT id, username, timestamp, severity, message
            FROM alerts
            WHERE username = ?
            ORDER BY id DESC
            """,
            (username,),
        )
        rows = cursor.fetchall()
        return [
            AlertRecord(
                id=row[0],
                username=row[1],
                timestamp=row[2],
                severity=row[3],
                message=row[4],
            )
            for row in rows
        ]

    # -----------------------------
    # Users (low-level helpers)
    # -----------------------------

    def insert_user(
        self,
        username: str,
        name: str,
        email: str,
        password_hash: bytes,
    ) -> bool:
        cursor = self._conn.cursor()
        cursor.execute("SELECT id FROM users WHERE username = ?", (username,))
        if cursor.fetchone() is not None:
            return False
        cursor.execute(
            """
            INSERT INTO users (username, name, email, password)
            VALUES (?, ?, ?, ?)
            """,
            (username, name, email, password_hash),
        )
        self._conn.commit()
        return True

    def get_user_password_hash(self, username: str) -> Optional[bytes]:
        cursor = self._conn.cursor()
        cursor.execute("SELECT password FROM users WHERE username = ?", (username,))
        row: Optional[Tuple[bytes]] = cursor.fetchone()
        return row[0] if row else None


def append_health_record_csv(
    csv_path: Union[str, Path],
    heart_rate: float,
    blood_pressure: float,
    cholesterol: float,
    risk_probability: float,
    recommendation: str,
    timestamp: Optional[str] = None,
) -> Path:
    """Append a single health record to a CSV history file."""
    path = Path(csv_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    record = pd.DataFrame(
        [
            {
                "timestamp": timestamp or datetime.now(timezone.utc).isoformat(),
                "heart_rate": float(heart_rate),
                "blood_pressure": float(blood_pressure),
                "cholesterol": float(cholesterol),
                "risk_probability": float(risk_probability),
                "recommendation": recommendation,
            }
        ]
    )
    if path.exists():
        existing_df = pd.read_csv(path)
        updated_df = pd.concat([existing_df, record], ignore_index=True)
        updated_df.to_csv(path, index=False)
    else:
        record.to_csv(path, index=False)
    return path
