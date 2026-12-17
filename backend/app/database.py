import json
import os
import sqlite3
from pathlib import Path


DATA_DIR = Path(
    os.getenv("LEAFLENS_DATA_DIR", Path(__file__).resolve().parents[2] / "data")
)
DB_PATH = DATA_DIR / "leaflens.db"


def get_connection() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(DB_PATH)
    connection.row_factory = sqlite3.Row
    return connection


def initialize_database() -> None:
    with get_connection() as connection:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                model_id TEXT NOT NULL,
                predicted_class TEXT NOT NULL,
                confidence REAL NOT NULL,
                top_predictions TEXT NOT NULL,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
            """
        )


def add_prediction(
    model_id: str,
    predicted_class: str,
    confidence: float,
    top_predictions: list[dict],
) -> None:
    with get_connection() as connection:
        connection.execute(
            """
            INSERT INTO predictions
                (model_id, predicted_class, confidence, top_predictions)
            VALUES (?, ?, ?, ?)
            """,
            (
                model_id,
                predicted_class,
                confidence,
                json.dumps(top_predictions),
            ),
        )


def list_predictions(limit: int = 20) -> list[dict]:
    with get_connection() as connection:
        rows = connection.execute(
            """
            SELECT id, model_id, predicted_class, confidence,
                   top_predictions, created_at
            FROM predictions
            ORDER BY id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()

    return [
        {
            "id": row["id"],
            "model_id": row["model_id"],
            "predicted_class": row["predicted_class"],
            "confidence": row["confidence"],
            "top_predictions": json.loads(row["top_predictions"]),
            "created_at": row["created_at"],
        }
        for row in rows
    ]
