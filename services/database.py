"""SQLite helpers for smart waste detection records."""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator


SCHEMA = """
CREATE TABLE IF NOT EXISTS detections (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    image_path TEXT NOT NULL,
    source TEXT NOT NULL CHECK (source IN ('upload', 'camera')),
    predicted_class TEXT NOT NULL,
    confidence REAL NOT NULL,
    yolo_predicted_class TEXT,
    yolo_confidence REAL,
    decision_source TEXT NOT NULL DEFAULT 'yolo',
    rl_suggested_class TEXT,
    needs_review INTEGER NOT NULL DEFAULT 0,
    class_probabilities_json TEXT,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_detections_created_at
ON detections (created_at DESC);

CREATE TABLE IF NOT EXISTS feedback (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    detection_id INTEGER NOT NULL,
    predicted_class TEXT NOT NULL,
    correct_label TEXT NOT NULL,
    reward INTEGER NOT NULL CHECK (reward IN (-1, 1)),
    used_for_retraining INTEGER NOT NULL DEFAULT 0,
    retrain_image_path TEXT,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (detection_id) REFERENCES detections (id)
);

CREATE INDEX IF NOT EXISTS idx_feedback_detection_id
ON feedback (detection_id);

CREATE TABLE IF NOT EXISTS rl_decisions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    detection_id INTEGER NOT NULL,
    yolo_predicted_class TEXT NOT NULL,
    yolo_confidence REAL NOT NULL,
    final_class TEXT NOT NULL,
    decision_source TEXT NOT NULL,
    confidence_threshold REAL NOT NULL,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (detection_id) REFERENCES detections (id)
);

CREATE INDEX IF NOT EXISTS idx_rl_decisions_detection_id
ON rl_decisions (detection_id);

CREATE TABLE IF NOT EXISTS retraining_thresholds (
    class_name TEXT PRIMARY KEY,
    threshold_value INTEGER NOT NULL DEFAULT 10
);

CREATE TABLE IF NOT EXISTS app_settings (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS model_versions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    model_path TEXT NOT NULL,
    version_name TEXT NOT NULL,
    training_status TEXT NOT NULL,
    is_active INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_model_versions_active
ON model_versions (is_active, created_at DESC);

CREATE TABLE IF NOT EXISTS notifications (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    title TEXT NOT NULL,
    message TEXT NOT NULL,
    event_type TEXT NOT NULL,
    is_read INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_notifications_created_at
ON notifications (created_at DESC);

CREATE TABLE IF NOT EXISTS retraining_logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    start_time TEXT NOT NULL,
    end_time TEXT,
    status TEXT NOT NULL,
    feedback_image_count INTEGER NOT NULL DEFAULT 0,
    model_output_path TEXT,
    message TEXT
);

CREATE INDEX IF NOT EXISTS idx_retraining_logs_start_time
ON retraining_logs (start_time DESC);
"""


DETECTION_COLUMNS = {
    "yolo_predicted_class": "TEXT",
    "yolo_confidence": "REAL",
    "decision_source": "TEXT NOT NULL DEFAULT 'yolo'",
    "rl_suggested_class": "TEXT",
    "needs_review": "INTEGER NOT NULL DEFAULT 0",
    "class_probabilities_json": "TEXT",
}

FEEDBACK_COLUMNS = {
    "used_for_retraining": "INTEGER NOT NULL DEFAULT 0",
    "retrain_image_path": "TEXT",
}


@contextmanager
def connect(database_path: Path) -> Iterator[sqlite3.Connection]:
    connection = sqlite3.connect(database_path)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    try:
        yield connection
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def init_db(database_path: Path) -> None:
    database_path.parent.mkdir(parents=True, exist_ok=True)
    with connect(database_path) as connection:
        connection.executescript(SCHEMA)
        existing_columns = {
            row["name"] for row in connection.execute("PRAGMA table_info(detections)")
        }
        for column_name, definition in DETECTION_COLUMNS.items():
            if column_name not in existing_columns:
                connection.execute(
                    f"ALTER TABLE detections ADD COLUMN {column_name} {definition}"
                )

        existing_feedback_columns = {
            row["name"] for row in connection.execute("PRAGMA table_info(feedback)")
        }
        for column_name, definition in FEEDBACK_COLUMNS.items():
            if column_name not in existing_feedback_columns:
                connection.execute(
                    f"ALTER TABLE feedback ADD COLUMN {column_name} {definition}"
                )
        connection.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_feedback_retraining
            ON feedback (correct_label, used_for_retraining)
            """
        )
        connection.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_detections_needs_review
            ON detections (needs_review, created_at DESC)
            """
        )


def insert_detection(
    database_path: Path,
    *,
    image_path: str,
    source: str,
    predicted_class: str,
    confidence: float,
    yolo_predicted_class: str | None = None,
    yolo_confidence: float | None = None,
    decision_source: str = "yolo",
    rl_suggested_class: str | None = None,
    needs_review: bool = False,
    class_probabilities_json: str | None = None,
) -> int:
    with connect(database_path) as connection:
        cursor = connection.execute(
            """
            INSERT INTO detections (
                image_path,
                source,
                predicted_class,
                confidence,
                yolo_predicted_class,
                yolo_confidence,
                decision_source,
                rl_suggested_class,
                needs_review,
                class_probabilities_json
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                image_path,
                source,
                predicted_class,
                confidence,
                yolo_predicted_class or predicted_class,
                yolo_confidence if yolo_confidence is not None else confidence,
                decision_source,
                rl_suggested_class,
                1 if needs_review else 0,
                class_probabilities_json,
            ),
        )
        return int(cursor.lastrowid)


def detection_select_columns() -> str:
    return """
        id,
        image_path,
        source,
        predicted_class,
        confidence,
        yolo_predicted_class,
        yolo_confidence,
        decision_source,
        rl_suggested_class,
        needs_review,
        class_probabilities_json,
        created_at
    """


def get_recent_detections(database_path: Path, *, limit: int = 10) -> list[dict[str, Any]]:
    with connect(database_path) as connection:
        rows = connection.execute(
            """
            SELECT
                """ + detection_select_columns() + """
            FROM detections
            ORDER BY created_at DESC, id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
    return [dict(row) for row in rows]


def get_detection(database_path: Path, detection_id: int) -> dict[str, Any] | None:
    with connect(database_path) as connection:
        row = connection.execute(
            """
            SELECT
                """ + detection_select_columns() + """
            FROM detections
            WHERE id = ?
            """,
            (detection_id,),
        ).fetchone()
    return dict(row) if row else None


def get_all_detections(
    database_path: Path,
    *,
    source: str | None = None,
    predicted_class: str | None = None,
    feedback_status: str | None = None,
    date_from: str | None = None,
    date_to: str | None = None,
    needs_review: bool | None = None,
) -> list[dict[str, Any]]:
    clauses = []
    params: list[Any] = []
    if source:
        clauses.append("d.source = ?")
        params.append(source)
    if predicted_class:
        clauses.append("d.predicted_class = ?")
        params.append(predicted_class)
    if date_from:
        clauses.append("date(d.created_at) >= date(?)")
        params.append(date_from)
    if date_to:
        clauses.append("date(d.created_at) <= date(?)")
        params.append(date_to)
    if needs_review is not None:
        clauses.append("d.needs_review = ?")
        params.append(1 if needs_review else 0)
    if feedback_status == "correct":
        clauses.append("f.reward = 1")
    elif feedback_status == "wrong":
        clauses.append("f.reward = -1")
    elif feedback_status == "none":
        clauses.append("f.id IS NULL")

    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    with connect(database_path) as connection:
        rows = connection.execute(
            f"""
            SELECT
                d.id,
                d.image_path,
                d.source,
                d.predicted_class,
                d.confidence,
                d.yolo_predicted_class,
                d.yolo_confidence,
                d.decision_source,
                d.rl_suggested_class,
                d.needs_review,
                d.class_probabilities_json,
                d.created_at
            FROM detections d
            LEFT JOIN feedback f ON f.detection_id = d.id
            {where_sql}
            ORDER BY d.created_at DESC, d.id DESC
            """,
            params,
        ).fetchall()
    return [dict(row) for row in rows]


def delete_detection(database_path: Path, detection_id: int) -> bool:
    with connect(database_path) as connection:
        connection.execute("DELETE FROM feedback WHERE detection_id = ?", (detection_id,))
        connection.execute("DELETE FROM rl_decisions WHERE detection_id = ?", (detection_id,))
        cursor = connection.execute(
            "DELETE FROM detections WHERE id = ?",
            (detection_id,),
        )
        return cursor.rowcount > 0


def refresh_detection_review_flags(database_path: Path, confidence_threshold: float) -> None:
    with connect(database_path) as connection:
        connection.execute(
            """
            UPDATE detections
            SET needs_review = CASE
                WHEN COALESCE(yolo_confidence, confidence) < ? THEN 1
                ELSE 0
            END
            """,
            (confidence_threshold,),
        )


def insert_feedback(
    database_path: Path,
    *,
    detection_id: int,
    predicted_class: str,
    correct_label: str,
    reward: int,
    retrain_image_path: str | None = None,
) -> int:
    with connect(database_path) as connection:
        connection.execute("DELETE FROM feedback WHERE detection_id = ?", (detection_id,))
        cursor = connection.execute(
            """
            INSERT INTO feedback (
                detection_id,
                predicted_class,
                correct_label,
                reward,
                used_for_retraining,
                retrain_image_path
            )
            VALUES (?, ?, ?, ?, 0, ?)
            """,
            (detection_id, predicted_class, correct_label, reward, retrain_image_path),
        )
        return int(cursor.lastrowid)


def get_feedback_for_detection(
    database_path: Path, detection_id: int
) -> dict[str, Any] | None:
    with connect(database_path) as connection:
        row = connection.execute(
            """
            SELECT
                id,
                detection_id,
                predicted_class,
                correct_label,
                reward,
                used_for_retraining,
                retrain_image_path,
                created_at
            FROM feedback
            WHERE detection_id = ?
            ORDER BY id DESC
            LIMIT 1
            """,
            (detection_id,),
        ).fetchone()
    return dict(row) if row else None


def get_feedback_lookup(database_path: Path) -> dict[int, dict[str, Any]]:
    with connect(database_path) as connection:
        rows = connection.execute(
            """
            SELECT
                id,
                detection_id,
                predicted_class,
                correct_label,
                reward,
                used_for_retraining,
                retrain_image_path,
                created_at
            FROM feedback
            ORDER BY id DESC
            """
        ).fetchall()
    return {int(row["detection_id"]): dict(row) for row in rows}


def get_class_accuracy_estimates(
    database_path: Path, class_names: list[str]
) -> dict[str, dict[str, Any]]:
    with connect(database_path) as connection:
        rows = connection.execute(
            """
            SELECT
                d.predicted_class AS class_name,
                COUNT(f.id) AS feedback_count,
                SUM(CASE WHEN f.reward = 1 THEN 1 ELSE 0 END) AS correct_count
            FROM detections d
            JOIN feedback f ON f.detection_id = d.id
            GROUP BY d.predicted_class
            """
        ).fetchall()

    found = {}
    for row in rows:
        feedback_count = int(row["feedback_count"] or 0)
        correct_count = int(row["correct_count"] or 0)
        accuracy = (correct_count / feedback_count) if feedback_count else None
        found[str(row["class_name"])] = {
            "feedback_count": feedback_count,
            "correct_count": correct_count,
            "accuracy": accuracy,
        }

    return {
        class_name: found.get(
            class_name,
            {"feedback_count": 0, "correct_count": 0, "accuracy": None},
        )
        for class_name in class_names
    }


def get_review_queue_count(database_path: Path) -> int:
    with connect(database_path) as connection:
        row = connection.execute(
            """
            SELECT COUNT(*) AS review_count
            FROM detections d
            LEFT JOIN feedback f ON f.detection_id = d.id
            WHERE d.needs_review = 1
              AND f.id IS NULL
            """
        ).fetchone()
    return int(row["review_count"]) if row else 0


def get_rl_label_scores(database_path: Path, yolo_predicted_class: str) -> list[dict[str, Any]]:
    with connect(database_path) as connection:
        rows = connection.execute(
            """
            SELECT correct_label, SUM(reward) AS score, COUNT(*) AS feedback_count
            FROM feedback
            WHERE predicted_class = ?
            GROUP BY correct_label
            ORDER BY score DESC, feedback_count DESC, correct_label ASC
            """,
            (yolo_predicted_class,),
        ).fetchall()
    return [dict(row) for row in rows]


def get_global_rl_label_scores(database_path: Path) -> list[dict[str, Any]]:
    with connect(database_path) as connection:
        rows = connection.execute(
            """
            SELECT correct_label, SUM(reward) AS score, COUNT(*) AS feedback_count
            FROM feedback
            GROUP BY correct_label
            ORDER BY score DESC, feedback_count DESC, correct_label ASC
            """
        ).fetchall()
    return [dict(row) for row in rows]


def insert_rl_decision(
    database_path: Path,
    *,
    detection_id: int,
    yolo_predicted_class: str,
    yolo_confidence: float,
    final_class: str,
    decision_source: str,
    confidence_threshold: float,
) -> int:
    with connect(database_path) as connection:
        cursor = connection.execute(
            """
            INSERT INTO rl_decisions (
                detection_id,
                yolo_predicted_class,
                yolo_confidence,
                final_class,
                decision_source,
                confidence_threshold
            )
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                detection_id,
                yolo_predicted_class,
                yolo_confidence,
                final_class,
                decision_source,
                confidence_threshold,
            ),
        )
        return int(cursor.lastrowid)


def get_setting(database_path: Path, key: str, default: str | None = None) -> str | None:
    with connect(database_path) as connection:
        row = connection.execute(
            "SELECT value FROM app_settings WHERE key = ?",
            (key,),
        ).fetchone()
    return str(row["value"]) if row else default


def set_setting(database_path: Path, key: str, value: str) -> None:
    with connect(database_path) as connection:
        connection.execute(
            """
            INSERT INTO app_settings (key, value)
            VALUES (?, ?)
            ON CONFLICT(key) DO UPDATE SET value = excluded.value
            """,
            (key, value),
        )


def get_retraining_thresholds(
    database_path: Path, class_names: list[str], *, default: int = 10
) -> dict[str, int]:
    with connect(database_path) as connection:
        rows = connection.execute(
            "SELECT class_name, threshold_value FROM retraining_thresholds"
        ).fetchall()
    found = {str(row["class_name"]): int(row["threshold_value"]) for row in rows}
    return {class_name: found.get(class_name, default) for class_name in class_names}


def set_retraining_thresholds(database_path: Path, thresholds: dict[str, int]) -> None:
    with connect(database_path) as connection:
        for class_name, threshold in thresholds.items():
            connection.execute(
                """
                INSERT INTO retraining_thresholds (class_name, threshold_value)
                VALUES (?, ?)
                ON CONFLICT(class_name) DO UPDATE SET threshold_value = excluded.threshold_value
                """,
                (class_name, max(1, int(threshold))),
            )


def get_unused_retraining_counts(database_path: Path, class_names: list[str]) -> dict[str, int]:
    with connect(database_path) as connection:
        rows = connection.execute(
            """
            SELECT correct_label, COUNT(*) AS image_count
            FROM feedback
            WHERE used_for_retraining = 0
              AND retrain_image_path IS NOT NULL
            GROUP BY correct_label
            """
        ).fetchall()
    found = {str(row["correct_label"]): int(row["image_count"]) for row in rows}
    return {class_name: found.get(class_name, 0) for class_name in class_names}


def get_unused_retraining_feedback_ids(database_path: Path) -> list[int]:
    with connect(database_path) as connection:
        rows = connection.execute(
            """
            SELECT id
            FROM feedback
            WHERE used_for_retraining = 0
              AND retrain_image_path IS NOT NULL
            ORDER BY id ASC
            """
        ).fetchall()
    return [int(row["id"]) for row in rows]


def get_unused_retraining_feedback_items(database_path: Path) -> list[dict[str, Any]]:
    with connect(database_path) as connection:
        rows = connection.execute(
            """
            SELECT
                id,
                detection_id,
                correct_label,
                retrain_image_path,
                created_at
            FROM feedback
            WHERE used_for_retraining = 0
              AND retrain_image_path IS NOT NULL
            ORDER BY id ASC
            """
        ).fetchall()
    return [dict(row) for row in rows]


def mark_feedback_used_for_retraining(database_path: Path, feedback_ids: list[int]) -> None:
    if not feedback_ids:
        return
    placeholders = ",".join("?" for _ in feedback_ids)
    with connect(database_path) as connection:
        connection.execute(
            f"UPDATE feedback SET used_for_retraining = 1 WHERE id IN ({placeholders})",
            feedback_ids,
        )


def insert_model_version(
    database_path: Path,
    *,
    model_path: str,
    version_name: str,
    training_status: str,
    is_active: bool = False,
) -> int:
    with connect(database_path) as connection:
        if is_active:
            connection.execute("UPDATE model_versions SET is_active = 0")
        cursor = connection.execute(
            """
            INSERT INTO model_versions (model_path, version_name, training_status, is_active)
            VALUES (?, ?, ?, ?)
            """,
            (model_path, version_name, training_status, 1 if is_active else 0),
        )
        return int(cursor.lastrowid)


def get_model_versions(database_path: Path) -> list[dict[str, Any]]:
    with connect(database_path) as connection:
        rows = connection.execute(
            """
            SELECT id, model_path, version_name, training_status, is_active, created_at
            FROM model_versions
            ORDER BY created_at DESC, id DESC
            """
        ).fetchall()
    return [dict(row) for row in rows]


def get_active_model_version(database_path: Path) -> dict[str, Any] | None:
    with connect(database_path) as connection:
        row = connection.execute(
            """
            SELECT id, model_path, version_name, training_status, is_active, created_at
            FROM model_versions
            WHERE is_active = 1
            ORDER BY created_at DESC, id DESC
            LIMIT 1
            """
        ).fetchone()
    return dict(row) if row else None


def get_model_version(database_path: Path, model_version_id: int) -> dict[str, Any] | None:
    with connect(database_path) as connection:
        row = connection.execute(
            """
            SELECT id, model_path, version_name, training_status, is_active, created_at
            FROM model_versions
            WHERE id = ?
            """,
            (model_version_id,),
        ).fetchone()
    return dict(row) if row else None


def activate_model_version(database_path: Path, model_version_id: int) -> bool:
    with connect(database_path) as connection:
        row = connection.execute(
            "SELECT id FROM model_versions WHERE id = ?",
            (model_version_id,),
        ).fetchone()
        if row is None:
            return False
        connection.execute("UPDATE model_versions SET is_active = 0")
        connection.execute(
            "UPDATE model_versions SET is_active = 1 WHERE id = ?",
            (model_version_id,),
        )
    return True


def create_notification(
    database_path: Path,
    *,
    title: str,
    message: str,
    event_type: str,
) -> int:
    with connect(database_path) as connection:
        cursor = connection.execute(
            """
            INSERT INTO notifications (title, message, event_type)
            VALUES (?, ?, ?)
            """,
            (title, message, event_type),
        )
        return int(cursor.lastrowid)


def create_notification_once(
    database_path: Path,
    *,
    title: str,
    message: str,
    event_type: str,
) -> int | None:
    with connect(database_path) as connection:
        existing = connection.execute(
            """
            SELECT id
            FROM notifications
            WHERE event_type = ?
              AND is_read = 0
            LIMIT 1
            """,
            (event_type,),
        ).fetchone()
        if existing:
            return None
        cursor = connection.execute(
            """
            INSERT INTO notifications (title, message, event_type)
            VALUES (?, ?, ?)
            """,
            (title, message, event_type),
        )
        return int(cursor.lastrowid)


def get_notifications(database_path: Path, *, limit: int = 50) -> list[dict[str, Any]]:
    with connect(database_path) as connection:
        rows = connection.execute(
            """
            SELECT id, title, message, event_type, is_read, created_at
            FROM notifications
            ORDER BY created_at DESC, id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
    return [dict(row) for row in rows]


def get_unread_notification_count(database_path: Path) -> int:
    with connect(database_path) as connection:
        row = connection.execute(
            "SELECT COUNT(*) AS unread_count FROM notifications WHERE is_read = 0"
        ).fetchone()
    return int(row["unread_count"]) if row else 0


def mark_all_notifications_read(database_path: Path) -> None:
    with connect(database_path) as connection:
        connection.execute("UPDATE notifications SET is_read = 1")


def mark_notifications_read_by_type(database_path: Path, event_type: str) -> None:
    with connect(database_path) as connection:
        connection.execute(
            "UPDATE notifications SET is_read = 1 WHERE event_type = ?",
            (event_type,),
        )


def insert_retraining_log(
    database_path: Path,
    *,
    start_time: str,
    status: str,
    feedback_image_count: int,
    model_output_path: str | None = None,
    message: str | None = None,
) -> int:
    with connect(database_path) as connection:
        cursor = connection.execute(
            """
            INSERT INTO retraining_logs (
                start_time,
                status,
                feedback_image_count,
                model_output_path,
                message
            )
            VALUES (?, ?, ?, ?, ?)
            """,
            (start_time, status, feedback_image_count, model_output_path, message),
        )
        return int(cursor.lastrowid)


def finish_retraining_log(
    database_path: Path,
    log_id: int,
    *,
    end_time: str,
    status: str,
    model_output_path: str | None = None,
    message: str | None = None,
) -> None:
    with connect(database_path) as connection:
        connection.execute(
            """
            UPDATE retraining_logs
            SET end_time = ?,
                status = ?,
                model_output_path = ?,
                message = ?
            WHERE id = ?
            """,
            (end_time, status, model_output_path, message, log_id),
        )


def get_retraining_logs(database_path: Path, *, limit: int = 30) -> list[dict[str, Any]]:
    with connect(database_path) as connection:
        rows = connection.execute(
            """
            SELECT
                id,
                start_time,
                end_time,
                status,
                feedback_image_count,
                model_output_path,
                message
            FROM retraining_logs
            ORDER BY start_time DESC, id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
    return [dict(row) for row in rows]


def database_is_connected(database_path: Path) -> bool:
    try:
        with connect(database_path) as connection:
            connection.execute("SELECT 1").fetchone()
    except sqlite3.Error:
        return False
    return True
