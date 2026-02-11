"""PostgreSQL database client for pipeline metadata tracking.

Logs every pipeline event (ingestion, training, evaluation, inference)
to PostgreSQL tables. Uses psycopg2 with connection pooling.

All methods are non-blocking to pipeline execution — if DB is unavailable,
operations log a warning and continue without raising exceptions.
"""

import json
import logging
import os
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Generator

import psycopg2
from psycopg2 import pool
from psycopg2.extras import RealDictCursor

logger = logging.getLogger(__name__)

# Default connection from env vars or config
DEFAULT_DSN = os.getenv(
    "DATABASE_URL",
    "postgresql://biometrics:biometrics@localhost:5432/biometrics"
)


class PipelineDB:
    """PostgreSQL client for logging ML pipeline events.

    Uses a connection pool for thread-safe concurrent access.
    All log_* methods are fail-safe — they catch exceptions and log warnings
    rather than interrupting the pipeline.

    Args:
        dsn: PostgreSQL connection string.
        min_conn: Minimum pool connections.
        max_conn: Maximum pool connections.
    """

    def __init__(self, dsn: str = DEFAULT_DSN, min_conn: int = 1, max_conn: int = 5):
        self.dsn = dsn
        self._pool: pool.SimpleConnectionPool | None = None
        try:
            self._pool = pool.SimpleConnectionPool(min_conn, max_conn, dsn)
            logger.info(f"PostgreSQL connection pool created (min={min_conn}, max={max_conn})")
        except Exception as e:
            logger.warning(f"PostgreSQL connection failed: {e}. Pipeline logging disabled.")

    @contextmanager
    def _get_conn(self) -> Generator:
        """Get a connection from the pool with auto-commit."""
        if self._pool is None:
            yield None
            return
        conn = self._pool.getconn()
        try:
            yield conn
            conn.commit()
        except Exception as e:
            conn.rollback()
            logger.warning(f"DB operation failed: {e}")
            yield None
        finally:
            self._pool.putconn(conn)

    def init_schema(self) -> None:
        """Create tables from schema.sql if they don't exist."""
        schema_path = Path(__file__).parent / "schema.sql"
        if not schema_path.exists():
            logger.warning(f"Schema file not found: {schema_path}")
            return

        with self._get_conn() as conn:
            if conn is None:
                return
            with conn.cursor() as cur:
                cur.execute(schema_path.read_text())
            conn.commit()
            logger.info("Database schema initialized")

    def close(self) -> None:
        """Close the connection pool."""
        if self._pool:
            self._pool.closeall()
            logger.info("PostgreSQL connection pool closed")

    # ─────────────────────────────────────────────────────────────────────
    # DATA INGESTION
    # ─────────────────────────────────────────────────────────────────────

    def log_data_ingestion(
        self,
        raw_dir: str,
        num_files: int,
        has_new_data: bool,
        latest_mtime: str | None = None,
        preprocessing_status: str = "pending",
        num_persons: int | None = None,
        cache_dir: str | None = None,
        cache_size_bytes: int | None = None,
        dvc_tag: str | None = None,
        preprocessing_duration: float | None = None,
        total_duration: float | None = None,
        error_message: str | None = None,
        triggered_by: str = "prefect_schedule",
        config: dict | None = None,
    ) -> str | None:
        """Log a data ingestion run. Returns the ingestion UUID."""
        with self._get_conn() as conn:
            if conn is None:
                return None
            with conn.cursor() as cur:
                cur.execute("""
                    INSERT INTO data_ingestion (
                        raw_dir, num_files_detected, has_new_data, latest_file_mtime,
                        preprocessing_status, num_persons_processed, cache_dir,
                        cache_size_bytes, dvc_version_tag, preprocessing_duration_sec,
                        total_duration_sec, error_message, triggered_by, config_snapshot
                    ) VALUES (
                        %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s
                    ) RETURNING id
                """, (
                    raw_dir, num_files, has_new_data,
                    latest_mtime, preprocessing_status, num_persons,
                    cache_dir, cache_size_bytes, dvc_tag,
                    preprocessing_duration, total_duration,
                    error_message, triggered_by,
                    json.dumps(config) if config else None,
                ))
                row = cur.fetchone()
                conn.commit()
                ingestion_id = str(row[0]) if row else None
                logger.info(f"Logged data ingestion: {ingestion_id}")
                return ingestion_id

    def update_ingestion_status(self, ingestion_id: str, status: str, **kwargs: Any) -> None:
        """Update an existing ingestion record."""
        set_clauses = ["preprocessing_status = %s"]
        values: list = [status]
        for key, val in kwargs.items():
            set_clauses.append(f"{key} = %s")
            values.append(json.dumps(val) if isinstance(val, dict) else val)
        values.append(ingestion_id)

        with self._get_conn() as conn:
            if conn is None:
                return
            with conn.cursor() as cur:
                cur.execute(
                    f"UPDATE data_ingestion SET {', '.join(set_clauses)} WHERE id = %s",
                    values,
                )
            conn.commit()

    # ─────────────────────────────────────────────────────────────────────
    # TRAINING
    # ─────────────────────────────────────────────────────────────────────

    def log_training_run(
        self,
        num_classes: int,
        train_size: int,
        val_size: int,
        epochs_configured: int = 50,
        batch_size: int = 8,
        learning_rate: float = 1e-4,
        dropout: float = 0.5,
        l2_reg: float = 0.01,
        classifier_units: int = 128,
        fingerprint_frozen: bool = True,
        use_amp: bool = True,
        seed: int = 42,
        val_split: float = 0.2,
        early_stopping_enabled: bool = True,
        early_stopping_patience: int = 7,
        early_stopping_monitor: str = "val_loss",
        used_cache: bool = False,
        data_ingestion_id: str | None = None,
        triggered_by: str = "prefect_schedule",
        config: dict | None = None,
    ) -> str | None:
        """Log the start of a training run. Returns the training UUID."""
        with self._get_conn() as conn:
            if conn is None:
                return None
            with conn.cursor() as cur:
                cur.execute("""
                    INSERT INTO training_runs (
                        data_ingestion_id, epochs_configured, batch_size, learning_rate,
                        dropout, l2_reg, classifier_units, fingerprint_frozen, use_amp,
                        seed, val_split, early_stopping_enabled, early_stopping_patience,
                        early_stopping_monitor, num_classes, train_size, val_size,
                        used_cache, status, triggered_by, config_snapshot
                    ) VALUES (
                        %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s,
                        %s, %s, %s, %s, 'running', %s, %s
                    ) RETURNING id
                """, (
                    data_ingestion_id, epochs_configured, batch_size, learning_rate,
                    dropout, l2_reg, classifier_units, fingerprint_frozen, use_amp,
                    seed, val_split, early_stopping_enabled, early_stopping_patience,
                    early_stopping_monitor, num_classes, train_size, val_size,
                    used_cache, triggered_by,
                    json.dumps(config) if config else None,
                ))
                row = cur.fetchone()
                conn.commit()
                run_id = str(row[0]) if row else None
                logger.info(f"Logged training run start: {run_id}")
                return run_id

    def update_training_complete(
        self,
        training_id: str,
        status: str,
        epochs_completed: int,
        best_val_accuracy: float,
        best_val_loss: float,
        best_epoch: int | None = None,
        final_train_loss: float | None = None,
        epoch_history: dict | None = None,
        checkpoint_path: str | None = None,
        dvc_tag: str | None = None,
        mlflow_run_id: str | None = None,
        mlflow_experiment: str | None = None,
        duration_sec: float | None = None,
        error_message: str | None = None,
    ) -> None:
        """Update a training run with completion results."""
        with self._get_conn() as conn:
            if conn is None:
                return
            with conn.cursor() as cur:
                cur.execute("""
                    UPDATE training_runs SET
                        status = %s, epochs_completed = %s, best_val_accuracy = %s,
                        best_val_loss = %s, best_epoch = %s, final_train_loss = %s,
                        epoch_history = %s, checkpoint_path = %s, dvc_version_tag = %s,
                        mlflow_run_id = %s, mlflow_experiment = %s,
                        training_duration_sec = %s, error_message = %s
                    WHERE id = %s
                """, (
                    status, epochs_completed, best_val_accuracy, best_val_loss,
                    best_epoch, final_train_loss,
                    json.dumps(epoch_history) if epoch_history else None,
                    checkpoint_path, dvc_tag, mlflow_run_id, mlflow_experiment,
                    duration_sec, error_message, training_id,
                ))
            conn.commit()
            logger.info(f"Updated training run {training_id}: status={status}")

    # ─────────────────────────────────────────────────────────────────────
    # EVALUATION
    # ─────────────────────────────────────────────────────────────────────

    def log_evaluation_run(
        self,
        checkpoint_path: str,
        training_run_id: str | None = None,
        accuracy: float | None = None,
        precision_score: float | None = None,
        recall: float | None = None,
        f1_score: float | None = None,
        num_samples: int | None = None,
        num_classes: int | None = None,
        classification_report: dict | None = None,
        confusion_matrix: list | None = None,
        drift_detected: bool = False,
        accuracy_drop: float | None = None,
        f1_drop: float | None = None,
        drift_threshold_accuracy: float = 0.05,
        drift_threshold_f1: float = 0.05,
        best_historical_accuracy: float | None = None,
        best_historical_f1: float | None = None,
        drift_action: str = "none",
        report_path: str | None = None,
        plots_generated: bool = False,
        status: str = "success",
        duration_sec: float | None = None,
        error_message: str | None = None,
        triggered_by: str = "prefect_schedule",
    ) -> str | None:
        """Log an evaluation run with metrics and drift results."""
        with self._get_conn() as conn:
            if conn is None:
                return None
            with conn.cursor() as cur:
                cur.execute("""
                    INSERT INTO evaluation_runs (
                        training_run_id, checkpoint_path, status,
                        accuracy, precision_score, recall, f1_score,
                        num_samples, num_classes,
                        classification_report, confusion_matrix,
                        drift_detected, accuracy_drop, f1_drop,
                        drift_threshold_accuracy, drift_threshold_f1,
                        best_historical_accuracy, best_historical_f1,
                        drift_action, report_path, plots_generated,
                        evaluation_duration_sec, error_message, triggered_by
                    ) VALUES (
                        %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s,
                        %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s
                    ) RETURNING id
                """, (
                    training_run_id, checkpoint_path, status,
                    accuracy, precision_score, recall, f1_score,
                    num_samples, num_classes,
                    json.dumps(classification_report) if classification_report else None,
                    json.dumps(confusion_matrix) if confusion_matrix else None,
                    drift_detected, accuracy_drop, f1_drop,
                    drift_threshold_accuracy, drift_threshold_f1,
                    best_historical_accuracy, best_historical_f1,
                    drift_action, report_path, plots_generated,
                    duration_sec, error_message, triggered_by,
                ))
                row = cur.fetchone()
                conn.commit()
                eval_id = str(row[0]) if row else None
                logger.info(f"Logged evaluation: {eval_id} (drift={drift_detected})")
                return eval_id

    # ─────────────────────────────────────────────────────────────────────
    # INFERENCE
    # ─────────────────────────────────────────────────────────────────────

    def log_inference(
        self,
        request_type: str,
        checkpoint_path: str,
        predicted_class: int | None = None,
        confidence: float | None = None,
        top_k_predictions: list | None = None,
        fingerprint_path: str | None = None,
        iris_left_path: str | None = None,
        iris_right_path: str | None = None,
        subject_dir: str | None = None,
        model_num_classes: int | None = None,
        training_run_id: str | None = None,
        status: str = "success",
        inference_latency_ms: float | None = None,
        preprocessing_latency_ms: float | None = None,
        error_message: str | None = None,
        client_ip: str | None = None,
    ) -> str | None:
        """Log a single inference request."""
        with self._get_conn() as conn:
            if conn is None:
                return None
            with conn.cursor() as cur:
                cur.execute("""
                    INSERT INTO inference_logs (
                        request_type, checkpoint_path, predicted_class, confidence,
                        top_k_predictions, fingerprint_path, iris_left_path,
                        iris_right_path, subject_dir, model_num_classes,
                        training_run_id, status, inference_latency_ms,
                        preprocessing_latency_ms, error_message, client_ip
                    ) VALUES (
                        %s, %s, %s, %s, %s, %s, %s, %s, %s, %s,
                        %s, %s, %s, %s, %s, %s
                    ) RETURNING id
                """, (
                    request_type, checkpoint_path, predicted_class, confidence,
                    json.dumps(top_k_predictions) if top_k_predictions else None,
                    fingerprint_path, iris_left_path, iris_right_path,
                    subject_dir, model_num_classes, training_run_id,
                    status, inference_latency_ms, preprocessing_latency_ms,
                    error_message, client_ip,
                ))
                row = cur.fetchone()
                conn.commit()
                return str(row[0]) if row else None

    # ─────────────────────────────────────────────────────────────────────
    # QUERIES (for drift detection, dashboards, etc.)
    # ─────────────────────────────────────────────────────────────────────

    def get_latest_training_run(self) -> dict | None:
        """Get the most recent successful training run."""
        with self._get_conn() as conn:
            if conn is None:
                return None
            with conn.cursor(cursor_factory=RealDictCursor) as cur:
                cur.execute("""
                    SELECT * FROM training_runs
                    WHERE status IN ('success', 'stopped_early')
                    ORDER BY run_timestamp DESC LIMIT 1
                """)
                row = cur.fetchone()
                return dict(row) if row else None

    def get_evaluation_history(self, limit: int = 30) -> list[dict]:
        """Get recent evaluation metrics for drift analysis."""
        with self._get_conn() as conn:
            if conn is None:
                return []
            with conn.cursor(cursor_factory=RealDictCursor) as cur:
                cur.execute("""
                    SELECT run_timestamp, accuracy, f1_score, drift_detected,
                           accuracy_drop, drift_action
                    FROM evaluation_runs
                    WHERE status = 'success'
                    ORDER BY run_timestamp DESC LIMIT %s
                """, (limit,))
                return [dict(row) for row in cur.fetchall()]

    def get_inference_stats(self, hours: int = 24) -> dict:
        """Get inference statistics for the last N hours."""
        with self._get_conn() as conn:
            if conn is None:
                return {}
            with conn.cursor(cursor_factory=RealDictCursor) as cur:
                cur.execute("""
                    SELECT
                        COUNT(*) AS total_requests,
                        COUNT(*) FILTER (WHERE status = 'success') AS successful,
                        AVG(inference_latency_ms) AS avg_latency_ms,
                        PERCENTILE_CONT(0.95) WITHIN GROUP
                            (ORDER BY inference_latency_ms) AS p95_latency_ms,
                        AVG(confidence) AS avg_confidence
                    FROM inference_logs
                    WHERE request_timestamp > NOW() - INTERVAL '%s hours'
                """, (hours,))
                row = cur.fetchone()
                return dict(row) if row else {}
