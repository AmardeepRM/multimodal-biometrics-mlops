"""Tests for PostgreSQL database client.

Tests the PipelineDB client's fail-safe behavior — when PostgreSQL is
unavailable, all methods should return None/empty without raising exceptions.
Schema SQL syntax is validated separately.
"""

import os
from pathlib import Path
import sys
sys.path.append(".")


class TestSchemaSQL:
    """Validate the schema.sql file exists and has valid structure."""

    def test_schema_file_exists(self):
        schema = Path("src/multimodal_biometrics/db/schema.sql")
        assert schema.exists(), "schema.sql not found"

    def test_schema_has_all_tables(self):
        schema = Path("src/multimodal_biometrics/db/schema.sql").read_text()
        assert "CREATE TABLE IF NOT EXISTS data_ingestion" in schema
        assert "CREATE TABLE IF NOT EXISTS training_runs" in schema
        assert "CREATE TABLE IF NOT EXISTS evaluation_runs" in schema
        assert "CREATE TABLE IF NOT EXISTS inference_logs" in schema

    def test_schema_has_views(self):
        schema = Path("src/multimodal_biometrics/db/schema.sql").read_text()
        assert "CREATE OR REPLACE VIEW daily_inference_summary" in schema
        assert "CREATE OR REPLACE VIEW model_performance_trend" in schema
        assert "CREATE OR REPLACE VIEW data_freshness" in schema

    def test_schema_has_indexes(self):
        schema = Path("src/multimodal_biometrics/db/schema.sql").read_text()
        assert "CREATE INDEX" in schema

    def test_schema_has_foreign_keys(self):
        schema = Path("src/multimodal_biometrics/db/schema.sql").read_text()
        assert "REFERENCES data_ingestion(id)" in schema
        assert "REFERENCES training_runs(id)" in schema


class TestPipelineDBFailSafe:
    """Test that PipelineDB gracefully handles missing PostgreSQL."""

    def test_init_without_postgres(self):
        """PipelineDB should create without error even when DB is down."""
        os.environ["DATABASE_URL"] = "postgresql://fake:fake@localhost:9999/fake"
        from src.multimodal_biometrics.db.client import PipelineDB
        db = PipelineDB(dsn="postgresql://fake:fake@localhost:9999/fake")
        assert db._pool is None  # connection failed, pool is None

    def test_log_ingestion_returns_none(self):
        from src.multimodal_biometrics.db.client import PipelineDB
        db = PipelineDB(dsn="postgresql://fake:fake@localhost:9999/fake")
        result = db.log_data_ingestion(raw_dir="/data", num_files=10, has_new_data=True)
        assert result is None

    def test_log_training_returns_none(self):
        from src.multimodal_biometrics.db.client import PipelineDB
        db = PipelineDB(dsn="postgresql://fake:fake@localhost:9999/fake")
        result = db.log_training_run(num_classes=45, train_size=36, val_size=9)
        assert result is None

    def test_log_evaluation_returns_none(self):
        from src.multimodal_biometrics.db.client import PipelineDB
        db = PipelineDB(dsn="postgresql://fake:fake@localhost:9999/fake")
        result = db.log_evaluation_run(checkpoint_path="model.pt")
        assert result is None

    def test_log_inference_returns_none(self):
        from src.multimodal_biometrics.db.client import PipelineDB
        db = PipelineDB(dsn="postgresql://fake:fake@localhost:9999/fake")
        result = db.log_inference(request_type="triplet", checkpoint_path="model.pt")
        assert result is None

    def test_query_returns_empty(self):
        from src.multimodal_biometrics.db.client import PipelineDB
        db = PipelineDB(dsn="postgresql://fake:fake@localhost:9999/fake")
        assert db.get_latest_training_run() is None
        assert db.get_evaluation_history() == []
        assert db.get_inference_stats() == {}
