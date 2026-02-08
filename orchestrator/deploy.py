"""Prefect deployments — register flows with schedules.

Run this once to create deployments:
    python orchestrator/deploy.py

Then start the worker:
    prefect worker start -p biometrics-pool

Schedules:
    - data-ingestion:    daily at 02:00 AM
    - model-training:    weekly on Sunday at 04:00 AM
    - evaluation-drift:  daily at 06:00 AM
    - full-pipeline:     manual only (no schedule)
"""

from prefect import serve

from orchestrator.flows import (
    data_ingestion_flow,
    evaluation_drift_flow,
    full_pipeline_flow,
    training_flow,
)


def deploy_all():
    """Create all Prefect deployments with schedules."""

    # Data ingestion — runs daily at 2 AM, checks for new data
    data_dep = data_ingestion_flow.to_deployment(
        name="daily-data-ingestion",
        cron="0 2 * * *",  # daily at 02:00
        description="Watch for new biometric data, preprocess, and version with DVC",
        tags=["data", "preprocessing", "daily"],
        parameters={"force_preprocess": False},
    )

    # Training — runs weekly on Sunday at 4 AM
    train_dep = training_flow.to_deployment(
        name="weekly-model-training",
        cron="0 4 * * 0",  # Sunday at 04:00
        description="Train multimodal biometric model with latest data",
        tags=["training", "weekly"],
        parameters={},  # uses config defaults
    )

    # Evaluation + drift — runs daily at 6 AM
    eval_dep = evaluation_drift_flow.to_deployment(
        name="daily-evaluation-drift",
        cron="0 6 * * *",  # daily at 06:00
        description="Evaluate model performance and check for drift",
        tags=["evaluation", "drift", "daily"],
        parameters={"accuracy_threshold": 0.05, "f1_threshold": 0.05},
    )

    # Full pipeline — manual trigger only
    full_dep = full_pipeline_flow.to_deployment(
        name="full-pipeline-manual",
        description="Run complete pipeline end-to-end (manual trigger)",
        tags=["full-pipeline", "manual"],
        parameters={"force_preprocess": False},
    )

    # Serve all deployments (starts the local scheduler)
    serve(data_dep, train_dep, eval_dep, full_dep)


if __name__ == "__main__":
    deploy_all()
