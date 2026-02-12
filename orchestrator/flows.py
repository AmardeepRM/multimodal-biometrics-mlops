"""Prefect flows — orchestrated pipelines with scheduling.

Three flows:
    1. data_ingestion_flow     — watches raw dir, preprocesses if new data, DVC versions
    2. training_flow           — trains model, DVC versions checkpoint
    3. evaluation_drift_flow   — evaluates model, checks drift, alerts if needed

Each flow reads from configs/config.yaml so it stays in sync with the project.
"""

import logging
from pathlib import Path

import yaml
from prefect import flow
import boto3
import os
import shutil
from pathlib import Path
import hydra
from omegaconf import DictConfig

from orchestrator.tasks import (
    check_model_drift,
    detect_new_data,
    dvc_version_data,
    dvc_version_model,
    run_evaluation,
    run_preprocessing,
    run_training,
    send_drift_alert,
)

logger = logging.getLogger(__name__)


def _load_config(config_path: str = "configs/config.yaml") -> dict:
    """Load project config (plain yaml, no Hydra needed)."""
    with open(config_path) as f:
        return yaml.safe_load(f)


# ─────────────────────────────────────────────────────────────────────────────
# FLOW 1: DATA INGESTION — watch for new data → preprocess → DVC version
# ─────────────────────────────────────────────────────────────────────────────
@hydra.main(config_path="../configs", config_name="config", version_base=None)
def download_raw_from_s3(cfg: DictConfig) -> str:
    """
    Download S3 raw folder into a temporary working directory.

    Returns:
        local_temp_path (str)
    """
    s3 = boto3.client("s3")

    temp_path = Path(cfg.data.temp_dir)

    # Clean old temp folder if exists
    if temp_path.exists():
        logger.info(f"Removing old temp folder: {temp_path}")
        shutil.rmtree(temp_path)

    temp_path.mkdir(parents=True, exist_ok=True)

    paginator = s3.get_paginator("list_objects_v2")

    logger.info(f"Downloading s3://{cfg.s3.bucket_name}/{cfg.s3.s3_prefix} → {temp_path}")

    total_files = 0

    for page in paginator.paginate(Bucket=cfg.s3.bucket_name, Prefix=cfg.s3.s3_prefix):
        if "Contents" not in page:
            continue

        for obj in page["Contents"]:
            key = obj["Key"]

            # Skip folder placeholders
            if key.endswith("/"):
                continue

            relative_path = os.path.relpath(key, cfg.s3.s3_prefix)
            local_file_path = temp_path / relative_path

            local_file_path.parent.mkdir(parents=True, exist_ok=True)

            logger.info(f"Downloading: {key}")
            s3.download_file(cfg.s3.bucket_name, key, str(local_file_path))

            total_files += 1

    logger.info(f"Download complete. {total_files} files downloaded.")

    return str(temp_path)


@flow(name="data-ingestion", log_prints=True, retries=1)
def data_ingestion_flow(force_preprocess: bool = False) -> dict:
    """Watch raw data dir → preprocess if new data → version with DVC.

    Schedule: daily or triggered by new data arrival.

    Args:
        force_preprocess: If True, re-run preprocessing even if cache exists.
    """
    cfg = _load_config()
    bucket_name = cfg["s3"]["bucket_name"]
    s3_prefix = cfg["s3"]["s3_prefix"]
    state_file = cfg["data"]["state_file"]


    # Step 1: Check for new data
    data_state = detect_new_data(bucket_name,s3_prefix,state_file)

    if not data_state["has_new_data"] and not force_preprocess:
        print(f"No new data detected ({data_state['num_files']} files unchanged). Skipping.")
        return {"status": "skipped", "reason": "no_new_data"}
    else:
        print(f"New data detected! {data_state['num_files']} files, latest: {data_state['latest_mtime']}")
        local_raw_dir = download_raw_from_s3()
        print(f"The raw data download path: {local_raw_dir}")

    # Step 2: Run preprocessing
    preprocess_result = run_preprocessing(
        raw_dir=cfg["data"]["temp_dir"],
        cache_dir=cfg["data"]["cache_dir"],
        num_people=cfg["data"]["num_people"],
        fp_size=tuple(cfg["preprocessing"]["fingerprint_size"]),
        iris_size=tuple(cfg["preprocessing"]["iris_size"]),
        num_cpus=cfg["preprocessing"]["num_cpus"],
        batch_size=cfg["preprocessing"]["batch_size"],
        force=True,  # always re-preprocess when new data is detected
    )

    # Step 3: Version with DVC
    dvc_result = dvc_version_data(cache_dir=cfg["data"]["cache_dir"])
    logger.info(f"DVC Status: {dvc_result}")

    return {
        "status": "success",
        "data_state": data_state,
        "preprocess": preprocess_result,
        "dvc": dvc_result,
    }


# ─────────────────────────────────────────────────────────────────────────────
# FLOW 2: TRAINING — train model → version with DVC
# ─────────────────────────────────────────────────────────────────────────────


@flow(name="model-training", log_prints=True, retries=1)
def training_flow(
    epochs: int | None = None,
    lr: float | None = None,
    batch_size: int | None = None,
) -> dict:
    """Train the model → version checkpoint with DVC.

    Schedule: on-demand or weekly. Parameters override config defaults.
    """
    cfg = _load_config()
    t = cfg["training"]
    p = cfg["preprocessing"]
    m = cfg["model"]
    mf = cfg["mlflow"]

    # Step 1: Train
    train_result = run_training(
        raw_dir=t["dataset_path"],
        cache_dir=cfg["data"]["cache_dir"],
        num_people=cfg["data"]["num_people"],
        fp_size=tuple(p["fingerprint_size"]),
        iris_size=tuple(p["iris_size"]),
        epochs=epochs or t["epochs"],
        batch_size=batch_size or t["batch_size"],
        lr=lr or t["lr"],
        val_split=t["val_split"],
        seed=t["seed"],
        use_amp=t["use_amp"],
        checkpoint_dir=t["checkpoint_dir"],
        dropout=m["dropout"],
        l2_reg=m["l2_reg"],
        classifier_units=m["classifier_units"],
        fingerprint_frozen=m["fingerprint_frozen"],
        early_stopping_enabled=t["early_stopping"]["enabled"],
        early_stopping_patience=t["early_stopping"]["patience"],
        early_stopping_min_delta=t["early_stopping"]["min_delta"],
        early_stopping_monitor=t["early_stopping"]["monitor"],
        mlflow_tracking_uri=mf["tracking_uri"],
        mlflow_experiment=mf["experiment_name"],
        mlflow_enabled=mf["enabled"],
    )

    print(
        f"Training complete: {train_result['epochs_trained']} epochs, "
        f"best_acc={train_result['best_val_acc']:.4f}"
    )

    # Step 2: Version model with DVC
    dvc_result = dvc_version_model(checkpoint_dir=t["checkpoint_dir"])

    return {
        "status": "success",
        "training": train_result,
        "dvc": dvc_result,
    }


# ─────────────────────────────────────────────────────────────────────────────
# FLOW 3: EVALUATION + DRIFT DETECTION
# ─────────────────────────────────────────────────────────────────────────────


@flow(name="evaluation-drift", log_prints=True, retries=1)
def evaluation_drift_flow(
    accuracy_threshold: float = 0.05,
    f1_threshold: float = 0.05,
) -> dict:
    """Evaluate model → check drift → alert if degraded.

    Schedule: daily or weekly.

    Args:
        accuracy_threshold: Max acceptable accuracy drop before flagging drift.
        f1_threshold:       Max acceptable F1 drop before flagging drift.
    """
    cfg = _load_config()
    e = cfg["evaluation"]
    p = cfg["preprocessing"]

    # Step 1: Evaluate
    eval_result = run_evaluation(
        raw_dir=cfg["data"]["raw_dir"],
        cache_dir=cfg["data"]["cache_dir"],
        checkpoint_path=e["checkpoint"],
        output_dir=e["output_dir"],
        num_people=cfg["data"]["num_people"],
        fp_size=tuple(p["fingerprint_size"]),
        iris_size=tuple(p["iris_size"]),
        val_split=cfg["training"]["val_split"],
        seed=cfg["training"]["seed"],
        generate_plots=e["generate_plots"],
    )

    if eval_result.get("status") == "skipped":
        print(f"Evaluation skipped: {eval_result.get('reason')}")
        return {"status": "skipped", "evaluation": eval_result}

    print(f"Evaluation: {eval_result['overall_metrics']}")

    # Step 2: Check drift
    drift_result = check_model_drift(
        current_metrics=eval_result,
        accuracy_threshold=accuracy_threshold,
        f1_threshold=f1_threshold,
    )

    # Step 3: Alert if drift detected
    send_drift_alert(drift_result)

    if drift_result["drift_detected"]:
        print(f"⚠ DRIFT DETECTED — {drift_result['details']}")
    else:
        print("✓ No model drift")

    return {
        "status": "success",
        "evaluation": eval_result.get("overall_metrics"),
        "drift": drift_result,
    }


# ─────────────────────────────────────────────────────────────────────────────
# FLOW 4: FULL PIPELINE — ingestion → training → evaluation (end-to-end)
# ─────────────────────────────────────────────────────────────────────────────


@flow(name="full-pipeline", log_prints=True)
def full_pipeline_flow(force_preprocess: bool = False) -> dict:
    """Run the complete ML pipeline end-to-end.

    data ingestion → training → evaluation + drift check

    Useful for initial setup or after major data changes.
    """
    print("═══ Stage 1: Data Ingestion ═══")
    ingestion = data_ingestion_flow(force_preprocess=force_preprocess)

    print("═══ Stage 2: Model Training ═══")
    training = training_flow()

    print("═══ Stage 3: Evaluation + Drift Check ═══")
    evaluation = evaluation_drift_flow()

    return {
        "ingestion": ingestion,
        "training": training,
        "evaluation": evaluation,
    }
