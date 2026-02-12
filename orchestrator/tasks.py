"""Prefect tasks — atomic pipeline steps.

Each task wraps existing src/ logic directly (no Hydra CLI).
Tasks accept explicit parameters so Prefect can track and retry them.
All pipeline events are logged to PostgreSQL via PipelineDB.
"""

import json
import logging
import os
import shutil
from datetime import datetime
from pathlib import Path
import subprocess
import math
import sys
sys.path.append(".")  # Ensure src/ is importable
# from src.multimodal_biometrics.db.client import PipelineDB
import mlflow
from torch.utils.data import DataLoader, Subset
import boto3
from datetime import datetime
from pathlib import Path
import json

from src.multimodal_biometrics.data.dataset import MultimodalBiometricDataset, create_train_val_split
from src.multimodal_biometrics.model.fusion import MultimodalBiometricModel
from src.multimodal_biometrics.pipeline.trainer import Trainer
from src.multimodal_biometrics.utils.seed import set_seed
from src.multimodal_biometrics.data.parquet_cache import cache_exists, save_modality_cache
from src.multimodal_biometrics.data.preprocessing import (
    discover_person_dirs,
    preprocess_all_parallel,
)
from torch.utils.data import DataLoader, Subset

from src.multimodal_biometrics.data.dataset import MultimodalBiometricDataset, create_train_val_split
from src.multimodal_biometrics.pipeline.evaluator import Evaluator
from src.multimodal_biometrics.utils.seed import set_seed
from prefect import task

logger = logging.getLogger(__name__)


def _get_db():
    """Get a PipelineDB instance (fail-safe, returns None if unavailable)."""
    try:

        return PipelineDB()
    except Exception as e:
        logger.warning(f"PostgreSQL unavailable, skipping DB logging: {e}")
        return None


# ─────────────────────────────────────────────────────────────────────────────
# DATA WATCH — detect new data in raw directory
# ─────────────────────────────────────────────────────────────────────────────


@task(name="detect_new_data", retries=2, retry_delay_seconds=10)
def detect_new_data(
    bucket_name: str,
    s3_prefix: str = "raw/",
    state_file: str = "outputs/.data_state.json",
) -> dict:
    """
    Check if raw data in S3 has changed since last run.

    Compares BMP file count and latest S3 LastModified time
    against saved state on local disk.

    Returns:
        {"has_new_data": bool, "num_files": int, "latest_mtime": str}
    """
    s3 = boto3.client("s3")

    # -------- Scan CURRENT state in S3 --------
    paginator = s3.get_paginator("list_objects_v2")

    bmp_keys = []
    latest_mtime = 0.0

    for page in paginator.paginate(Bucket=bucket_name, Prefix=s3_prefix):
        if "Contents" not in page:
            continue

        for obj in page["Contents"]:
            key = obj["Key"]

            # keep only BMP files (case-insensitive)
            if key.lower().endswith(".bmp"):
                bmp_keys.append(key)

                # Convert S3 time to epoch seconds
                lm = obj["LastModified"].timestamp()
                latest_mtime = max(latest_mtime, lm)

    current_count = len(bmp_keys)
    current_mtime_str = (
        datetime.fromtimestamp(latest_mtime).isoformat()
        if latest_mtime
        else "none"
    )

    # -------- Load PREVIOUS state from local JSON --------
    state_path = Path(state_file)

    prev_count = 0
    prev_mtime = 0.0

    if state_path.exists():
        with open(state_path) as f:
            prev = json.load(f)
            prev_count = prev.get("num_files", 0)
            prev_mtime = prev.get("latest_mtime_epoch", 0.0)

    # -------- Compare --------
    has_new = (current_count != prev_count) or (latest_mtime > prev_mtime)

    # -------- Save NEW state locally --------
    state_path.parent.mkdir(parents=True, exist_ok=True)

    with open(state_path, "w") as f:
        json.dump(
            {
                "bucket": bucket_name,
                "s3_prefix": s3_prefix,
                "num_files": current_count,
                "latest_mtime_epoch": latest_mtime,
                "latest_mtime": current_mtime_str,
                "checked_at": datetime.now().isoformat(),
            },
            f,
            indent=2,
        )

    logger.info(
        f"S3 Data check: {current_count} BMP files in s3://{bucket_name}/{s3_prefix}, "
        f"latest={current_mtime_str}, new_data={has_new} "
        f"(prev={prev_count} files)"
    )

    return {
        "has_new_data": has_new,
        "num_files": current_count,
        "latest_mtime": current_mtime_str,
    }



# ─────────────────────────────────────────────────────────────────────────────
# PREPROCESSING — Ray parallel + parquet cache + DVC version
# ─────────────────────────────────────────────────────────────────────────────


@task(name="run_preprocessing", retries=1, retry_delay_seconds=30)
def run_preprocessing(
    raw_dir: str,
    cache_dir: str,
    num_people: int = 45,
    fp_size: tuple[int, int] = (128, 128),
    iris_size: tuple[int, int] = (64, 64),
    num_cpus: int = 4,
    batch_size: int = 32,
    force: bool = False,
) -> dict:
    """Run Ray preprocessing and save to parquet cache.

    Args:
        force: If True, delete existing cache and re-run.
    """
    if cache_exists(cache_dir) and not force:
        logger.info(f"Cache exists at {cache_dir}, skipping preprocessing")
        return {"status": "skipped", "reason": "cache_exists", "cache_dir": cache_dir}

    # Clear old cache if forcing
    if force and Path(cache_dir).exists():
        shutil.rmtree(cache_dir)
        logger.info(f"Cleared old cache at {cache_dir}")

    person_dirs = discover_person_dirs(raw_dir, num_people)
    person_ids = list(range(len(person_dirs)))

    results = preprocess_all_parallel(
        person_dirs, fp_size=fp_size, iris_size=iris_size,
        num_cpus=num_cpus, batch_size=batch_size,
    )

    for modality in ["fingerprint", "iris_left", "iris_right"]:
        save_modality_cache(
            results[modality], person_ids,
            f"{cache_dir}/{modality}.parquet",
        )

    valid = sum(
        1 for f, l, r in zip(results["fingerprint"], results["iris_left"], results["iris_right"])
        if f and l and r
    )

    logger.info(f"Preprocessing complete: {valid}/{len(person_dirs)} persons")

    # Log to PostgreSQL
    db = _get_db()
    if db:
        db.log_data_ingestion(
            raw_dir=raw_dir, num_files=len(person_dirs) * 3,
            has_new_data=True, preprocessing_status="success",
            num_persons=valid, cache_dir=cache_dir,
            triggered_by="prefect_schedule",
        )
        db.close()

    return {"status": "success", "num_processed": valid, "cache_dir": cache_dir}


@task(name="dvc_version_data", retries=1)
def dvc_version_data(cache_dir: str, tag: str | None = None) -> dict:
    """Version preprocessed data with DVC add + git commit."""
    tag = tag or datetime.now().strftime("data-%Y%m%d-%H%M%S")

    cmds = [
        f"dvc add {cache_dir}",
        f"git add {cache_dir}.dvc .gitignore",
        f'git commit -m "data: {tag} — preprocessed parquet cache"',
        f"dvc push",
    ]

    for cmd in cmds:
        result = subprocess.run(cmd, shell=True, capture_output=True, text=True)
        if result.returncode != 0:
            logger.warning(f"Command failed: {cmd}\n{result.stderr}")
            return {"status": "partial", "failed_cmd": cmd, "stderr": result.stderr}
        logger.info(f"✓ {cmd}")

    logger.info(f"DVC versioned: {tag}")
    return {"status": "success", "tag": tag}


# ─────────────────────────────────────────────────────────────────────────────
# TRAINING
# ─────────────────────────────────────────────────────────────────────────────


@task(name="run_training", retries=1, retry_delay_seconds=60, timeout_seconds=3600)
def run_training(
    raw_dir: str,
    cache_dir: str,
    num_people: int = 45,
    fp_size: tuple[int, int] = (128, 128),
    iris_size: tuple[int, int] = (64, 64),
    epochs: int = 50,
    batch_size: int = 8,
    lr: float = 1e-4,
    val_split: float = 0.2,
    seed: int = 42,
    use_amp: bool = True,
    checkpoint_dir: str = "outputs/checkpoints",
    dropout: float = 0.5,
    l2_reg: float = 0.01,
    classifier_units: int = 128,
    fingerprint_frozen: bool = True,
    early_stopping_enabled: bool = True,
    early_stopping_patience: int = 7,
    early_stopping_min_delta: float = 0.001,
    early_stopping_monitor: str = "val_loss",
    mlflow_tracking_uri: str = "http://localhost:5000",
    mlflow_experiment: str = "multimodal-biometrics",
    mlflow_enabled: bool = True,
) -> dict:
    """Train the multimodal biometric model."""
    set_seed(seed)

    full_ds = MultimodalBiometricDataset(
        raw_dir=raw_dir, num_people=num_people,
        fp_size=fp_size, iris_size=iris_size, cache_dir=cache_dir,
    )

    # Fallback: if cache returned 0 samples, retry without cache
    if len(full_ds) == 0 and cache_dir:
        logger.warning("Cache returned 0 samples — falling back to raw BMP loading")
        full_ds = MultimodalBiometricDataset(
            raw_dir=raw_dir, num_people=num_people,
            fp_size=fp_size, iris_size=iris_size, cache_dir=None,
        )

    print("Raw dir:", raw_dir)
    print("Files found:", len(os.listdir(raw_dir)))
    print("Full dataset size:", len(full_ds))
    print("Using cache:", full_ds.use_cache)

    if len(full_ds) == 0:
        raise ValueError(
            f"No samples found in {raw_dir} with num_people={num_people}. "
            f"Check that the directory contains numbered person folders (1/, 2/, ...) "
            f"each with Fingerprint/, left/, right/ subfolders containing .bmp files."
        )
    train_idx, val_idx = create_train_val_split(full_ds, val_split=val_split, seed=seed)

    train_loader = DataLoader(Subset(full_ds, train_idx), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(Subset(full_ds, val_idx), batch_size=batch_size, shuffle=False)

    model = MultimodalBiometricModel(
        num_classes=full_ds.num_classes,
        fp_pretrained=fingerprint_frozen,
        fp_frozen=fingerprint_frozen,
        classifier_units=classifier_units,
        dropout=dropout, l2_reg=l2_reg,
    )

    # MLflow
    mlflow_active = False
    if mlflow_enabled:
        try:
            mlflow.set_tracking_uri(mlflow_tracking_uri)
            mlflow.set_experiment(mlflow_experiment)
            run_name = f"prefect-train-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
            mlflow.start_run(run_name=run_name)
            mlflow.log_params({
                "epochs": epochs, "batch_size": batch_size, "lr": lr,
                "seed": seed, "dropout": dropout, "l2_reg": l2_reg,
                "early_stopping_patience": early_stopping_patience,
                "num_classes": full_ds.num_classes,
                "train_size": len(train_idx), "val_size": len(val_idx),
            })
            mlflow_active = True
        except Exception as e:
            logger.warning(f"MLflow setup failed: {e}")

    trainer = Trainer(
        model=model, train_loader=train_loader, val_loader=val_loader,
        lr=lr, use_amp=use_amp, checkpoint_dir=checkpoint_dir,
        early_stopping_enabled=early_stopping_enabled,
        early_stopping_patience=early_stopping_patience,
        early_stopping_min_delta=early_stopping_min_delta,
        early_stopping_monitor=early_stopping_monitor,
        mlflow_enabled=mlflow_active,
    )

    history = trainer.fit(epochs=epochs)

    best_acc = trainer.best_val_acc if math.isfinite(trainer.best_val_acc) else 0.0
    best_loss = trainer.best_val_loss if math.isfinite(trainer.best_val_loss) else 0.0

    if mlflow_active:
        try:
            mlflow.log_metrics({"best_val_acc": best_acc, "best_val_loss": best_loss})
            mlflow.log_artifact(f"{checkpoint_dir}/best_model.pt", artifact_path="model")
            mlflow.end_run()
        except Exception as e:
            logger.warning(f"MLflow finalization failed: {e}")

    result = {
        "status": "success",
        "best_val_acc": best_acc,
        "best_val_loss": best_loss,
        "epochs_trained": len(history["train_loss"]),
        "checkpoint_path": f"{checkpoint_dir}/best_model.pt",
    }
    logger.info(f"Training done: {result}")

    # Log to PostgreSQL
    db = _get_db()
    if db:
        training_id = db.log_training_run(
            num_classes=full_ds.num_classes, train_size=len(train_idx),
            val_size=len(val_idx), epochs_configured=epochs,
            batch_size=batch_size, learning_rate=lr, dropout=dropout,
            l2_reg=l2_reg, classifier_units=classifier_units,
            fingerprint_frozen=fingerprint_frozen, use_amp=use_amp,
            seed=seed, val_split=val_split,
            early_stopping_enabled=early_stopping_enabled,
            early_stopping_patience=early_stopping_patience,
            early_stopping_monitor=early_stopping_monitor,
            used_cache=full_ds.use_cache, triggered_by="prefect_schedule",
        )
        if training_id:
            db.update_training_complete(
                training_id=training_id,
                status="success",
                epochs_completed=len(history["train_loss"]),
                best_val_accuracy=best_acc,
                best_val_loss=best_loss,
                epoch_history=history,
                checkpoint_path=f"{checkpoint_dir}/best_model.pt",
            )
            result["db_training_id"] = training_id
        db.close()

    return result


@task(name="dvc_version_model", retries=1)
def dvc_version_model(checkpoint_dir: str, tag: str | None = None) -> dict:
    """Version trained model with DVC."""
    

    tag = tag or datetime.now().strftime("model-%Y%m%d-%H%M%S")
    best_path = f"{checkpoint_dir}/best_model.pt"

    if not Path(best_path).exists():
        return {"status": "skipped", "reason": "no best_model.pt"}

    cmds = [
        f"dvc add {best_path}",
        f"git add {best_path}.dvc .gitignore",
        f'git commit -m "model: {tag} — best_model.pt"',
        f"dvc push",
    ]

    for cmd in cmds:
        result = subprocess.run(cmd, shell=True, capture_output=True, text=True)
        if result.returncode != 0:
            logger.warning(f"Command failed: {cmd}\n{result.stderr}")
            return {"status": "partial", "failed_cmd": cmd, "stderr": result.stderr}

    logger.info(f"DVC versioned model: {tag}")
    return {"status": "success", "tag": tag}


# ─────────────────────────────────────────────────────────────────────────────
# EVALUATION + DRIFT DETECTION
# ─────────────────────────────────────────────────────────────────────────────


@task(name="run_evaluation", retries=1, retry_delay_seconds=30)
def run_evaluation(
    raw_dir: str,
    cache_dir: str,
    checkpoint_path: str = "outputs/checkpoints/best_model.pt",
    output_dir: str = "outputs/evaluation",
    num_people: int = 45,
    fp_size: tuple[int, int] = (128, 128),
    iris_size: tuple[int, int] = (64, 64),
    val_split: float = 0.2,
    seed: int = 42,
    generate_plots: bool = True,
) -> dict:
    """Evaluate model and return metrics."""
    if not Path(checkpoint_path).exists():
        return {"status": "skipped", "reason": f"Checkpoint not found: {checkpoint_path}"}

    set_seed(seed)

    full_ds = MultimodalBiometricDataset(
        raw_dir=raw_dir, num_people=num_people,
        fp_size=fp_size, iris_size=iris_size, cache_dir=cache_dir,
    )

    if len(full_ds) == 0 and cache_dir:
        logger.warning("Cache returned 0 samples — falling back to raw BMP loading")
        full_ds = MultimodalBiometricDataset(
            raw_dir=raw_dir, num_people=num_people,
            fp_size=fp_size, iris_size=iris_size, cache_dir=None,
        )

    if len(full_ds) == 0:
        return {"status": "skipped", "reason": f"No samples found in {raw_dir}"}
    _, val_idx = create_train_val_split(full_ds, val_split=val_split, seed=seed)
    val_loader = DataLoader(Subset(full_ds, val_idx), batch_size=16, shuffle=False)

    evaluator = Evaluator(
        checkpoint_path=checkpoint_path,
        num_classes=full_ds.num_classes,
        output_dir=output_dir,
    )

    result = evaluator.run(val_loader, generate_plots=generate_plots)
    logger.info(f"Evaluation: {result['overall_metrics']}")

    # Log to PostgreSQL
    db = _get_db()
    if db:
        metrics = result.get("overall_metrics", {})
        db.log_evaluation_run(
            checkpoint_path=checkpoint_path,
            accuracy=metrics.get("accuracy"),
            precision_score=metrics.get("precision"),
            recall=metrics.get("recall"),
            f1_score=metrics.get("f1"),
            num_samples=result.get("num_samples"),
            num_classes=result.get("num_classes"),
            classification_report=result.get("classification_report"),
            confusion_matrix=result.get("confusion_matrix"),
            report_path=f"{output_dir}/evaluation_report.json",
            plots_generated=generate_plots,
            status="success",
            triggered_by="prefect_schedule",
        )
        db.close()

    return result


@task(name="check_model_drift", retries=1)
def check_model_drift(
    current_metrics: dict,
    history_file: str = "outputs/evaluation/metrics_history.json",
    accuracy_threshold: float = 0.05,
    f1_threshold: float = 0.05,
) -> dict:
    """Compare current metrics against historical baseline to detect drift.

    Drift is flagged if accuracy or F1 drops by more than the threshold
    compared to the best historical value.

    Returns:
        {"drift_detected": bool, "details": {...}, "action": str}
    """
    history_path = Path(history_file)
    history: list[dict] = []

    if history_path.exists():
        with open(history_path) as f:
            history = json.load(f)

    # Extract current overall metrics
    if current_metrics.get("status") == "skipped":
        return {"drift_detected": False, "details": "evaluation skipped", "action": "none"}

    current = current_metrics.get("overall_metrics", {})
    current_acc = current.get("accuracy", 0.0)
    current_f1 = current.get("f1", 0.0)

    # Record this evaluation
    entry = {
        "timestamp": datetime.now().isoformat(),
        "accuracy": current_acc,
        "precision": current.get("precision", 0.0),
        "recall": current.get("recall", 0.0),
        "f1": current_f1,
    }
    history.append(entry)

    # Save updated history
    history_path.parent.mkdir(parents=True, exist_ok=True)
    with open(history_path, "w") as f:
        json.dump(history, f, indent=2)

    # Need at least 2 entries to compare
    if len(history) < 2:
        logger.info("First evaluation — no drift baseline yet")
        return {"drift_detected": False, "details": "first evaluation", "action": "none"}

    # Compare against best historical performance
    best_acc = max(h["accuracy"] for h in history[:-1])
    best_f1 = max(h["f1"] for h in history[:-1])

    acc_drop = best_acc - current_acc
    f1_drop = best_f1 - current_f1

    drift_detected = acc_drop > accuracy_threshold or f1_drop > f1_threshold

    details = {
        "current_accuracy": current_acc,
        "best_historical_accuracy": best_acc,
        "accuracy_drop": round(acc_drop, 4),
        "current_f1": current_f1,
        "best_historical_f1": best_f1,
        "f1_drop": round(f1_drop, 4),
        "accuracy_threshold": accuracy_threshold,
        "f1_threshold": f1_threshold,
        "history_length": len(history),
    }

    if drift_detected:
        action = "retrain_recommended"
        logger.warning(
            f"⚠ MODEL DRIFT DETECTED: accuracy dropped {acc_drop:.4f} "
            f"(threshold={accuracy_threshold}), F1 dropped {f1_drop:.4f} "
            f"(threshold={f1_threshold}). Retraining recommended."
        )
    else:
        action = "none"
        logger.info(f"No drift detected: acc_drop={acc_drop:.4f}, f1_drop={f1_drop:.4f}")

    return {"drift_detected": drift_detected, "details": details, "action": action}


@task(name="send_drift_alert")
def send_drift_alert(drift_result: dict) -> None:
    """Log drift alert. Extend this to send email/Slack/PagerDuty notifications."""
    if not drift_result.get("drift_detected"):
        return

    details = drift_result.get("details", {})
    logger.warning(
        f"🚨 DRIFT ALERT 🚨\n"
        f"  Accuracy: {details.get('current_accuracy', '?'):.4f} "
        f"(best: {details.get('best_historical_accuracy', '?'):.4f}, "
        f"drop: {details.get('accuracy_drop', '?'):.4f})\n"
        f"  F1:       {details.get('current_f1', '?'):.4f} "
        f"(best: {details.get('best_historical_f1', '?'):.4f}, "
        f"drop: {details.get('f1_drop', '?'):.4f})\n"
        f"  Action:   {drift_result.get('action', 'unknown')}"
    )
    # TODO: Add Slack webhook, email, or PagerDuty integration here
