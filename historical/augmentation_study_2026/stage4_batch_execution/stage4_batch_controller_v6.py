"""Stage 4 DeiT-Tiny YARS batch controller v1.

Default: dry run. Frozen research files are never modified.
"""
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import math

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score, confusion_matrix

ROOT = Path("/content/drive/MyDrive/TTA_November_2026")
STUDY = ROOT / "augmentation_study_2026"
WORK = STUDY / "stage4_batch_execution"
CACHE = Path("/content/stage4_verified_image_cache")
LOG = WORK / "batch_execution_audit_log_v1.jsonl"

PREPARED = WORK / "prepared_batch3_deit_tiny_yars_seed2026_shot50_v1.json"
RUNNER = WORK / "stage4_training_deit_tiny_v1.py"
BASELINE = STUDY / "experiment_code/baseline_runner_v1.py"
MATRIX = STUDY / "stage4_expansion_plan/experiment_matrix_v1.csv"
MASTER = ROOT / "phase2c_yars_v4/yars_final_manifest_v4.csv"

EXPECTED = {
    PREPARED: "91e2ae6209608b0caddd911769ba6d3b48f43e689c056827c963737cfdc6d35a",
    RUNNER: "e4165bcb97452692764143a4986dbeefd9a1c5cd6051d006af83d272680c0aaf",
    BASELINE: "e0e55a40dd2adbccbe9f9911d6a81fc1b54140b9839ff6747e9c46ccbda3962d",
    MATRIX: "901e8b5a4bc15397cfe8e573b4fdba47c582204bddef39e0e2aa7745e7a1fbe8",
    MASTER: "6adf7caf1e5eca5c4c8fdf8f5d90245d94d5836b746acf31aeef1d8076a34a2b",
}

def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def check_frozen():
    for path, expected in EXPECTED.items():
        assert path.is_file(), f"Missing frozen artifact: {path}"
        assert digest(path) == expected, f"Frozen hash mismatch: {path}"

def load_records():
    records = json.loads(PREPARED.read_text(encoding="utf-8"))
    assert len(records) == 3
    rows = [int(r["matrix_row"]) for r in records]
    assert len(set(rows)) == 3
    return sorted(records, key=lambda r: int(r["matrix_row"]))

def check_config(item):
    out = Path(item["output_directory"])
    config_path = out / "experiment_config.json"
    mapping_path = out / "class_mapping.json"
    assert config_path.is_file() and mapping_path.is_file()

    config = json.loads(config_path.read_text(encoding="utf-8"))
    body = {k: v for k, v in config.items() if k != "config_sha256"}
    config_hash = hashlib.sha256(
        json.dumps(body, sort_keys=True).encode()
    ).hexdigest()
    assert config_hash == config["config_sha256"]

    expected_fields = {
        "stage": 4,
        "dataset": item["target"],
        "model": item["model"],
        "seed": int(item["seed"]),
        "shots_per_class": int(item["shots_per_class"]),
        "condition": item["condition"],
        "train_count": int(item["training_count"]),
        "validation_count": int(item["validation_count"]),
        "target_classes": int(item["target_classes"]),
        "initialization_sha256": item["initialization_sha256"],
        "fewshot_manifest_sha256": item["fewshot_manifest_sha256"],
        "frozen_manifest_sha256": item["frozen_manifest_sha256"],
        "augmentation": "none",
        "num_workers": 0,
        "precision": "BF16",
    }
    for key, expected in expected_fields.items():
        assert config[key] == expected, f"Configuration mismatch: {key}"

    mapping = json.loads(mapping_path.read_text(encoding="utf-8"))
    assert sorted(mapping.values()) == list(range(item["target_classes"]))
    return out, config, config_hash

def safe_checkpoint(path):
    safe_types = [
        np._core.multiarray._reconstruct,
        np.ndarray,
        np.dtype,
        type(np.dtype("uint32")),
        type(np.dtype("float64")),
    ]
    with torch.serialization.safe_globals(safe_types):
        return torch.load(path, map_location="cpu", weights_only=True)

def audit_completed(item):
    """Independently verify completed artifacts; raise on any failure."""
    out, config, config_hash = check_config(item)
    assert digest(item["fewshot_manifest"]) == item["fewshot_manifest_sha256"]
    assert digest(item["initialization_path"]) == item["initialization_sha256"]

    summary = json.loads((out / "completed.json").read_text())
    assert summary["config_sha256"] == config_hash
    assert summary["held_out_test_evaluated"] is False

    for key, value in {
        "stage": 4,
        "dataset": item["target"],
        "model": item["model"],
        "condition": item["condition"],
        "seed": int(item["seed"]),
        "shots_per_class": int(item["shots_per_class"]),
    }.items():
        assert summary[key] == value, f"Completion mismatch: {key}"

    history = pd.read_csv(out / "history.csv")
    history_json = json.loads((out / "history.json").read_text())
    assert len(history) == len(history_json) == summary["epochs_completed"]
    assert 1 <= len(history) <= config["max_epochs"]
    assert history["epoch"].astype(int).tolist() == list(
        range(1, len(history) + 1)
    )

    scores = history["val_macro_f1"].astype(float).to_numpy()
    assert np.isfinite(scores).all()
    best_idx = int(np.argmax(scores))
    best_epoch = int(history.iloc[best_idx]["epoch"])
    best_f1 = float(scores[best_idx])
    assert best_epoch == summary["best_epoch"]
    assert math.isclose(
        best_f1, summary["best_validation_macro_f1"],
        rel_tol=0, abs_tol=1e-10
    )

    predictions = pd.read_csv(out / "best_validation_predictions.csv")
    assert {"true_index", "predicted_index"}.issubset(predictions.columns)
    assert len(predictions) == item["validation_count"]

    mapping = json.loads((out / "class_mapping.json").read_text())
    labels = list(range(item["target_classes"]))
    assert sorted(mapping.values()) == labels

    true = predictions["true_index"].to_numpy(dtype=int)
    pred = predictions["predicted_index"].to_numpy(dtype=int)
    assert set(true).issubset(labels)
    assert set(pred).issubset(labels)

    measured_f1 = f1_score(
        true, pred, labels=labels, average="macro", zero_division=0
    )
    assert math.isclose(measured_f1, best_f1, rel_tol=0, abs_tol=1e-10)

    cm = pd.read_csv(out / "confusion_matrix.csv", index_col=0).to_numpy()
    assert np.array_equal(cm, confusion_matrix(true, pred, labels=labels))

    best = safe_checkpoint(out / "best_model.pt")
    latest = safe_checkpoint(out / "latest_checkpoint.pt")
    assert best["config_sha256"] == latest["config_sha256"] == config_hash
    assert best["best_epoch"] == latest["best_epoch"] == best_epoch
    assert latest["epoch"] == len(history)
    assert len(latest["history"]) == len(history)
    assert math.isclose(
        float(latest["best_f1"]), best_f1, rel_tol=0, abs_tol=1e-10
    )
    for key in (
        "model", "optimizer", "scheduler", "rng",
        "train_generator_state", "val_generator_state"
    ):
        assert key in latest, f"Missing checkpoint field: {key}"
    assert "model" in best

    return {
        "matrix_row": int(item["matrix_row"]),
        "source": item["source"],
        "seed": int(item["seed"]),
        "shots_per_class": int(item["shots_per_class"]),
        "best_epoch": best_epoch,
        "epochs_completed": len(history),
        "validation_macro_f1": float(measured_f1),
        "config_sha256": config_hash,
        "best_model_sha256": digest(out / "best_model.pt"),
        "latest_checkpoint_sha256": digest(out / "latest_checkpoint.pt"),
        "held_out_test_evaluated": False,
        "audit_passed": True,
    }

def append_log(record):
    """Append one JSON record, without replacing existing log contents."""
    payload = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        **record,
    }
    with LOG.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(payload, sort_keys=True) + "\n")
        stream.flush()

def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

def execute(*, dry_run=True, max_new=1, selected_rows=None):
    """Execute at most max_new experiments, sequentially.

    Default is dry-run; no training or logging occurs in dry-run mode.
    """
    assert isinstance(dry_run, bool)
    assert isinstance(max_new, int) and 1 <= max_new <= 3
    check_frozen()

    records = load_records()
    matrix = pd.read_csv(MATRIX, dtype=str).fillna("")
    assert len(matrix) == 270

    if selected_rows is not None:
        assert isinstance(selected_rows, (list, tuple))
        assert all(isinstance(r, int) for r in selected_rows)
        assert len(set(selected_rows)) == len(selected_rows)
        records = [
            r for r in records
            if int(r["matrix_row"]) in selected_rows
        ]
        assert len(records) == len(selected_rows)

    pending = []
    completed = []

    for item in records:
        row = int(item["matrix_row"])
        matrix_item = matrix.iloc[row]
        for key in ("target", "source", "model"):
            assert matrix_item[key] == item[key]

        condition_map = {
            "imagenet_control": "imagenet_control",
            "chakma_transfer": "cross_script_transfer",
            "nepali_transfer": "cross_script_transfer",
        }
        assert matrix_item["condition"] == condition_map[item["condition"]]
        assert int(matrix_item["seed"]) == int(item["seed"])
        assert int(matrix_item["shots_per_class"]) == int(
            item["shots_per_class"]
        )

        out, config, _ = check_config(item)

        if (out / "completed.json").exists():
            completed.append(row)
            continue

        # Refuse partially written experiments until a separate
        # checkpoint-resume preflight has explicitly validated them.
        training_artifacts = (
            "best_model.pt", "latest_checkpoint.pt",
            "history.csv", "history.json",
            "best_validation_predictions.csv",
        )
        assert not any(
            (out / name).exists() for name in training_artifacts
        ), f"Partial experiment requires separate review: row {row}"

        assert digest(item["fewshot_manifest"]) == item["fewshot_manifest_sha256"]
        assert digest(item["initialization_path"]) == item["initialization_sha256"]
        pending.append(item)

    print("Completed metadata rows:", completed)
    print("Pending rows:", [int(x["matrix_row"]) for x in pending])
    print("Execution mode:", "DRY RUN" if dry_run else "TRAINING")
    print("Maximum new experiments:", max_new)

    if dry_run:
        print("DRY RUN PASSED — no training or log writes")
        return {"pending": len(pending), "training_performed": False}

    assert CACHE.is_dir() and (CACHE / "YARS").is_dir()
    assert torch.cuda.is_available()
    assert torch.cuda.is_bf16_supported()

    # Import frozen training code only when training is authorized.
    baseline = load_module("stage4_baseline_frozen", BASELINE)
    runner = load_module("stage4_deit_runner_frozen", RUNNER)

    audited = []
    for item in pending[:max_new]:
        row = int(item["matrix_row"])
        print("STARTING MATRIX ROW:", row, flush=True)

        try:
            runner.run_stage4(item, baseline, CACHE)
            check_frozen()
            result = audit_completed(item)
        except BaseException as exc:
            append_log({
                "matrix_row": row,
                "event": "EXECUTION_OR_AUDIT_FAILED",
                "error_type": type(exc).__name__,
                "error": str(exc)[:500],
                "audit_passed": False,
            })
            raise

        append_log({"event": "INDEPENDENT_AUDIT_PASSED", **result})
        audited.append(result)
        print("AUDIT PASSED | MATRIX ROW:", row, flush=True)

    return {
        "newly_audited": audited,
        "training_performed": bool(audited),
    }
