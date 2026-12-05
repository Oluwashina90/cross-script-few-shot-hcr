
"""Versioned Chakma EfficientNet-B0 Stage 4 batch controller."""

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
EXP = STUDY / "stage4_expansion"
CACHE = Path("/content/stage4_verified_image_cache")

BATCH = WORK / "prepared_chakma_efficientnet_seed42_rows90_101_v1.json"
RUNNER = WORK / "stage4_training_chakma_efficientnet_v1.py"
BASELINE = WORK / "baseline_runner_reference_v1.py"
MATRIX = STUDY / "stage4_expansion_plan/experiment_matrix_v1.csv"
MASTER = ROOT / "phase3b_chakma_manifest_v4/chakma_final_manifest_v4.csv"
LOG = WORK / "chakma_batch_execution_audit_log_v1.jsonl"

EXPECTED = {
    BATCH: "215c515aa9ce30037b4e90117fb6d3109edea722bba55b55f7a7415106b70eaf",
    RUNNER: "2359e99b577e7693ad449f86d489730d2c2041e1b1faa1df67057337459ff1ad",
    BASELINE: "e0e55a40dd2adbccbe9f9911d6a81fc1b54140b9839ff6747e9c46ccbda3962d",
    MATRIX: "901e8b5a4bc15397cfe8e573b4fdba47c582204bddef39e0e2aa7745e7a1fbe8",
    MASTER: "4e4ae6e2f31217fe5eb56c6a45cf41fb56892279d350b0914ad39fea777dcd06",
}

INIT_HASHES = {
    "ImageNet": "ddb291d2fa1c039e0f9605cecc335e6353d6979391ab54ea9a73c98e49d4f6b4",
    "YARS": "e6fbb157e3d04b79ae577c89dc5d578ab526b08ed4359286483eb1cfc0641e8c",
    "Nepali": "a63819217fb17baac3e07ca5134118c8fea6ce4e8ff25118be4c5279a7cf329c",
}

FEWSHOT_HASHES = {
    1: "9105d74519f81ae6e4a22246a15802f9da3f4d04fd2a9e1bd3de325b13601651",
    5: "529413d7e03d2cc6b293fa2dd88f4be13ade540d5e7310df5527464f71815680",
    10: "9bd98bb88b6db6c38711c49ed6f425c2fd76086b8b349017e90b6f1ec11a2062",
    20: "d1798496f290390081390ae463f9b478913e99168416761f61559fda5c3659ac",
}

PARTIAL_FILES = (
    "best_model.pt", "latest_checkpoint.pt",
    "history.csv", "history.json",
    "best_validation_predictions.csv",
    "confusion_matrix.csv", "per_class_metrics.csv",
)

def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

def check_frozen():
    for path, expected in EXPECTED.items():
        assert path.is_file(), path
        assert digest(path) == expected, f"Frozen dependency changed: {path}"

def config_identity(config):
    body = {k: v for k, v in config.items() if k != "config_sha256"}
    return hashlib.sha256(
        json.dumps(body, sort_keys=True).encode("utf-8")
    ).hexdigest()

def load_records():
    records = json.loads(BATCH.read_text())
    assert isinstance(records, list) and len(records) == 12
    assert [int(x["matrix_row"]) for x in records] == list(range(90, 102))
    return records

def verify_item(item, matrix):
    row = int(item["matrix_row"])
    assert 90 <= row <= 101
    m = matrix.iloc[row]
    for key in ("target", "source", "model"):
        assert m[key] == item[key]

    assert item["target"] == "Chakma"
    assert item["model"] == "efficientnet_b0"
    assert int(item["seed"]) == 42
    shots = int(item["shots_per_class"])
    assert shots in FEWSHOT_HASHES
    assert int(m["seed"]) == 42
    assert int(m["shots_per_class"]) == shots
    assert m["status"] == "pending"
    assert m["held_out_test_evaluated"].lower() == "false"

    condition = {
        "ImageNet": "imagenet_control",
        "YARS": "yars_transfer",
        "Nepali": "nepali_transfer",
    }[item["source"]]

    assert item["condition"] == condition
    assert m["condition"] == (
        "imagenet_control" if item["source"] == "ImageNet"
        else "cross_script_transfer"
    )

    assert item["initialization_sha256"] == INIT_HASHES[item["source"]]
    assert item["fewshot_manifest_sha256"] == FEWSHOT_HASHES[shots]
    assert item["frozen_manifest_sha256"] == EXPECTED[MASTER]
    assert int(item["training_count"]) == shots * 48
    assert int(item["validation_count"]) == 5268
    assert int(item["target_classes"]) == 48

    expected_out = (
        EXP / f"Chakma_EfficientNet_B0_seed42_shot{shots}"
        / condition
    )
    out = Path(item["output_directory"])
    assert out == expected_out

    config = json.loads((out / "experiment_config.json").read_text())
    assert config_identity(config) == config["config_sha256"]

    for key, value in {
        "stage": 4,
        "dataset": "Chakma",
        "model": "efficientnet_b0",
        "seed": 42,
        "shots_per_class": shots,
        "condition": condition,
        "train_count": shots * 48,
        "validation_count": 5268,
        "target_classes": 48,
        "augmentation": "none",
        "precision": "BF16",
        "num_workers": 0,
        "batch_size": 64,
        "max_epochs": 30,
        "patience": 5,
        "learning_rate": 0.0001,
        "weight_decay": 0.01,
        "eta_min": 0.000001,
    }.items():
        assert config[key] == value, (row, key)

    assert config["frozen_manifest_sha256"] == EXPECTED[MASTER]
    assert config["fewshot_manifest_sha256"] == FEWSHOT_HASHES[shots]
    assert config["initialization_sha256"] == INIT_HASHES[item["source"]]

    mapping = json.loads((out / "class_mapping.json").read_text())
    assert len(mapping) == 48
    assert sorted(mapping.values()) == list(range(48))

    assert digest(item["initialization_path"]) == INIT_HASHES[item["source"]]
    assert digest(item["fewshot_manifest"]) == FEWSHOT_HASHES[shots]

    return out, config

def safe_checkpoint(path):
    # Restricted deserialization of trusted research checkpoints.
    safe_types = [
        np._core.multiarray._reconstruct,
        np.ndarray,
        np.dtype,
        type(np.dtype("uint32")),
        type(np.dtype("float64")),
    ]
    with torch.serialization.safe_globals(safe_types):
        return torch.load(path, map_location="cpu", weights_only=True)

def audit_completed(item, matrix):
    out, config = verify_item(item, matrix)
    summary = json.loads((out / "completed.json").read_text())
    config_hash = config["config_sha256"]

    for key, value in {
        "stage": 4,
        "dataset": "Chakma",
        "model": "efficientnet_b0",
        "condition": item["condition"],
        "seed": 42,
        "shots_per_class": int(item["shots_per_class"]),
        "config_sha256": config_hash,
        "held_out_test_evaluated": False,
    }.items():
        assert summary[key] == value, key

    history = pd.read_csv(out / "history.csv")
    history_json = json.loads((out / "history.json").read_text())
    assert len(history) == len(history_json) == summary["epochs_completed"]
    assert 1 <= len(history) <= config["max_epochs"]
    assert history["epoch"].astype(int).tolist() == list(
        range(1, len(history) + 1)
    )

    scores = history["val_macro_f1"].to_numpy(dtype=float)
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
    assert len(predictions) == 5268
    assert {"true_index", "predicted_index"}.issubset(predictions.columns)
    true = predictions["true_index"].to_numpy(dtype=int)
    pred = predictions["predicted_index"].to_numpy(dtype=int)
    labels = list(range(48))
    assert set(true).issubset(labels)
    assert set(pred).issubset(labels)

    measured = float(f1_score(
        true, pred, labels=labels,
        average="macro", zero_division=0
    ))
    assert math.isclose(measured, best_f1, rel_tol=0, abs_tol=1e-10)

    cm = pd.read_csv(
        out / "confusion_matrix.csv", index_col=0
    ).to_numpy()
    assert np.array_equal(
        cm, confusion_matrix(true, pred, labels=labels)
    )

    best = safe_checkpoint(out / "best_model.pt")
    latest = safe_checkpoint(out / "latest_checkpoint.pt")
    assert best["config_sha256"] == latest["config_sha256"] == config_hash
    assert best["best_epoch"] == latest["best_epoch"] == best_epoch
    assert latest["epoch"] == len(history)
    assert len(latest["history"]) == len(history)
    assert math.isclose(
        float(latest["best_f1"]), best_f1,
        rel_tol=0, abs_tol=1e-10
    )
    assert best["class_mapping"] == json.loads(
        (out / "class_mapping.json").read_text()
    )

    return {
        "matrix_row": int(item["matrix_row"]),
        "source": item["source"],
        "shots_per_class": int(item["shots_per_class"]),
        "best_epoch": best_epoch,
        "epochs_completed": len(history),
        "validation_macro_f1": measured,
        "config_sha256": config_hash,
        "best_model_sha256": digest(out / "best_model.pt"),
        "latest_checkpoint_sha256": digest(out / "latest_checkpoint.pt"),
        "held_out_test_evaluated": False,
        "audit_passed": True,
    }

def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

def append_log(record):
    entry = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        **record,
    }
    with LOG.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry, sort_keys=True) + "\n")
        f.flush()

def execute(*, dry_run=True, max_new=3, selected_rows=None):
    assert isinstance(dry_run, bool)
    assert isinstance(max_new, int) and 1 <= max_new <= 3
    check_frozen()

    records = load_records()
    matrix = pd.read_csv(MATRIX, dtype=str).fillna("")
    assert len(matrix) == 270

    if selected_rows is None:
        selected_rows = [90, 91, 92]
    assert isinstance(selected_rows, (list, tuple))
    assert 1 <= len(selected_rows) <= 3
    assert all(isinstance(x, int) for x in selected_rows)
    assert len(set(selected_rows)) == len(selected_rows)
    assert all(90 <= x <= 101 for x in selected_rows)

    selected = [
        x for x in records
        if int(x["matrix_row"]) in selected_rows
    ]
    assert len(selected) == len(selected_rows)
    assert [int(x["matrix_row"]) for x in selected] == sorted(selected_rows)

    pending = []
    completed = []

    for item in selected:
        out, _ = verify_item(item, matrix)
        row = int(item["matrix_row"])

        if (out / "completed.json").exists():
            # Independently audit existing completed work.
            completed.append(audit_completed(item, matrix))
        else:
            existing = [
                name for name in PARTIAL_FILES
                if (out / name).exists()
            ]
            assert not existing, (
                f"Partial experiment requires manual review: "
                f"row {row}: {existing}"
            )
            pending.append(item)

    print("Selected rows:", sorted(selected_rows))
    print("Previously completed and audited:", [
        x["matrix_row"] for x in completed
    ])
    print("Pending rows:", [
        int(x["matrix_row"]) for x in pending
    ])
    print("Mode:", "DRY RUN" if dry_run else "TRAINING")
    print("Maximum new experiments:", max_new)

    if dry_run:
        print("DRY RUN PASSED — no training or log writes")
        return {
            "pending": len(pending),
            "already_audited": len(completed),
            "training_performed": False,
        }

    assert CACHE.is_dir() and (CACHE / "Chakma").is_dir()
    assert torch.cuda.is_available()
    assert torch.cuda.is_bf16_supported()

    baseline = load_module("chakma_baseline_reference", BASELINE)
    runner = load_module("chakma_stage4_runner_v1", RUNNER)

    newly_audited = []

    for item in pending[:max_new]:
        row = int(item["matrix_row"])
        print("STARTING MATRIX ROW:", row, flush=True)

        try:
            runner.run_stage4(item, baseline, CACHE)
            check_frozen()
            result = audit_completed(item, matrix)
        except BaseException as exc:
            append_log({
                "matrix_row": row,
                "event": "EXECUTION_OR_AUDIT_FAILED",
                "error_type": type(exc).__name__,
                "error": str(exc)[:500],
                "audit_passed": False,
            })
            raise

        append_log({
            "event": "INDEPENDENT_AUDIT_PASSED",
            **result,
        })
        newly_audited.append(result)
        print("AUDIT PASSED — ROW:", row, flush=True)

    return {
        "newly_audited": newly_audited,
        "already_audited": completed,
        "training_performed": bool(newly_audited),
    }
