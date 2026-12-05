
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import timm

from torch.utils.data import DataLoader
from sklearn.metrics import classification_report, confusion_matrix

def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def write_json(data, path, baseline):
    baseline.atomic_json(data, Path(path))

def load_checkpoint(path):
    # Trusted checkpoints produced by this research pipeline.
    # Restricted loading supports NumPy RNG state.
    safe_types = [
        np._core.multiarray._reconstruct,
        np.ndarray,
        np.dtype,
        type(np.dtype("uint32")),
        type(np.dtype("float64")),
    ]
    with torch.serialization.safe_globals(safe_types):
        return torch.load(
            path, map_location="cpu", weights_only=True
        )

def run_stage4(item, baseline, cache):
    out = Path(item["output_directory"])
    config_path = out / "experiment_config.json"

    assert config_path.is_file()
    config = json.loads(config_path.read_text())

    # Recompute the frozen configuration identity.
    config_body = {
        k: v for k, v in config.items()
        if k != "config_sha256"
    }
    config_hash = hashlib.sha256(
        json.dumps(config_body, sort_keys=True).encode()
    ).hexdigest()

    assert config_hash == config["config_sha256"], (
        "Frozen configuration hash mismatch"
    )

    assert config["stage"] == 4
    assert config["dataset"] == "Nepali"
    assert config["model"] == "deit_tiny_patch16_224"
    assert config["augmentation"] == "none"
    assert config["num_workers"] == 0
    assert config["precision"] == "BF16"

    seed = int(item["seed"])
    shots = int(item["shots_per_class"])
    condition = item["condition"]

    assert config["seed"] == seed
    assert config["shots_per_class"] == shots
    assert config["condition"] == condition
    assert config["initialization_sha256"] == (
        item["initialization_sha256"]
    )
    assert config["fewshot_manifest_sha256"] == (
        item["fewshot_manifest_sha256"]
    )

    manifest = Path(item["fewshot_manifest"])
    init_path = Path(item["initialization_path"])

    assert digest(manifest) == (
        config["fewshot_manifest_sha256"]
    )
    assert digest(init_path) == (
        config["initialization_sha256"]
    )

    completed_path = out / "completed.json"
    best_path = out / "best_model.pt"
    latest_path = out / "latest_checkpoint.pt"

    if completed_path.exists():
        summary = json.loads(completed_path.read_text())
        assert summary["config_sha256"] == config_hash
        assert best_path.is_file()
        print("Already completed:", out)
        return summary

    assert torch.cuda.is_available()
    assert torch.cuda.is_bf16_supported()

    device = torch.device("cuda")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    baseline.seed_all(seed)

    master_path = Path(
        "/content/drive/MyDrive/TTA_November_2026/"
        "phase3b_nepali_manifest_v4/nepali_final_manifest_v4.csv"
    )
    assert digest(master_path) == (
        config["frozen_manifest_sha256"]
    )

    master = pd.read_csv(master_path, dtype=str)
    train = pd.read_csv(manifest, dtype=str)
    val = master.loc[
        master["split"] == "val"
    ].copy()

    # Nepali-specific partition and sample provenance checks.
    assert len(master) == 119409
    assert int((master["split"] == "train").sum()) == 83544
    assert len(val) == 17359

    assert set(train["source_manifest_sha256"]) == {
        config["frozen_manifest_sha256"]
    }
    assert set(train["sampling_seed"]) == {str(seed)}
    assert set(train["shots_per_class"]) == {str(shots)}

    assert all(
        (Path(cache) / "Nepali" / rel).is_file()
        for rel in train["path"].astype(str)
    ), "Missing verified Nepali training image"

    assert all(
        (Path(cache) / "Nepali" / rel).is_file()
        for rel in val["path"].astype(str)
    ), "Missing verified Nepali validation image"

    assert set(train["split"]) == {"train"}
    assert len(train) == config["train_count"]
    assert len(val) == config["validation_count"]

    # Verify training identities against the frozen
    # master training partition, never against test data.
    master_train = master.loc[
        master["split"] == "train"
    ]
    allowed = set(
        zip(
            master_train["path"],
            master_train["label"],
            master_train["sha256"]
        )
    )
    selected = set(
        zip(
            train["path"],
            train["label"],
            train["sha256"]
        )
    )
    assert len(selected) == len(train)
    assert selected.issubset(allowed)

    mapping_path = out / "class_mapping.json"
    assert mapping_path.is_file()
    mapping = json.loads(mapping_path.read_text())

    labels = [
        label for label, index in
        sorted(mapping.items(), key=lambda x: x[1])
    ]
    assert sorted(mapping.values()) == list(range(58))
    assert len(labels) == config["target_classes"]
    assert set(train["label"]) == set(labels)
    assert set(val["label"]) == set(labels)

    # Correct the dataset root for manifest paths
    # already beginning with Nepali/.
    train_set = baseline.CharacterDataset(
        train, "Nepali", mapping
    )
    val_set = baseline.CharacterDataset(
        val, "Nepali", mapping
    )
    train_set.root = Path(cache) / "Nepali"
    val_set.root = Path(cache) / "Nepali"

    sampler = baseline.EpochSampler(train_set, seed)

    train_gen = torch.Generator()
    train_gen.manual_seed(seed + 700001)

    val_gen = torch.Generator()
    val_gen.manual_seed(seed + 700002)

    batch_size = config["batch_size"]

    train_loader = DataLoader(
        train_set,
        batch_size=batch_size,
        sampler=sampler,
        num_workers=0,
        pin_memory=True,
        generator=train_gen
    )
    val_loader = DataLoader(
        val_set,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=True,
        generator=val_gen
    )

    model = timm.create_model(
        "deit_tiny_patch16_224",
        pretrained=False,
        num_classes=len(labels)
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config["learning_rate"],
        weight_decay=config["weight_decay"]
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=config["max_epochs"],
        eta_min=config["eta_min"]
    )

    start_epoch = 1
    best_f1 = -1.0
    best_epoch = 0
    bad_epochs = 0
    history = []

    if latest_path.exists():
        ckpt = load_checkpoint(latest_path)
        assert ckpt["config_sha256"] == config_hash

        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        baseline.set_rng(ckpt["rng"])

        train_gen.set_state(
            ckpt["train_generator_state"]
        )
        val_gen.set_state(
            ckpt["val_generator_state"]
        )

        start_epoch = ckpt["epoch"] + 1
        best_f1 = ckpt["best_f1"]
        best_epoch = ckpt["best_epoch"]
        bad_epochs = ckpt["bad_epochs"]
        history = ckpt["history"]

        if best_epoch > 0:
            assert best_path.is_file(), (
                "Best checkpoint missing; unsafe to resume"
            )

        print("Resuming after epoch", ckpt["epoch"])

    else:
        initial = load_checkpoint(init_path)
        assert "model" in initial
        model.load_state_dict(
            initial["model"], strict=True
        )
        del initial

    print("=" * 68)
    print("STAGE 4 TRAINING:", condition)
    print("Seed:", seed, "| Shots:", shots)
    print("Training:", len(train), "| Validation:", len(val))
    print("GPU:", torch.cuda.get_device_name(0))
    print("Config SHA256:", config_hash)
    print("Output:", out)
    print("=" * 68, flush=True)

    for epoch in range(
        start_epoch, config["max_epochs"] + 1
    ):
        sampler.set_epoch(epoch)

        train_m, _, _ = baseline.epoch_pass(
            model, train_loader, device,
            len(labels), optimizer
        )
        val_m, true, pred = baseline.epoch_pass(
            model, val_loader, device, len(labels)
        )

        scheduler.step()

        improved = (
            val_m["macro_f1"] > best_f1 + 1e-6
        )

        if improved:
            best_f1 = val_m["macro_f1"]
            best_epoch = epoch
            bad_epochs = 0

            baseline.atomic_save({
                "model": model.state_dict(),
                "model_name": "deit_tiny_patch16_224",
                "class_mapping": mapping,
                "config_sha256": config_hash,
                "seed": seed,
                "best_epoch": epoch,
                "validation_metrics": val_m,
            }, best_path)

            pd.DataFrame({
                "true_index": true,
                "predicted_index": pred
            }).to_csv(
                out / "best_validation_predictions.csv",
                index=False
            )

            report = classification_report(
                true, pred,
                labels=list(range(len(labels))),
                target_names=labels,
                output_dict=True,
                zero_division=0
            )
            pd.DataFrame(report).transpose().to_csv(
                out / "per_class_metrics.csv"
            )

            cm = confusion_matrix(
                true, pred,
                labels=list(range(len(labels)))
            )
            pd.DataFrame(
                cm, index=labels, columns=labels
            ).to_csv(out / "confusion_matrix.csv")

        else:
            bad_epochs += 1

        history.append({
            "epoch": epoch,
            "lr": optimizer.param_groups[0]["lr"],
            "train_loss": train_m["loss"],
            "train_accuracy": train_m["accuracy"],
            "train_macro_f1": train_m["macro_f1"],
            "val_loss": val_m["loss"],
            "val_accuracy": val_m["accuracy"],
            "val_macro_f1": val_m["macro_f1"],
            "val_macro_precision": val_m["macro_precision"],
            "val_macro_recall": val_m["macro_recall"],
            "val_weighted_f1": val_m["weighted_f1"],
            "val_balanced_accuracy":
                val_m["balanced_accuracy"],
            "train_seconds": train_m["seconds"],
            "val_seconds": val_m["seconds"]
        })

        baseline.atomic_save({
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "rng": baseline.get_rng(),
            "train_generator_state":
                train_gen.get_state(),
            "val_generator_state":
                val_gen.get_state(),
            "history": history,
            "best_f1": best_f1,
            "best_epoch": best_epoch,
            "bad_epochs": bad_epochs,
            "config_sha256": config_hash
        }, latest_path)

        pd.DataFrame(history).to_csv(
            out / "history.csv", index=False
        )
        write_json(
            history, out / "history.json", baseline
        )

        print(
            f"Epoch {epoch:02d}"
            f" | Train loss {train_m['loss']:.4f}"
            f" | Val F1 {val_m['macro_f1']:.5f}"
            f" | Best {best_f1:.5f}"
            f" (epoch {best_epoch})"
            f" | Patience {bad_epochs}/{config['patience']}",
            flush=True
        )

        if bad_epochs >= config["patience"]:
            break

    assert best_path.is_file()
    assert history

    summary = {
        "stage": 4,
        "condition": condition,
        "dataset": "Nepali",
        "model": "deit_tiny_patch16_224",
        "seed": seed,
        "shots_per_class": shots,
        "epochs_completed": len(history),
        "best_epoch": best_epoch,
        "best_validation_macro_f1": best_f1,
        "config_sha256": config_hash,
        "held_out_test_evaluated": False
    }

    write_json(summary, completed_path, baseline)

    print(
        "TRAINING COMPLETE |", condition,
        "| Best validation macro-F1:",
        f"{best_f1:.6f}",
        flush=True
    )

    return summary
