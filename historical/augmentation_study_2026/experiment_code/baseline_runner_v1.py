
import os, json, time, random, hashlib
from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import torch
import timm
import matplotlib.pyplot as plt

from PIL import Image, ImageOps
from torchvision import transforms
from torch.utils.data import Dataset, DataLoader, Sampler
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix
)

ROOT = Path("/content/drive/MyDrive/TTA_November_2026")
STUDY = ROOT / "augmentation_study_2026"
CACHE = Path("/content/augmentation_study_2026/images")

DATASETS = {
    "YARS": {
        "manifest": ROOT / "phase2c_yars_v4/yars_final_manifest_v4.csv",
        "sha256": "6adf7caf1e5eca5c4c8fdf8f5d90245d94d5836b746acf31aeef1d8076a34a2b",
        "train": 8692, "val": 1849, "classes": 35
    },
    "Chakma": {
        "manifest": ROOT / "phase3b_chakma_manifest_v4/chakma_final_manifest_v4.csv",
        "sha256": "4e4ae6e2f31217fe5eb56c6a45cf41fb56892279d350b0914ad39fea777dcd06",
        "train": 25346, "val": 5268, "classes": 48
    },
    "Nepali": {
        "manifest": ROOT / "phase3b_nepali_manifest_v4/nepali_final_manifest_v4.csv",
        "sha256": "0ef70e004c1691ab1753455eb7d1b28e21b77610254d9e69f9ec59c2fe6a8a82",
        "train": 83544, "val": 17359, "classes": 58
    }
}

MODELS = {
    "EfficientNet-B0": "efficientnet_b0",
    "DeiT-Tiny": "deit_tiny_patch16_224"
}

BATCH_SIZE = 64
IMAGE_SIZE = 224
MAX_EPOCHS = 30
PATIENCE = 5
LR = 1e-4
WEIGHT_DECAY = 0.01
ETA_MIN = 1e-6
NUM_WORKERS = 2

def timestamp():
    return datetime.now(timezone.utc).isoformat()

def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024*1024), b""):
            h.update(chunk)
    return h.hexdigest()

def atomic_save(obj, path):
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)

def atomic_json(obj, path):
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp, path)

def get_rng():
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all()
    }

def set_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    torch.cuda.set_rng_state_all(state["cuda"])

class CharacterDataset(Dataset):
    def __init__(self, frame, dataset_name, mapping):
        self.paths = frame["path"].astype(str).tolist()
        self.targets = [
            mapping[x] for x in frame["label"].astype(str)
        ]
        self.root = CACHE / dataset_name
        self.transform = transforms.Compose([
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(
                [0.485, 0.456, 0.406],
                [0.229, 0.224, 0.225]
            )
        ])

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        rel = Path(self.paths[index].replace("\\", "/"))
        if rel.is_absolute() or ".." in rel.parts:
            raise ValueError("Unsafe image path")
        path = self.root / rel
        with Image.open(path) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
            x = self.transform(im)
        return x, self.targets[index]

class EpochSampler(Sampler):
    def __init__(self, dataset, seed):
        self.dataset = dataset
        self.seed = seed
        self.epoch = 1

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __len__(self):
        return len(self.dataset)

    def __iter__(self):
        generator = torch.Generator()
        generator.manual_seed(
            self.seed + self.epoch * 100003
        )
        return iter(torch.randperm(
            len(self.dataset), generator=generator
        ).tolist())

def metrics(y_true, y_pred, n_classes):
    labels = list(range(n_classes))
    p, r, f, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels,
        average="macro", zero_division=0
    )
    _, _, wf, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels,
        average="weighted", zero_division=0
    )
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(p),
        "macro_recall": float(r),
        "macro_f1": float(f),
        "weighted_f1": float(wf),
        "balanced_accuracy": float(
            balanced_accuracy_score(y_true, y_pred)
        )
    }

def epoch_pass(model, loader, device, n_classes,
               optimizer=None):
    training = optimizer is not None
    model.train(training)
    total_loss, count = 0.0, 0
    y_true, y_pred = [], []
    start = time.perf_counter()

    context = (
        torch.enable_grad()
        if training else torch.inference_mode()
    )

    with context:
        for images, targets in loader:
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            if training:
                optimizer.zero_grad(set_to_none=True)

            with torch.autocast(
                device_type="cuda", dtype=torch.bfloat16
            ):
                logits = model(images)
                loss = torch.nn.functional.cross_entropy(
                    logits, targets
                )

            if training:
                loss.backward()
                optimizer.step()

            size = targets.size(0)
            total_loss += loss.item() * size
            count += size
            y_true.extend(targets.cpu().tolist())
            y_pred.extend(
                logits.argmax(1).detach().cpu().tolist()
            )

    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start

    result = metrics(y_true, y_pred, n_classes)
    result["loss"] = total_loss / count
    result["seconds"] = elapsed
    return result, y_true, y_pred

def save_curves(history, out, dataset, model_name):
    frame = pd.DataFrame(history)

    for name, train_col, val_col, ylabel in [
        ("loss", "train_loss", "val_loss", "Loss"),
        ("f1", "train_macro_f1", "val_macro_f1", "Macro-F1")
    ]:
        fig, ax = plt.subplots(figsize=(9, 5))
        ax.plot(frame["epoch"], frame[train_col],
                label="Training")
        ax.plot(frame["epoch"], frame[val_col],
                label="Validation")
        ax.set_xlabel("Epoch")
        ax.set_ylabel(ylabel)
        ax.set_title(
            f"{dataset} — {model_name} baseline {ylabel}"
        )
        ax.legend()
        ax.grid(alpha=0.2)
        fig.tight_layout()
        fig.savefig(out / f"{name}_curve.png", dpi=300)
        plt.close(fig)

def run_baseline(dataset_name, model_label, seed):
    if dataset_name not in DATASETS:
        raise ValueError("Unknown dataset")
    if model_label not in MODELS:
        raise ValueError("Unknown model")
    if seed not in (42, 123, 2026):
        raise ValueError("Unapproved seed")

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("BF16 required")

    device = torch.device("cuda")
    gpu = torch.cuda.get_device_name(0)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    seed_all(seed)

    spec = DATASETS[dataset_name]
    manifest = spec["manifest"]
    if not manifest.is_file():
        raise FileNotFoundError(manifest)

    actual_hash = sha256(manifest)
    if actual_hash != spec["sha256"]:
        raise RuntimeError("Frozen manifest SHA256 mismatch")

    model_id = MODELS[model_label]
    run_name = (
        f"{dataset_name}_{model_label}_seed{seed}"
        .replace("-", "_")
    )
    out = STUDY / "stage3_baselines" / run_name
    out.mkdir(parents=True, exist_ok=True)

    config = {
        "dataset": dataset_name,
        "model": model_id,
        "seed": seed,
        "manifest_sha256": actual_hash,
        "batch_size": BATCH_SIZE,
        "image_size": IMAGE_SIZE,
        "max_epochs": MAX_EPOCHS,
        "patience": PATIENCE,
        "learning_rate": LR,
        "weight_decay": WEIGHT_DECAY,
        "eta_min": ETA_MIN,
        "scheduler": "CosineAnnealingLR",
        "optimizer": "AdamW",
        "precision": "BF16",
        "preprocessing": "Resize224_ToTensor_ImageNetNormalize",
        "augmentation": "none",
        "selection": "validation_macro_f1",
        "sampler": "epoch_seeded_randperm_v1"
    }
    config_id = hashlib.sha256(
        json.dumps(config, sort_keys=True).encode()
    ).hexdigest()

    config_path = out / "experiment_config.json"
    if config_path.exists():
        previous = json.loads(
            config_path.read_text(encoding="utf-8")
        )
        if previous != config:
            raise RuntimeError(
                "Existing experiment configuration differs"
            )
    else:
        atomic_json(config, config_path)

    latest = out / "latest_checkpoint.pt"
    best = out / "best_model.pt"
    complete = out / "completed.json"

    if complete.exists():
        summary = json.loads(complete.read_text())
        if summary.get("config_sha256") != config_id:
            raise RuntimeError("Completed run config mismatch")
        if not best.exists():
            raise RuntimeError("Best model checkpoint missing")
        print("Already completed:", run_name)
        print(json.dumps(summary, indent=2))
        return summary

    df = pd.read_csv(manifest, dtype=str)
    required = {"path", "label", "split"}
    if not required.issubset(df.columns):
        raise RuntimeError("Missing manifest columns")

    labels = sorted(df["label"].unique().tolist())
    mapping = {label: i for i, label in enumerate(labels)}
    train_df = df[df["split"] == "train"].copy()
    val_df = df[df["split"] == "val"].copy()

    if (
        len(train_df) != spec["train"]
        or len(val_df) != spec["val"]
        or len(labels) != spec["classes"]
    ):
        raise RuntimeError("Frozen dataset counts mismatch")

    atomic_json(mapping, out / "class_mapping.json")

    train_set = CharacterDataset(
        train_df, dataset_name, mapping
    )
    val_set = CharacterDataset(
        val_df, dataset_name, mapping
    )
    sampler = EpochSampler(train_set, seed)

    # Explicit generators isolate DataLoader worker seeding
    # from the global training RNG state.
    train_generator = torch.Generator()
    train_generator.manual_seed(seed + 700001)
    val_generator = torch.Generator()
    val_generator.manual_seed(seed + 700002)

    train_loader = DataLoader(
        train_set, batch_size=BATCH_SIZE,
        sampler=sampler, num_workers=NUM_WORKERS,
        pin_memory=True,
        persistent_workers=NUM_WORKERS > 0,
        generator=train_generator
    )
    val_loader = DataLoader(
        val_set, batch_size=BATCH_SIZE,
        shuffle=False, num_workers=NUM_WORKERS,
        pin_memory=True,
        persistent_workers=NUM_WORKERS > 0,
        generator=val_generator
    )

    resuming = latest.exists()
    model = timm.create_model(
        model_id,
        pretrained=not resuming,
        num_classes=len(labels)
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LR,
        weight_decay=WEIGHT_DECAY
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=MAX_EPOCHS, eta_min=ETA_MIN
    )

    start_epoch = 1
    best_f1 = -1.0
    best_epoch = 0
    bad_epochs = 0
    history = []

    if resuming:
        ckpt = torch.load(
            latest, map_location="cpu",
            weights_only=False
        )
        if ckpt["config_sha256"] != config_id:
            raise RuntimeError("Checkpoint config mismatch")

        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        set_rng(ckpt["rng"])

        train_generator.set_state(
            ckpt["train_generator_state"]
        )
        val_generator.set_state(
            ckpt["val_generator_state"]
        )

        start_epoch = ckpt["epoch"] + 1
        best_f1 = ckpt["best_f1"]
        best_epoch = ckpt["best_epoch"]
        bad_epochs = ckpt["bad_epochs"]
        history = ckpt["history"]

        if best_epoch > 0 and not best.exists():
            raise RuntimeError(
                "Best checkpoint missing; recovery unsafe"
            )

        print("Resuming after epoch", ckpt["epoch"])

    print("=" * 68)
    print("STAGE 3 — CONTROLLED BASELINE")
    print("=" * 68)
    print("Run:", run_name)
    print("GPU:", gpu)
    print("Training images:", len(train_set))
    print("Validation images:", len(val_set))
    print("Classes:", len(labels))
    print("Configuration SHA256:", config_id)
    print("Started:", timestamp())

    torch.cuda.reset_peak_memory_stats()

    for epoch in range(start_epoch, MAX_EPOCHS + 1):
        sampler.set_epoch(epoch)

        train_m, _, _ = epoch_pass(
            model, train_loader, device,
            len(labels), optimizer
        )
        val_m, true, pred = epoch_pass(
            model, val_loader, device, len(labels)
        )

        scheduler.step()

        improved = val_m["macro_f1"] > best_f1 + 1e-6

        if improved:
            best_f1 = val_m["macro_f1"]
            best_epoch = epoch
            bad_epochs = 0

            atomic_save({
                "model": model.state_dict(),
                "model_name": model_id,
                "class_mapping": mapping,
                "manifest_sha256": actual_hash,
                "config_sha256": config_id,
                "seed": seed,
                "best_epoch": epoch,
                "validation_metrics": val_m
            }, best)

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
            "val_balanced_accuracy": val_m["balanced_accuracy"],
            "train_seconds": train_m["seconds"],
            "val_seconds": val_m["seconds"]
        })

        # Save checkpoint before auxiliary history CSV.
        atomic_save({
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "rng": get_rng(),
            "train_generator_state":
                train_generator.get_state(),
            "val_generator_state":
                val_generator.get_state(),
            "history": history,
            "best_f1": best_f1,
            "best_epoch": best_epoch,
            "bad_epochs": bad_epochs,
            "config_sha256": config_id
        }, latest)

        pd.DataFrame(history).to_csv(
            out / "history.csv", index=False
        )

        print(
            f"Epoch {epoch:02d} | "
            f"Train loss {train_m['loss']:.4f} | "
            f"Val loss {val_m['loss']:.4f} | "
            f"Val F1 {val_m['macro_f1']:.4f} | "
            f"Best {best_f1:.4f} (epoch {best_epoch}) | "
            f"Patience {bad_epochs}/{PATIENCE}",
            flush=True
        )

        if bad_epochs >= PATIENCE:
            print("Early stopping triggered.")
            break

    # Handles a resumed run that had already reached
    # the stopping condition before interruption.
    if history:
        pd.DataFrame(history).to_csv(
            out / "history.csv", index=False
        )
        save_curves(history, out, dataset_name, model_label)

    if not best.exists():
        raise RuntimeError("Best checkpoint was not created")

    best_record = next(
        x for x in history
        if x["epoch"] == best_epoch
    )

    summary = {
        "dataset": dataset_name,
        "model": model_id,
        "seed": seed,
        "manifest_sha256": actual_hash,
        "config_sha256": config_id,
        "gpu": gpu,
        "epochs_completed": len(history),
        "best_epoch": best_epoch,
        "best_validation_macro_f1": best_f1,
        "best_validation_accuracy":
            best_record["val_accuracy"],
        "total_training_seconds": sum(
            x["train_seconds"] for x in history
        ),
        "total_validation_seconds": sum(
            x["val_seconds"] for x in history
        ),
        "peak_gpu_memory_gib":
            torch.cuda.max_memory_allocated() / 1024**3,
        "early_stopped": bad_epochs >= PATIENCE,
        "finished_at": timestamp()
    }

    atomic_json(summary, complete)

    print("\n" + "=" * 68)
    print("STAGE 3C-1 BASELINE COMPLETED")
    print("=" * 68)
    print(json.dumps(summary, indent=2))
    print("Artifacts:", out)

    return summary
