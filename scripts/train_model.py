
import sys
import json
import time
import random
import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from torch.utils.data import DataLoader
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_auc_score
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.classification.model import (
    build_model,
    get_device,
    SUPPORTED_MODELS
)

from src.classification.data import (
    load_split_records,
    OCTDataset,
    CLASSES
)


# --------------------------------------------------
# REPRODUCIBILITY
# --------------------------------------------------

def set_seed(seed):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# --------------------------------------------------
# METRICS
# --------------------------------------------------

def calculate_metrics(y_true, probabilities):

    y_true = np.asarray(y_true)
    probabilities = np.asarray(probabilities)

    predictions = probabilities.argmax(axis=1)

    cm = confusion_matrix(
        y_true,
        predictions,
        labels=np.arange(len(CLASSES))
    )

    specificity = []

    for i in range(len(CLASSES)):

        tp = cm[i, i]
        fn = cm[i, :].sum() - tp
        fp = cm[:, i].sum() - tp

        tn = cm.sum() - tp - fn - fp

        spec = tn / (tn + fp) if (tn + fp) > 0 else 0

        specificity.append(float(spec))

    try:
        auc = roc_auc_score(
            y_true,
            probabilities,
            multi_class="ovr",
            average="macro",
            labels=np.arange(len(CLASSES))
        )
    except ValueError:
        auc = None

    report = classification_report(
        y_true,
        predictions,
        labels=np.arange(len(CLASSES)),
        target_names=CLASSES,
        output_dict=True,
        zero_division=0
    )

    metrics = {
        "accuracy": float(
            accuracy_score(y_true, predictions)
        ),

        "precision_macro": float(
            precision_score(
                y_true,
                predictions,
                average="macro",
                zero_division=0
            )
        ),

        "recall_macro": float(
            recall_score(
                y_true,
                predictions,
                average="macro",
                zero_division=0
            )
        ),

        "specificity_macro": float(
            np.mean(specificity)
        ),

        "f1_macro": float(
            f1_score(
                y_true,
                predictions,
                average="macro",
                zero_division=0
            )
        ),

        "roc_auc_macro_ovr": (
            float(auc) if auc is not None else None
        ),

        "per_class_specificity": {
            CLASSES[i]: specificity[i]
            for i in range(len(CLASSES))
        },

        "classification_report": report,

        "confusion_matrix": cm.tolist()
    }

    return metrics, predictions, cm


# --------------------------------------------------
# MODEL EVALUATION
# --------------------------------------------------

def evaluate(model, loader, loss_fn, device, amp):

    model.eval()

    loss_sum = 0.0
    total_samples = 0

    y_true = []
    probabilities = []

    with torch.inference_mode():

        for images, labels in loader:

            images = images.to(
                device,
                non_blocking=True
            )

            labels = labels.to(
                device,
                non_blocking=True
            )

            with torch.autocast(
                device_type=device.type,
                enabled=amp
            ):

                logits = model(images)
                loss = loss_fn(logits, labels)

            batch_size = labels.size(0)

            loss_sum += loss.item() * batch_size
            total_samples += batch_size

            y_true.extend(
                labels.cpu().numpy().tolist()
            )

            probabilities.extend(
                torch.softmax(
                    logits.float(),
                    dim=1
                ).cpu().numpy().tolist()
            )

    probabilities = np.asarray(probabilities)

    metrics, predictions, cm = calculate_metrics(
        y_true,
        probabilities
    )

    metrics["loss"] = float(
        loss_sum / max(total_samples, 1)
    )

    return metrics, y_true, probabilities, predictions, cm


# --------------------------------------------------
# PLOT GENERATION
# --------------------------------------------------

def save_training_plots(history, output_dir):

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    epochs = range(1, len(history["train_loss"]) + 1)

    # Loss plot
    plt.figure(figsize=(8, 5))

    plt.plot(
        epochs,
        history["train_loss"],
        label="Training Loss"
    )

    plt.plot(
        epochs,
        history["val_loss"],
        label="Validation Loss"
    )

    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training and Validation Loss")
    plt.legend()
    plt.grid(True)

    plt.tight_layout()

    plt.savefig(
        output_dir / "loss_curve.png",
        dpi=300
    )

    plt.close()

    # Accuracy plot
    plt.figure(figsize=(8, 5))

    plt.plot(
        epochs,
        history["train_accuracy"],
        label="Training Accuracy"
    )

    plt.plot(
        epochs,
        history["val_accuracy"],
        label="Validation Accuracy"
    )

    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Training and Validation Accuracy")
    plt.legend()
    plt.grid(True)

    plt.tight_layout()

    plt.savefig(
        output_dir / "accuracy_curve.png",
        dpi=300
    )

    plt.close()

    # Macro F1 plot
    plt.figure(figsize=(8, 5))

    plt.plot(
        epochs,
        history["train_f1"],
        label="Training Macro F1"
    )

    plt.plot(
        epochs,
        history["val_f1"],
        label="Validation Macro F1"
    )

    plt.xlabel("Epoch")
    plt.ylabel("Macro F1")
    plt.title("Training and Validation Macro F1")
    plt.legend()
    plt.grid(True)

    plt.tight_layout()

    plt.savefig(
        output_dir / "f1_curve.png",
        dpi=300
    )

    plt.close()


def save_confusion_matrix(cm, output_path):

    plt.figure(figsize=(7, 6))

    plt.imshow(cm, interpolation="nearest")

    plt.title("Test Confusion Matrix")
    plt.colorbar()

    ticks = np.arange(len(CLASSES))

    plt.xticks(ticks, CLASSES, rotation=30)
    plt.yticks(ticks, CLASSES)

    plt.xlabel("Predicted Class")
    plt.ylabel("Actual Class")

    threshold = cm.max() / 2 if cm.size else 0

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):

            plt.text(
                j,
                i,
                str(cm[i, j]),
                ha="center",
                va="center",
                color="white" if cm[i, j] > threshold else "black"
            )

    plt.tight_layout()

    plt.savefig(
        output_path,
        dpi=300
    )

    plt.close()


# --------------------------------------------------
# INFERENCE SPEED
# --------------------------------------------------

def measure_inference_time(model, loader, device, amp):

    model.eval()

    images, _ = next(iter(loader))

    images = images.to(device)

    # Warm-up
    with torch.inference_mode():

        for _ in range(5):

            with torch.autocast(
                device_type=device.type,
                enabled=amp
            ):
                model(images)

    if device.type == "cuda":
        torch.cuda.synchronize()

    start = time.perf_counter()

    with torch.inference_mode():

        for _ in range(20):

            with torch.autocast(
                device_type=device.type,
                enabled=amp
            ):
                model(images)

    if device.type == "cuda":
        torch.cuda.synchronize()

    elapsed = time.perf_counter() - start

    return (
        elapsed / (20 * len(images)) * 1000
    )


# --------------------------------------------------
# MAIN TRAINING FUNCTION
# --------------------------------------------------

def main():

    parser = argparse.ArgumentParser(
        description="Train OCT retinal classification models"
    )

    parser.add_argument(
        "--model",
        required=True,
        choices=SUPPORTED_MODELS
    )

    parser.add_argument(
        "--dataset-root",
        default=str(
            PROJECT_ROOT / "data" / "balanced_dataset"
        )
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=15
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=8
    )

    parser.add_argument(
        "--image-size",
        type=int,
        default=224
    )

    parser.add_argument(
        "--workers",
        type=int,
        default=0
    )

    parser.add_argument(
        "--lr",
        type=float,
        default=1e-4
    )

    parser.add_argument(
        "--patience",
        type=int,
        default=5
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42
    )

    parser.add_argument(
        "--no-pretrained",
        action="store_true"
    )

    args = parser.parse_args()

    # Basic argument validation.
    if args.epochs < 1:
        parser.error("--epochs must be at least 1")

    if args.batch_size < 1:
        parser.error("--batch-size must be at least 1")

    if args.workers < 0:
        parser.error("--workers cannot be negative")

    if args.lr <= 0:
        parser.error("--lr must be positive")

    set_seed(args.seed)

    device = get_device()

    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True

    amp = device.type == "cuda"

    print("\n" + "=" * 60)
    print("OCT RETINAL CLASSIFICATION")
    print("=" * 60)

    print("Model:", args.model)
    print("Dataset:", args.dataset_root)
    print("Device:", device)
    print("Epochs:", args.epochs)
    print("Batch size:", args.batch_size)
    print("Image size:", args.image_size)
    print("Pretrained:", not args.no_pretrained)

    # --------------------------------------------------
    # LOAD FIXED DATASET SPLITS
    # --------------------------------------------------

    splits = load_split_records(
        args.dataset_root
    )

    train_records = splits["train"]
    val_records = splits["validation"]
    test_records = splits["test"]

    print("\nDATASET SUMMARY")

    for split_name, records in splits.items():

        print(
            f"\n{split_name.upper()}: {len(records)} images"
        )

        for index, class_name in enumerate(CLASSES):

            count = sum(
                label == index
                for _, label in records
            )

            print(
                f"{class_name}: {count}"
            )

    # --------------------------------------------------
    # CREATE DATASETS
    # --------------------------------------------------

    train_ds = OCTDataset(
        train_records,
        image_size=args.image_size,
        training=True
    )

    val_ds = OCTDataset(
        val_records,
        image_size=args.image_size,
        training=False
    )

    test_ds = OCTDataset(
        test_records,
        image_size=args.image_size,
        training=False
    )

    # --------------------------------------------------
    # CREATE DATALOADERS
    # --------------------------------------------------

    train_dl = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=device.type == "cuda"
    )

    val_dl = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=device.type == "cuda"
    )

    test_dl = DataLoader(
        test_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=device.type == "cuda"
    )

    # --------------------------------------------------
    # BUILD MODEL
    # --------------------------------------------------

    model = build_model(
        model_name=args.model,
        pretrained=not args.no_pretrained,
        num_classes=len(CLASSES),
        in_channels=1
    )

    model = model.to(device)

    print("\nModel successfully initialized.")

    # Balanced dataset: ordinary unweighted cross entropy.
    loss_fn = nn.CrossEntropyLoss()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=1e-4
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=2
    )

    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=amp
    )

    # --------------------------------------------------
    # OUTPUT DIRECTORIES
    # --------------------------------------------------

    output_root = PROJECT_ROOT / "outputs"

    model_dir = (
        output_root / "models" / args.model
    )

    report_dir = (
        output_root / "reports" / args.model
    )

    model_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    report_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    checkpoint_path = (
        model_dir / "best_model.pth"
    )

    # --------------------------------------------------
    # TRAINING HISTORY
    # --------------------------------------------------

    history = {
        "train_loss": [],
        "val_loss": [],
        "train_accuracy": [],
        "val_accuracy": [],
        "train_f1": [],
        "val_f1": []
    }

    best_f1 = -1.0
    best_epoch = 0
    stale_epochs = 0

    training_start = time.perf_counter()

    # --------------------------------------------------
    # TRAINING LOOP
    # --------------------------------------------------

    for epoch in range(1, args.epochs + 1):

        model.train()

        running_loss = 0.0

        y_true = []
        y_pred = []

        epoch_start = time.perf_counter()

        for images, labels in train_dl:

            images = images.to(
                device,
                non_blocking=True
            )

            labels = labels.to(
                device,
                non_blocking=True
            )

            optimizer.zero_grad(
                set_to_none=True
            )

            with torch.autocast(
                device_type=device.type,
                enabled=amp
            ):

                logits = model(images)
                loss = loss_fn(logits, labels)

            scaler.scale(loss).backward()

            scaler.step(optimizer)
            scaler.update()

            running_loss += (
                loss.item() * labels.size(0)
            )

            predictions = logits.detach().argmax(
                dim=1
            )

            y_true.extend(
                labels.cpu().tolist()
            )

            y_pred.extend(
                predictions.cpu().tolist()
            )

        train_loss = (
            running_loss / len(train_ds)
        )

        train_accuracy = accuracy_score(
            y_true,
            y_pred
        )

        train_f1 = f1_score(
            y_true,
            y_pred,
            average="macro",
            zero_division=0
        )

        # Validation evaluation after every epoch.
        val_metrics, _, _, _, _ = evaluate(
            model,
            val_dl,
            loss_fn,
            device,
            amp
        )

        scheduler.step(
            val_metrics["f1_macro"]
        )

        history["train_loss"].append(
            float(train_loss)
        )

        history["val_loss"].append(
            val_metrics["loss"]
        )

        history["train_accuracy"].append(
            float(train_accuracy)
        )

        history["val_accuracy"].append(
            val_metrics["accuracy"]
        )

        history["train_f1"].append(
            float(train_f1)
        )

        history["val_f1"].append(
            val_metrics["f1_macro"]
        )

        epoch_seconds = (
            time.perf_counter() - epoch_start
        )

        current_lr = optimizer.param_groups[0]["lr"]

        print(
            f"\nEpoch {epoch}/{args.epochs} "
            f"| Train Loss: {train_loss:.4f} "
            f"| Val Loss: {val_metrics['loss']:.4f} "
            f"| Train Acc: {train_accuracy:.4f} "
            f"| Val Acc: {val_metrics['accuracy']:.4f} "
            f"| Val Macro F1: {val_metrics['f1_macro']:.4f} "
            f"| LR: {current_lr:.7f} "
            f"| Time: {epoch_seconds:.1f}s",
            flush=True
        )

        # Save checkpoint using validation Macro F1.
        if val_metrics["f1_macro"] > best_f1:

            best_f1 = val_metrics["f1_macro"]
            best_epoch = epoch
            stale_epochs = 0

            torch.save(
                {
                    "model_name": args.model,
                    "model_state_dict": model.state_dict(),
                    "class_names": CLASSES,
                    "image_size": args.image_size,
                    "best_epoch": epoch,
                    "best_validation_macro_f1": best_f1,
                    "seed": args.seed
                },
                checkpoint_path
            )

            print(
                "Best checkpoint updated."
            )

        else:

            stale_epochs += 1

        if stale_epochs >= args.patience:

            print(
                "\nEarly stopping triggered."
            )

            break

    training_seconds = (
        time.perf_counter() - training_start
    )

    # --------------------------------------------------
    # SAVE TRAINING HISTORY
    # --------------------------------------------------

    save_training_plots(
        history,
        report_dir
    )

    with open(
        report_dir / "history.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            history,
            file,
            indent=4
        )

    # --------------------------------------------------
    # LOAD BEST VALIDATION CHECKPOINT
    # --------------------------------------------------

    print("\nLoading best validation checkpoint...")

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=True
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    # --------------------------------------------------
    # FINAL TEST EVALUATION
    # Test set is evaluated only after model selection.
    # --------------------------------------------------

    print("\nEvaluating untouched test split...")

    test_metrics, y_true, probabilities, predictions, cm = evaluate(
        model,
        test_dl,
        loss_fn,
        device,
        amp
    )

    # --------------------------------------------------
    # INFERENCE SPEED
    # --------------------------------------------------

    inference_ms = measure_inference_time(
        model,
        test_dl,
        device,
        amp
    )

    model_size_mb = (
        checkpoint_path.stat().st_size
        / (1024 ** 2)
    )

    # --------------------------------------------------
    # FINAL REPORT
    # --------------------------------------------------

    test_metrics.update(
        {
            "model": args.model,
            "best_epoch": best_epoch,
            "best_validation_macro_f1": float(best_f1),
            "training_seconds": float(training_seconds),
            "inference_ms_per_image": float(inference_ms),
            "model_size_mb": float(model_size_mb),
            "train_samples": len(train_ds),
            "validation_samples": len(val_ds),
            "test_samples": len(test_ds),
            "class_names": CLASSES,
            "image_size": args.image_size,
            "batch_size": args.batch_size,
            "learning_rate": args.lr,
            "seed": args.seed,
            "pretrained": not args.no_pretrained,
            "evaluation_split": "balanced_dataset/test",
            "official_test_evaluated": True,
            "warning": (
                "Exact duplicate and pixel-hash checks were performed "
                "during dataset preparation. Patient-level independence "
                "has not been established."
            )
        }
    )

    with open(
        report_dir / "test_metrics.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            test_metrics,
            file,
            indent=4
        )

    # Confusion matrix.
    save_confusion_matrix(
        cm,
        report_dir / "test_confusion_matrix.png"
    )

    # Save raw confusion matrix.
    np.savetxt(
        report_dir / "test_confusion_matrix.csv",
        cm,
        delimiter=",",
        fmt="%d"
    )

    # Save per-image predictions.
    with open(
        report_dir / "test_predictions.csv",
        "w",
        encoding="utf-8"
    ) as file:

        file.write(
            "actual_class,predicted_class,confidence\n"
        )

        for actual, predicted, probs in zip(
            y_true,
            predictions,
            probabilities
        ):

            confidence = float(
                probs[predicted]
            )

            file.write(
                f"{CLASSES[actual]},"
                f"{CLASSES[predicted]},"
                f"{confidence:.6f}\n"
            )

    # --------------------------------------------------
    # FINAL OUTPUT
    # --------------------------------------------------

    print("\n" + "=" * 60)
    print("TRAINING COMPLETED")
    print("=" * 60)

    print("Model:", args.model)
    print("Best epoch:", best_epoch)

    print(
        f"Test Accuracy: "
        f"{test_metrics['accuracy']:.4f}"
    )

    print(
        f"Test Macro Precision: "
        f"{test_metrics['precision_macro']:.4f}"
    )

    print(
        f"Test Macro Recall: "
        f"{test_metrics['recall_macro']:.4f}"
    )

    print(
        f"Test Macro Specificity: "
        f"{test_metrics['specificity_macro']:.4f}"
    )

    print(
        f"Test Macro F1: "
        f"{test_metrics['f1_macro']:.4f}"
    )

    print(
        f"Test Macro ROC-AUC: "
        f"{test_metrics['roc_auc_macro_ovr']}"
    )

    print(
        f"Training Time: "
        f"{training_seconds:.2f} seconds"
    )

    print(
        f"Inference Time: "
        f"{inference_ms:.4f} ms/image"
    )

    print(
        f"Model Size: "
        f"{model_size_mb:.2f} MB"
    )

    print("\nCheckpoint:", checkpoint_path)
    print("Reports:", report_dir)


if __name__ == "__main__":
    main()
