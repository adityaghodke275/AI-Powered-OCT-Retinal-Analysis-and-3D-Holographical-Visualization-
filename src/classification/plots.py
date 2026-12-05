from pathlib import Path
import json, csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, roc_curve, precision_recall_curve, average_precision_score

NAMES = ["CNV", "DME", "DRUSEN", "NORMAL"]

def save_training_plots(history, out_dir):
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    epochs = range(1, len(history["train_loss"]) + 1)
    specs = [
        ("train_loss", "val_loss", "Loss", "Training and Validation Loss", "loss_curve.png"),
        ("train_accuracy", "val_accuracy", "Accuracy", "Training and Validation Accuracy", "accuracy_curve.png"),
        ("train_f1", "val_f1", "Macro F1", "Training and Validation Macro F1", "macro_f1_curve.png"),
    ]
    for a, b, ylabel, title, filename in specs:
        plt.figure(figsize=(8, 5))
        plt.plot(epochs, history[a], label="Train")
        plt.plot(epochs, history[b], label="Validation")
        plt.xlabel("Epoch"); plt.ylabel(ylabel); plt.title(title)
        plt.grid(alpha=.25); plt.legend(); plt.tight_layout()
        plt.savefig(out / filename, dpi=180); plt.close()

def save_validation_plots(y, probs, report, out_dir):
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    pred = probs.argmax(1)
    cm = confusion_matrix(y, pred, labels=np.arange(4))
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm); fig.colorbar(im, ax=ax)
    ax.set(xticks=range(4), yticks=range(4), xticklabels=NAMES, yticklabels=NAMES,
           xlabel="Predicted", ylabel="Actual", title="Validation Confusion Matrix")
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    for i in range(4):
        for j in range(4): ax.text(j, i, str(cm[i, j]), ha="center", va="center")
    fig.tight_layout(); fig.savefig(out / "confusion_matrix.png", dpi=180); plt.close(fig)

    onehot = np.eye(4)[y]
    plt.figure(figsize=(8, 6))
    for i, name in enumerate(NAMES):
        fpr, tpr, _ = roc_curve(onehot[:, i], probs[:, i])
        plt.plot(fpr, tpr, label=f"{name} AUC={np.trapezoid(tpr, fpr):.3f}")
    plt.plot([0, 1], [0, 1], "--"); plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate"); plt.title("One-vs-Rest ROC Curves")
    plt.legend(); plt.grid(alpha=.25); plt.tight_layout()
    plt.savefig(out / "roc_curves.png", dpi=180); plt.close()

    plt.figure(figsize=(8, 6))
    for i, name in enumerate(NAMES):
        precision, recall, _ = precision_recall_curve(onehot[:, i], probs[:, i])
        ap = average_precision_score(onehot[:, i], probs[:, i])
        plt.plot(recall, precision, label=f"{name} AP={ap:.3f}")
    plt.xlabel("Recall"); plt.ylabel("Precision"); plt.title("Precision-Recall Curves")
    plt.legend(); plt.grid(alpha=.25); plt.tight_layout()
    plt.savefig(out / "precision_recall_curves.png", dpi=180); plt.close()

    cr = report["classification_report"]
    with open(out / "classification_report.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["Class", "Precision", "Recall", "F1", "Support"])
        for name in NAMES:
            d = cr[name]; w.writerow([name, d["precision"], d["recall"], d["f1-score"], d["support"]])
    clean = {k:v for k,v in report.items() if k != "classification_report"}
    (out / "metrics.json").write_text(json.dumps(clean, indent=2), encoding="utf-8")


def save_comparison(reports_dir, output_dir):

    reports_dir = Path(reports_dir)
    output_dir = Path(output_dir)

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    rows = []

    # Read final TEST metrics, not old validation metrics.
    for model_dir in reports_dir.iterdir():

        if not model_dir.is_dir():
            continue

        metrics_path = model_dir / "test_metrics.json"

        if not metrics_path.exists():
            print(
                f"Skipping {model_dir.name}: "
                "test_metrics.json not found."
            )
            continue

        with open(
            metrics_path,
            "r",
            encoding="utf-8"
        ) as file:

            data = json.load(file)

        data["model"] = model_dir.name
        rows.append(data)

    if not rows:
        print("No completed test evaluations found.")
        return

    # Sort by test Macro F1.
    rows.sort(
        key=lambda x: x.get("f1_macro", 0),
        reverse=True
    )

    fields = [
        "model",
        "accuracy",
        "precision_macro",
        "recall_macro",
        "specificity_macro",
        "f1_macro",
        "roc_auc_macro_ovr",
        "training_seconds",
        "inference_ms_per_image",
        "model_size_mb",
        "best_epoch"
    ]

    # Save comparison table.
    with open(
        output_dir / "model_comparison.csv",
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fields,
            extrasaction="ignore"
        )

        writer.writeheader()
        writer.writerows(rows)

    # Generate comparison charts.
    chart_specs = [
        (
            "accuracy",
            "Test Accuracy by Model",
            "test_accuracy_comparison.png"
        ),
        (
            "precision_macro",
            "Test Macro Precision by Model",
            "test_precision_comparison.png"
        ),
        (
            "recall_macro",
            "Test Macro Recall by Model",
            "test_recall_comparison.png"
        ),
        (
            "specificity_macro",
            "Test Macro Specificity by Model",
            "test_specificity_comparison.png"
        ),
        (
            "f1_macro",
            "Test Macro F1 by Model",
            "test_macro_f1_comparison.png"
        ),
        (
            "roc_auc_macro_ovr",
            "Test Macro ROC-AUC by Model",
            "test_roc_auc_comparison.png"
        ),
        (
            "inference_ms_per_image",
            "Inference Time by Model",
            "inference_comparison.png"
        ),
        (
            "model_size_mb",
            "Model Size by Architecture",
            "model_size_comparison.png"
        )
    ]

    for metric, title, filename in chart_specs:

        plt.figure(figsize=(10, 5))

        names = [
            row["model"] for row in rows
        ]

        values = [
            row.get(metric)
            for row in rows
        ]

        # Avoid silently replacing missing values with zero.
        valid = [
            (name, value)
            for name, value in zip(names, values)
            if value is not None
        ]

        if not valid:
            plt.close()
            continue

        plot_names, plot_values = zip(*valid)

        plt.bar(
            plot_names,
            plot_values
        )

        plt.xticks(
            rotation=25,
            ha="right"
        )

        plt.ylabel(metric)
        plt.title(title)
        plt.grid(
            axis="y",
            alpha=0.25
        )

        plt.tight_layout()

        plt.savefig(
            output_dir / filename,
            dpi=300
        )

        plt.close()

    # Save a readable JSON comparison.
    with open(
        output_dir / "model_comparison.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            rows,
            file,
            indent=4
        )

    print("\nMODEL COMPARISON GENERATED")

    for row in rows:

        print(
            f"{row['model']}: "
            f"Test Macro F1 = "
            f"{row.get('f1_macro', 0):.4f}"
        )

    print("\nComparison files saved to:", output_dir)
