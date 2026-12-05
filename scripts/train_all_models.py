
import sys
import argparse
import subprocess
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.classification.plots import save_comparison


# Only the three architectures selected for this experiment.
MODELS = [
    "resnet50",
    "mobilenet_v3_large",
    "efficientnet_b0"
]


def main():

    parser = argparse.ArgumentParser(
        description="Train and compare three OCT classification models"
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=50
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

    if args.epochs < 1:
        parser.error("--epochs must be at least 1")

    if args.batch_size < 1:
        parser.error("--batch-size must be at least 1")

    if args.image_size < 32:
        parser.error("--image-size must be at least 32")

    if args.workers < 0:
        parser.error("--workers cannot be negative")

    if args.lr <= 0:
        parser.error("--lr must be positive")

    failed_models = []
    successful_models = []

    print("=" * 65)
    print("OCT RETINAL AI - MODEL COMPARISON EXPERIMENT")
    print("=" * 65)

    print("Dataset:", PROJECT_ROOT / "data" / "balanced_dataset")
    print("Models:", MODELS)
    print("Epochs:", args.epochs)
    print("Batch size:", args.batch_size)
    print("Image size:", args.image_size)
    print("Learning rate:", args.lr)
    print("Patience:", args.patience)
    print("Random seed:", args.seed)
    print("Pretrained weights:", not args.no_pretrained)

    for model_name in MODELS:

        print("\n" + "=" * 65)
        print("STARTING MODEL:", model_name.upper())
        print("=" * 65, flush=True)

        command = [
            sys.executable,
            str(PROJECT_ROOT / "scripts" / "train_model.py"),

            "--model", model_name,

            "--dataset-root",
            str(PROJECT_ROOT / "data" / "balanced_dataset"),

            "--epochs", str(args.epochs),

            "--batch-size", str(args.batch_size),

            "--image-size", str(args.image_size),

            "--workers", str(args.workers),

            "--lr", str(args.lr),

            "--patience", str(args.patience),

            "--seed", str(args.seed)
        ]

        if args.no_pretrained:
            command.append("--no-pretrained")

        try:

            result = subprocess.run(
                command,
                cwd=PROJECT_ROOT,
                check=False
            )

            if result.returncode == 0:

                successful_models.append(model_name)

                print(
                    f"\n{model_name} completed successfully."
                )

            else:

                failed_models.append(model_name)

                print(
                    f"\n{model_name} failed "
                    f"with exit code {result.returncode}."
                )

        except KeyboardInterrupt:

            print("\nTraining interrupted by user.")

            raise

    print("\n" + "=" * 65)
    print("TRAINING SUMMARY")
    print("=" * 65)

    print("Successful models:", successful_models)
    print("Failed models:", failed_models)

    # Generate comparison only when all three models completed.
    if len(successful_models) == len(MODELS):

        print("\nGenerating final test-set comparison...")

        save_comparison(
            PROJECT_ROOT / "outputs" / "reports",
            PROJECT_ROOT / "outputs" / "comparison"
        )

        print("\nAll models trained and comparison generated.")

    else:

        print(
            "\nComparison not generated because "
            "one or more models failed."
        )

        print(
            "Fix the failed model and complete its training "
            "before generating the final comparison."
        )


if __name__ == "__main__":
    main()
