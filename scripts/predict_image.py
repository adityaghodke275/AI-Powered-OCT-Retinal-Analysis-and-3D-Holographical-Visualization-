
import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import cv2
import torch
import torch.nn.functional as F
import numpy as np

from src.classification.model import build_model, get_device
from src.classification.data import CLASSES


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT_PATH = (
    PROJECT_ROOT / "outputs" / "models" / "resnet50" / "best_model.pth"
)


def preprocess_image(image_path, image_size=224):
    image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)

    if image is None:
        raise ValueError(f"Could not read image: {image_path}")

    original = image.copy()

    image = cv2.resize(
        image,
        (image_size, image_size),
        interpolation=cv2.INTER_AREA
    )

    image = image.astype(np.float32) / 255.0
    image = (image - 0.5) / 0.5

    tensor = torch.from_numpy(image).unsqueeze(0).unsqueeze(0)

    return tensor, original


def load_classifier(device):
    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {CHECKPOINT_PATH}"
        )

    model = build_model(
        model_name="resnet50",
        pretrained=False,
        num_classes=4,
        in_channels=1
    )

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=device,
        weights_only=False
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    return model, checkpoint


def predict(image_path):
    device = get_device()

    model, checkpoint = load_classifier(device)

    image_tensor, original = preprocess_image(image_path)
    image_tensor = image_tensor.to(device)

    with torch.inference_mode():
        logits = model(image_tensor)
        probabilities = F.softmax(logits, dim=1)[0]

    probabilities = probabilities.cpu().numpy()

    predicted_index = int(np.argmax(probabilities))
    predicted_class = CLASSES[predicted_index]
    confidence = float(probabilities[predicted_index]) * 100

    print("\n" + "=" * 45)
    print("       OCT RETINAL DISEASE CLASSIFICATION")
    print("=" * 45)

    print(f"\nImage: {Path(image_path).name}")
    print(f"Original dimensions: {original.shape}")
    print(f"Model: ResNet50")
    print(f"Checkpoint best epoch: {checkpoint.get('best_epoch', 'Unknown')}")

    print("\nCLASS PROBABILITIES")
    print("-" * 45)

    for name, probability in zip(CLASSES, probabilities):
        print(f"{name:<12}: {probability * 100:7.3f}%")

    print("\nPREDICTION")
    print("-" * 45)
    print(f"Predicted class : {predicted_class}")
    print(f"Confidence      : {confidence:.2f}%")
    print("=" * 45)

    return predicted_class, probabilities


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Predict retinal disease from an OCT image."
    )

    parser.add_argument(
        "--image",
        type=str,
        required=True,
        help="Path to an OCT image"
    )

    args = parser.parse_args()

    image_path = Path(args.image)

    if not image_path.exists():
        raise FileNotFoundError(image_path)

    predict(image_path)
