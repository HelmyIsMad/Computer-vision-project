"""Run the custom FoodCNN Food-101 model on images.

Usage (from the project root, with the venv activated):
    python inference_app\\cnn_inference.py                 # all images in Images\\
    python inference_app\\cnn_inference.py Images\\pizza1.jpg  # one image
"""

import argparse
from pathlib import Path

import torch
from PIL import Image, ImageOps
from torch import nn
from torchvision import transforms

APP_DIR = Path(__file__).resolve().parent
PROJECT_DIR = APP_DIR.parent
CHECKPOINT_PATH = APP_DIR / "models" / "food101_cnn_best.pt"
IMAGE_DIR = PROJECT_DIR / "Images"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
TOP_K = 5

FOOD101_MEAN = (0.545222, 0.443671, 0.343623)
FOOD101_STD = (0.269515, 0.271854, 0.276532)


class FoodCNN(nn.Module):
    """Custom CNN architecture used by the training notebooks."""

    def __init__(self, num_classes: int) -> None:
        super().__init__()
        layers: list[nn.Module] = [
            nn.Conv2d(3, 32, kernel_size=5, stride=2, padding=2, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        ]
        in_channels = 32
        for out_channels in (32, 64, 128, 256):
            layers.extend(
                [
                    nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
                    nn.BatchNorm2d(out_channels),
                    nn.ReLU(inplace=True),
                    nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
                    nn.BatchNorm2d(out_channels),
                    nn.ReLU(inplace=True),
                    nn.MaxPool2d(2),
                ]
            )
            in_channels = out_channels

        self.features = nn.Sequential(*layers, nn.AdaptiveAvgPool2d(1))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=0.3),
            nn.Linear(in_channels, num_classes),
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(images))


def load_model(device: torch.device):
    """Load the FoodCNN checkpoint; return (model, classes, transform)."""
    checkpoint = torch.load(CHECKPOINT_PATH, map_location="cpu", weights_only=True)
    state = {
        str(key).removeprefix("module."): value
        for key, value in checkpoint.get("model_state_dict", checkpoint).items()
        if isinstance(value, torch.Tensor)
    }
    classes = checkpoint.get("classes")
    if not isinstance(classes, (list, tuple)) or not classes:
        raise ValueError("checkpoint does not contain a classes list")

    model = FoodCNN(len(classes))
    model.load_state_dict(state, strict=True)
    model.to(device).eval()

    image_size = int(checkpoint.get("image_size", 224))
    mean = tuple(checkpoint.get("mean", FOOD101_MEAN))
    std = tuple(checkpoint.get("std", FOOD101_STD))
    transform = transforms.Compose(
        [
            transforms.Resize((image_size, image_size), antialias=True),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )
    return model, list(classes), transform


def predict(model, classes, transform, device, image_path: Path) -> None:
    with Image.open(image_path) as image:
        prepared = ImageOps.exif_transpose(image).convert("RGB")
    inputs = transform(prepared).unsqueeze(0).to(device)
    with torch.inference_mode():
        probabilities = model(inputs).softmax(dim=1)[0]
    scores, indices = probabilities.topk(min(TOP_K, len(classes)))
    for rank, (score, index) in enumerate(zip(scores.tolist(), indices.tolist()), 1):
        label = classes[index].replace("_", " ").title()
        print(f"  {rank}. {label:<28} {score:>7.2%}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "image",
        nargs="?",
        help="path to a single image (default: all images in the Images folder)",
    )
    args = parser.parse_args()

    if args.image:
        image_path = Path(args.image).expanduser()
        if not image_path.is_file():
            parser.error(f"image file not found: {image_path}")
        images = [image_path]
    else:
        images = (
            sorted(
                p
                for p in IMAGE_DIR.iterdir()
                if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
            )
            if IMAGE_DIR.is_dir()
            else []
        )
        if not images:
            print(f"No images found in {IMAGE_DIR}")
            return

    if not CHECKPOINT_PATH.is_file():
        print(f"Model checkpoint not found: {CHECKPOINT_PATH}")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    try:
        model, classes, transform = load_model(device)
    except Exception as exc:
        print(f"ERROR loading {CHECKPOINT_PATH.name}: {exc}")
        return

    print(f"Model: {CHECKPOINT_PATH.name} (FoodCNN) on {device}")
    for image_path in images:
        print(f"{image_path.name}")
        try:
            predict(model, classes, transform, device, image_path)
        except Exception as exc:
            print(f"  ERROR: {exc}")

    print("\nDone.")


if __name__ == "__main__":
    main()
