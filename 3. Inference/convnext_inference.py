"""Run the ConvNeXt-Small Food-101 model on images.

Usage (from the project root, with the venv activated):
    python inference_app\\convnext_inference.py                 # all images in Images\\
    python inference_app\\convnext_inference.py Images\\pizza1.jpg  # one image
"""

import argparse
from pathlib import Path

import torch
from PIL import Image, ImageOps
from torch import nn
from torchvision import models, transforms

APP_DIR = Path(__file__).resolve().parent
PROJECT_DIR = APP_DIR.parent
CHECKPOINT_PATH = APP_DIR / "models" / "food101_convnext_small_best.pt"
IMAGE_DIR = PROJECT_DIR / "Images"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
TOP_K = 5

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def load_model(device: torch.device):
    """Load the ConvNeXt-Small checkpoint; return (model, classes, transform)."""
    checkpoint = torch.load(CHECKPOINT_PATH, map_location="cpu", weights_only=True)
    state = {
        str(key).removeprefix("module."): value
        for key, value in checkpoint.get("model_state_dict", checkpoint).items()
        if isinstance(value, torch.Tensor)
    }
    classes = checkpoint.get("classes")
    if not isinstance(classes, (list, tuple)) or not classes:
        raise ValueError("checkpoint does not contain a classes list")

    model = models.convnext_small(weights=None)
    model.classifier[2] = nn.Linear(model.classifier[2].in_features, len(classes))
    model.load_state_dict(state, strict=True)
    model.to(device).eval()

    image_size = int(checkpoint.get("image_size", 224))
    transform = transforms.Compose(
        [
            transforms.Resize((image_size, image_size), antialias=True),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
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

    print(f"Model: {CHECKPOINT_PATH.name} (ConvNeXt-Small) on {device}")
    for image_path in images:
        print(f"{image_path.name}")
        try:
            predict(model, classes, transform, device, image_path)
        except Exception as exc:
            print(f"  ERROR: {exc}")

    print("\nDone.")


if __name__ == "__main__":
    main()
