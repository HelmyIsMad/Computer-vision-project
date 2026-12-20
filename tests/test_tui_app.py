from __future__ import annotations

import asyncio
from pathlib import Path

import torch
from PIL import Image
from textual.widgets import Input, Select, Static

from inference_app.modeling import FoodCNN
from inference_app.tui_app import Food101TUI


def create_test_checkpoint(directory: Path) -> Path:
    classes = ["apple_pie", "pizza", "sushi"]
    checkpoint_path = directory / "test_foodcnn.pt"
    torch.save(
        {
            "model_state_dict": FoodCNN(len(classes)).state_dict(),
            "classes": classes,
            "image_size": 64,
            "mean": [0.5, 0.5, 0.5],
            "std": [0.25, 0.25, 0.25],
            "epoch": 1,
            "val_top1": 0.5,
        },
        checkpoint_path,
    )
    return checkpoint_path


def test_tui_discovers_checkpoint_and_runs_prediction(tmp_path: Path) -> None:
    checkpoint_path = create_test_checkpoint(tmp_path)
    image_path = tmp_path / "food.png"
    Image.new("RGB", (80, 60), "orange").save(image_path)

    async def run_test() -> None:
        app = Food101TUI(model_dir=tmp_path)
        async with app.run_test(size=(120, 45)) as pilot:
            checkpoint = app.query_one("#checkpoint", Select)
            assert str(checkpoint.value) == str(checkpoint_path)
            assert "FoodCNN" in str(app.query_one("#metadata", Static).render())

            app.query_one("#image-path", Input).value = str(image_path)
            await pilot.click("#predict")
            for _ in range(100):
                await pilot.pause(0.05)
                status = str(app.query_one("#status", Static).render())
                if "Classified food.png" in status:
                    break
            else:
                raise AssertionError("Prediction did not finish")

            results = str(app.query_one("#results", Static).render())
            assert any(label in results for label in ("Apple Pie", "Pizza", "Sushi"))
            assert "CPU" in status

    asyncio.run(run_test())


def test_tui_reports_missing_image(tmp_path: Path) -> None:
    create_test_checkpoint(tmp_path)

    async def run_test() -> None:
        app = Food101TUI(model_dir=tmp_path)
        async with app.run_test(size=(120, 45)) as pilot:
            app.query_one("#image-path", Input).value = str(tmp_path / "missing.png")
            await pilot.click("#predict")
            await pilot.pause()
            status = str(app.query_one("#status", Static).render())
            assert "Image file not found" in status

    asyncio.run(run_test())
