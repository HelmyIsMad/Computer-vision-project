"""Keyboard-driven terminal interface for Food-101 image classification."""

from __future__ import annotations

from pathlib import Path

from PIL import Image, UnidentifiedImageError
from textual import work
from textual.app import App, ComposeResult
from textual.containers import Container, Horizontal, VerticalScroll
from textual.widgets import Button, Footer, Header, Input, Label, Select, Static

from inference_app.modeling import (
    CheckpointError,
    CheckpointSummary,
    LoadedModel,
    Prediction,
    configured_model_dir,
    discover_checkpoints,
    inspect_checkpoint,
    load_model,
    predict,
)


class Food101TUI(App[None]):
    """Select a checkpoint and local image, then show ranked predictions."""

    TITLE = "Food-101 model inference"
    SUB_TITLE = "Local checkpoint classifier"

    CSS = """
    Screen {
        background: #101820;
        color: #eef4f7;
    }

    #body {
        width: 100%;
        height: 1fr;
        padding: 1 2;
    }

    .section-title {
        color: #8ed8f8;
        text-style: bold;
        margin-top: 1;
    }

    .field-label {
        color: #b9c9d2;
        margin-top: 1;
    }

    Input, Select {
        width: 100%;
    }

    #actions {
        height: auto;
        margin-top: 1;
    }

    #actions Button {
        margin-right: 1;
    }

    #metadata, #status, #results {
        border: round #365a6c;
        padding: 1 2;
        margin-top: 1;
        min-height: 3;
    }

    #status.-error {
        border: round #d75f5f;
        color: #ffb3b3;
    }

    #status.-success {
        border: round #4caf78;
        color: #b7f7ce;
    }

    #results {
        min-height: 8;
    }
    """

    BINDINGS = [
        ("p", "predict", "Predict"),
        ("r", "refresh", "Refresh checkpoints"),
        ("q", "quit", "Quit"),
    ]

    def __init__(self, model_dir: str | Path | None = None) -> None:
        super().__init__()
        self.initial_model_dir = Path(model_dir or configured_model_dir()).expanduser()
        self.summaries: dict[str, CheckpointSummary] = {}
        self._loaded_model: LoadedModel | None = None
        self._loaded_key: tuple[Path, int, str] | None = None
        self.last_results: str | None = None

    def compose(self) -> ComposeResult:
        yield Header()
        with VerticalScroll(id="body"):
            yield Label("Inference settings", classes="section-title")
            yield Label("Checkpoint directory", classes="field-label")
            yield Input(
                value=str(self.initial_model_dir),
                placeholder="Folder containing .pt or .pth files",
                id="model-directory",
            )
            yield Label("Model checkpoint", classes="field-label")
            yield Select([], prompt="No checkpoint selected", id="checkpoint")
            yield Static("Checkpoint details will appear here.", id="metadata")

            yield Label("Prediction settings", classes="section-title")
            yield Label("Food image path", classes="field-label")
            yield Input(
                placeholder=r"C:\path\to\food.jpg",
                id="image-path",
            )
            with Horizontal():
                with Container():
                    yield Label("Compute device", classes="field-label")
                    yield Select(
                        [("Auto", "auto"), ("CPU", "cpu"), ("CUDA", "cuda")],
                        value="auto",
                        allow_blank=False,
                        id="device",
                    )
                with Container():
                    yield Label("Number of predictions", classes="field-label")
                    yield Select(
                        [(str(value), value) for value in range(1, 11)],
                        value=5,
                        allow_blank=False,
                        id="top-k",
                    )

            with Horizontal(id="actions"):
                yield Button("Refresh checkpoints", id="refresh", variant="default")
                yield Button("Run prediction", id="predict", variant="primary")

            yield Static("Ready.", id="status")
            yield Label("Ranked predictions", classes="section-title")
            yield Static("No prediction has been run.", id="results")
        yield Footer()

    def on_mount(self) -> None:
        self.refresh_checkpoints()

    def _set_status(self, message: str, kind: str = "normal") -> None:
        status = self.query_one("#status", Static)
        status.remove_class("-error", "-success")
        if kind in {"error", "success"}:
            status.add_class(f"-{kind}")
        status.update(message)

    def refresh_checkpoints(self) -> None:
        directory_text = self.query_one("#model-directory", Input).value.strip()
        directory = Path(directory_text).expanduser() if directory_text else Path()
        checkpoint_select = self.query_one("#checkpoint", Select)
        summaries: dict[str, CheckpointSummary] = {}
        errors: list[str] = []

        for path in discover_checkpoints(directory):
            try:
                summary = inspect_checkpoint(path)
            except (CheckpointError, OSError, RuntimeError) as exc:
                errors.append(f"{path.name}: {exc}")
            else:
                summaries[str(path)] = summary

        self.summaries = summaries
        checkpoint_select.set_options(
            [(summary.display_name, path) for path, summary in summaries.items()]
        )

        if summaries:
            selected_path = next(iter(summaries))
            checkpoint_select.value = selected_path
            self._show_checkpoint_details(summaries[selected_path])
            message = f"Found {len(summaries)} compatible checkpoint(s) in {directory}."
            if errors:
                message += " Skipped: " + "; ".join(errors)
            self._set_status(message)
        else:
            self.query_one("#metadata", Static).update(
                "No compatible checkpoint is selected."
            )
            message = (
                f"No compatible .pt or .pth checkpoints were found in {directory}."
            )
            if errors:
                message += " Errors: " + "; ".join(errors)
            self._set_status(message, "error")

    def _show_checkpoint_details(self, summary: CheckpointSummary) -> None:
        details = [
            f"Architecture: {summary.architecture_label}",
            f"Checkpoint type: {summary.kind}",
            f"Classes: {summary.num_classes}",
        ]
        if summary.epoch is not None:
            details.append(f"Epoch: {summary.epoch}")
        if summary.validation_percent is not None:
            details.append(f"Validation accuracy: {summary.validation_percent:.2f}%")
        self.query_one("#metadata", Static).update("  •  ".join(details))

    def on_select_changed(self, event: Select.Changed) -> None:
        if event.select.id != "checkpoint":
            return
        summary = self.summaries.get(str(event.value))
        if summary is not None:
            self._show_checkpoint_details(summary)

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "refresh":
            self.refresh_checkpoints()
        elif event.button.id == "predict":
            self.action_predict()

    def action_refresh(self) -> None:
        self.refresh_checkpoints()

    def action_predict(self) -> None:
        checkpoint_value = self.query_one("#checkpoint", Select).value
        image_text = self.query_one("#image-path", Input).value.strip()
        device_value = self.query_one("#device", Select).value
        top_k_value = self.query_one("#top-k", Select).value

        if checkpoint_value is Select.BLANK or str(checkpoint_value) not in self.summaries:
            self._set_status("Select a compatible checkpoint first.", "error")
            return
        if device_value is Select.BLANK or not isinstance(top_k_value, int):
            self._set_status("Choose a compute device and prediction count.", "error")
            return
        if not image_text:
            self._set_status("Enter the path to a food image.", "error")
            return

        image_path = Path(image_text).expanduser()
        if not image_path.is_file():
            self._set_status(f"Image file not found: {image_path}", "error")
            return

        self.query_one("#predict", Button).disabled = True
        self._set_status("Loading the model and running prediction…")
        self.run_prediction(
            Path(str(checkpoint_value)),
            image_path,
            str(device_value),
            top_k_value,
        )

    @work(thread=True, exclusive=True, group="inference")
    def run_prediction(
        self,
        checkpoint_path: Path,
        image_path: Path,
        device: str,
        top_k: int,
    ) -> None:
        try:
            model_key = (
                checkpoint_path,
                checkpoint_path.stat().st_mtime_ns,
                device,
            )
            if self._loaded_model is None or self._loaded_key != model_key:
                self._loaded_model = load_model(checkpoint_path, device)
                self._loaded_key = model_key

            with Image.open(image_path) as opened:
                opened.load()
                predictions = predict(self._loaded_model, opened, top_k)
        except (
            CheckpointError,
            OSError,
            RuntimeError,
            UnidentifiedImageError,
            ValueError,
        ) as exc:
            self.call_from_thread(self._finish_error, str(exc))
            return

        self.call_from_thread(
            self._finish_success,
            predictions,
            self._loaded_model,
            image_path,
        )

    def _finish_error(self, message: str) -> None:
        self.query_one("#predict", Button).disabled = False
        self._set_status(f"Prediction failed: {message}", "error")

    def _finish_success(
        self,
        predictions: tuple[Prediction, ...],
        loaded: LoadedModel,
        image_path: Path,
    ) -> None:
        lines = []
        for rank, item in enumerate(predictions, start=1):
            bar_width = round(item.probability * 30)
            bar = "#" * bar_width + "-" * (30 - bar_width)
            lines.append(
                f"{rank:>2}. {item.label:<28} {item.probability:>7.2%}  {bar}"
            )
        self.last_results = "\n".join(lines)
        self.query_one("#results", Static).update(self.last_results)
        self.query_one("#results", Static).scroll_visible(animate=False)
        self.query_one("#predict", Button).disabled = False
        self._set_status(
            f"Classified {image_path.name} on {loaded.device.type.upper()} with "
            f"{loaded.summary.architecture_label}.",
            "success",
        )


def main() -> None:
    app = Food101TUI()
    app.run()
    if app.last_results:
        print(app.last_results)


if __name__ == "__main__":
    main()
