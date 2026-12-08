"""Lab 2 extension: MedNIST classifier refactored into four operators.

Loader -> Inference -> ConfidenceCheck -> ResultWriter

    LoadImageOperator      out: image (ndarray, HxW uint8), filename (str)
    InferenceOperator      in:  image, filename   out: result (dict: prediction, confidence, ...)
    ConfidenceCheckOperator in: result            out: result (dict + review_required)
    ResultWriterOperator   in:  result            writes output.json
"""

import json
import logging
import os
import time
from pathlib import Path

import numpy as np
import torch

from monai.deploy.conditions import CountCondition
from monai.deploy.core import AppContext, Application, Fragment, Operator, OperatorSpec
from monai.transforms import Compose, EnsureChannelFirst, EnsureType, ScaleIntensity

MEDNIST_CLASSES = ["AbdomenCT", "BreastMRI", "CXR", "ChestCT", "Hand", "HeadCT"]
MODEL_VERSION = "1.0"


class LoadImageOperator(Operator):
    """Read one JPEG file (or the first file of a folder) as a greyscale ndarray."""

    def __init__(self, fragment: Fragment, *args, input_path: Path, **kwargs):
        self.input_path = Path(input_path)
        super().__init__(fragment, *args, **kwargs)

    def setup(self, spec: OperatorSpec):
        spec.output("image")
        spec.output("filename")

    def compute(self, op_input, op_output, context):
        from PIL import Image as PILImage

        path = self.input_path
        if path.is_dir():
            files = sorted(p for p in path.glob("*.*") if p.is_file())
            if not files:
                raise FileNotFoundError(f"No image file found in {path}")
            path = files[0]
        if not path.exists():
            raise FileNotFoundError(f"Input image not found: {path}")

        image = np.asarray(PILImage.open(path).convert("L"))
        logging.info(f"Loaded {path.name}, shape={image.shape}, dtype={image.dtype}")
        op_output.emit(image, "image")
        op_output.emit(path.name, "filename")


class InferenceOperator(Operator):
    """Preprocess (same contract as training), run TorchScript model, compute softmax confidence."""

    def __init__(self, fragment: Fragment, *args, app_context: AppContext, model_path: Path, **kwargs):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if app_context.models:  # inside a MAP, models are loaded by the SDK from --models
            self.model = app_context.models.get("")
        else:  # local run: load from HOLOSCAN_MODEL_PATH / -m
            self.model = torch.jit.load(str(model_path), map_location=self.device)
        self.model.eval()
        self.transform = Compose([EnsureChannelFirst(channel_dim="no_channel"), ScaleIntensity(), EnsureType()])
        super().__init__(fragment, *args, **kwargs)

    def setup(self, spec: OperatorSpec):
        spec.input("image")
        spec.input("filename")
        spec.output("result")

    def compute(self, op_input, op_output, context):
        image = op_input.receive("image")
        filename = op_input.receive("filename")
        if image.ndim != 2:
            raise ValueError(f"Expected a 2D greyscale image, got shape {image.shape}")

        x = self.transform(image)[None].float().to(self.device)  # (1, 1, H, W)
        start = time.perf_counter()
        with torch.inference_mode():
            probs = torch.softmax(self.model(x), dim=1)[0].cpu()
        elapsed_ms = (time.perf_counter() - start) * 1000

        conf, idx = probs.max(dim=0)
        result = {
            "image": filename,
            "prediction": MEDNIST_CLASSES[int(idx)],
            "confidence": round(float(conf), 4),
            "probabilities": {c: round(float(p), 4) for c, p in zip(MEDNIST_CLASSES, probs)},
            "model_version": MODEL_VERSION,
            "device": str(self.device),
            "inference_time_ms": round(elapsed_ms, 1),
        }
        op_output.emit(result, "result")


class ConfidenceCheckOperator(Operator):
    """Flag low-confidence predictions for human review."""

    def __init__(self, fragment: Fragment, *args, threshold: float = 0.8, **kwargs):
        self.threshold = threshold
        super().__init__(fragment, *args, **kwargs)

    def setup(self, spec: OperatorSpec):
        spec.input("result")
        spec.output("result")

    def compute(self, op_input, op_output, context):
        result = dict(op_input.receive("result"))
        result["review_threshold"] = self.threshold
        result["review_required"] = result["confidence"] < self.threshold
        op_output.emit(result, "result")


class ResultWriterOperator(Operator):
    """Write the result as machine-readable JSON."""

    def __init__(self, fragment: Fragment, *args, output_folder: Path, **kwargs):
        self.output_folder = Path(output_folder)
        super().__init__(fragment, *args, **kwargs)

    def setup(self, spec: OperatorSpec):
        spec.input("result")

    def compute(self, op_input, op_output, context):
        result = op_input.receive("result")
        self.output_folder.mkdir(parents=True, exist_ok=True)
        out = self.output_folder / "output.json"
        out.write_text(json.dumps(result, indent=2, ensure_ascii=False))
        print(json.dumps(result, indent=2, ensure_ascii=False))
        logging.info(f"Result written to {out}")


class App(Application):
    """MedNIST classifier, four-operator version."""

    name = "mednist_4ops_app"
    version = MODEL_VERSION

    def compose(self):
        app_context: AppContext = Application.init_app_context(self.argv)

        loader = LoadImageOperator(self, CountCondition(self, 1), input_path=app_context.input_path, name="loader")
        infer = InferenceOperator(
            self, app_context=app_context, model_path=Path(app_context.model_path), name="inference"
        )
        threshold = float(os.environ.get("REVIEW_THRESHOLD", "0.8"))  # override to test the review path
        check = ConfidenceCheckOperator(self, threshold=threshold, name="confidence_check")
        writer = ResultWriterOperator(self, output_folder=Path(app_context.output_path), name="result_writer")

        self.add_flow(loader, infer, {("image", "image"), ("filename", "filename")})
        self.add_flow(infer, check, {("result", "result")})
        self.add_flow(check, writer, {("result", "result")})


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    App().run()
