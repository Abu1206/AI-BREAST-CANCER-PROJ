from __future__ import annotations

import os
import importlib
from pathlib import Path
from dataclasses import dataclass
from typing import Callable

from PIL import Image

APP_ROOT = Path(__file__).resolve().parents[1]
MMFM_BUSI_CHECKPOINT = APP_ROOT / "artifacts" / "busi_resnet18_fold1.pth"
REFERENCE_CHECKPOINT = APP_ROOT / "artifacts" / "breast_cnn.pt"
_USE_MMFM_DEFAULT = MMFM_BUSI_CHECKPOINT.is_file() and not os.environ.get("BREAST_MODEL_PATH")
_DEFAULT_MODEL_PATH = MMFM_BUSI_CHECKPOINT if _USE_MMFM_DEFAULT else REFERENCE_CHECKPOINT
_DEFAULT_FACTORY = "app.mmfm_busi:MMFMBusiClassifier" if _USE_MMFM_DEFAULT else "app.model:BreastImageClassifier"
_DEFAULT_PREPROCESSOR = "app.mmfm_busi:preprocess_busi" if _USE_MMFM_DEFAULT else "app.model:image_to_tensor"
MODEL_PROFILE = "MMFM BUSI ultrasound checkpoint" if _USE_MMFM_DEFAULT else "Configured PyTorch model"

MODEL_PATH = Path(os.environ.get("BREAST_MODEL_PATH", _DEFAULT_MODEL_PATH)).expanduser()
MODEL_FACTORY = os.environ.get("BREAST_MODEL_FACTORY", _DEFAULT_FACTORY)
PREPROCESSOR = os.environ.get("BREAST_PREPROCESSOR", _DEFAULT_PREPROCESSOR)
CLASS_NAMES = tuple(name.strip() for name in os.environ.get("BREAST_MODEL_CLASSES", "benign,malignant").split(",") if name.strip())
IMAGE_SIZE_SETTING = os.environ.get("BREAST_IMAGE_SIZE", "224")
PREPROCESSOR_ACCEPTS_MASK = os.environ.get(
    "BREAST_PREPROCESSOR_ACCEPTS_MASK",
    "1" if PREPROCESSOR == "app.mmfm_busi:preprocess_busi" else "0",
) == "1"


class ModelUnavailable(RuntimeError):
    pass


@dataclass
class LoadedModel:
    module: object
    classes: tuple[str, ...]
    preprocess: Callable
    accepts_mask: bool


def _resolve_symbol(specification: str):
    try:
        module_name, symbol_name = specification.split(":", 1)
        return getattr(importlib.import_module(module_name), symbol_name)
    except (ValueError, ImportError, AttributeError) as exc:
        raise ModelUnavailable(f"Cannot resolve configured model component '{specification}': {exc}") from exc


def _configured_preprocessor():
    preprocessor = _resolve_symbol(PREPROCESSOR)
    if PREPROCESSOR == "app.model:image_to_tensor":
        from app.model import image_to_tensor

        preprocessor = lambda image: image_to_tensor(image, size=_image_size())
    return preprocessor


def _image_size() -> int:
    try:
        size = int(IMAGE_SIZE_SETTING)
    except ValueError as exc:
        raise ModelUnavailable("BREAST_IMAGE_SIZE must be a positive integer") from exc
    if size < 1:
        raise ModelUnavailable("BREAST_IMAGE_SIZE must be a positive integer")
    return size


def load_model(path: Path = MODEL_PATH):
    """Load TorchScript or configured PyTorch weights; never train during UI startup."""
    if not path.is_file():
        raise ModelUnavailable(f"No trained model found at {path}")
    try:
        import torch
        module = None
        classes = CLASS_NAMES
        try:
            module = torch.jit.load(str(path), map_location="cpu")
        except Exception:
            factory = _resolve_symbol(MODEL_FACTORY)
            module = factory()
            checkpoint = torch.load(path, map_location="cpu", weights_only=True)
            if isinstance(checkpoint, dict):
                classes = tuple(checkpoint.get("classes", classes))
                weights = checkpoint.get("model_state_dict", checkpoint.get("state_dict", checkpoint))
            else:
                weights = checkpoint
            module.load_state_dict(weights, strict=True)
        if not classes:
            raise ModelUnavailable("At least one class name must be configured")
        _image_size()
        module.to("cpu").eval()
        return LoadedModel(module, classes, _configured_preprocessor(), PREPROCESSOR_ACCEPTS_MASK)
    except Exception as exc:
        if isinstance(exc, ModelUnavailable):
            raise
        raise ModelUnavailable(f"Could not load model: {exc}") from exc


def predict(model, image_path: str | Path, mask_path: str | Path | None = None) -> tuple[str, float]:
    """Run one CPU prediction and return its configured class name and score."""
    import torch

    bundle = model if isinstance(model, LoadedModel) else LoadedModel(model, CLASS_NAMES, _configured_preprocessor(), PREPROCESSOR_ACCEPTS_MASK)
    with Image.open(image_path) as source:
        image = source.convert("RGB")
    if mask_path and not bundle.accepts_mask:
        raise ModelUnavailable("The configured model preprocessor does not accept lesion masks")
    if mask_path:
        with Image.open(mask_path) as source_mask:
            tensor = bundle.preprocess(image, source_mask.copy())
    elif bundle.accepts_mask:
        tensor = bundle.preprocess(image, None)
    else:
        tensor = bundle.preprocess(image)
    if not isinstance(tensor, torch.Tensor):
        tensor = torch.as_tensor(tensor)
    if tensor.ndim == 3:
        tensor = tensor.unsqueeze(0)
    with torch.inference_mode():
        logits = bundle.module(tensor)
        if isinstance(logits, (tuple, list)):
            logits = logits[0]
        if isinstance(logits, dict):
            logits = logits.get("logits")
        if not isinstance(logits, torch.Tensor) or logits.ndim != 2 or logits.shape[0] != 1:
            raise ModelUnavailable("Model must return a [batch, classes] logits tensor")
        if logits.shape[1] != len(bundle.classes):
            raise ModelUnavailable(f"Model returned {logits.shape[1]} outputs for {len(bundle.classes)} configured classes")
        probability = torch.softmax(logits, dim=1)[0]
    index = int(probability.argmax().item())
    return bundle.classes[index], float(probability[index].item())
