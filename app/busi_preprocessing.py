"""Pillow-only BUSI validation preprocessing shared by inference and UI preview."""
from __future__ import annotations

from PIL import Image, ImageFilter


def prepare_busi_image(image: Image.Image, mask: Image.Image | None = None, size: int = 224):
    """Return (RGB source with optional mask overlay, model-input grayscale crop, cropped)."""
    rgb_source = image.convert("RGB")
    grayscale = image.convert("L").filter(ImageFilter.MedianFilter(size=3))
    cleaned_mask = None
    crop_box = None
    if mask is not None:
        cleaned_mask = mask.convert("L")
        if cleaned_mask.size != grayscale.size:
            cleaned_mask = cleaned_mask.resize(grayscale.size, Image.Resampling.NEAREST)
        cleaned_mask = cleaned_mask.filter(ImageFilter.MinFilter(size=3)).filter(ImageFilter.MaxFilter(size=3))
        bbox = cleaned_mask.getbbox()
        if bbox:
            left, top, right, bottom = bbox
            margin_y = max(1, int((bottom - top) * 0.05))
            margin_x = max(1, int((right - left) * 0.05))
            crop_box = (
                max(0, left - margin_x),
                max(0, top - margin_y),
                min(grayscale.width, right + margin_x),
                min(grayscale.height, bottom + margin_y),
            )
            grayscale = grayscale.crop(crop_box)

    source_view = rgb_source
    if cleaned_mask is not None:
        alpha = cleaned_mask.point(lambda value: 112 if value > 0 else 0)
        overlay = Image.new("RGBA", rgb_source.size, (244, 91, 96, 0))
        overlay.putalpha(alpha)
        source_view = Image.alpha_composite(rgb_source.convert("RGBA"), overlay).convert("RGB")
    model_input = grayscale.resize((size, size), Image.Resampling.BILINEAR)
    return source_view, model_input, crop_box is not None
