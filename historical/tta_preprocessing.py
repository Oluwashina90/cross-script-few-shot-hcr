"""Deterministic preprocessing for isolated handwritten characters."""

from PIL import Image, ImageOps
import numpy as np


def canonical_image(
    image,
    size=64,
    margin_ratio=0.0625,
    foreground="dark_on_light",
):
    """Return grayscale image with dark ink on white background."""

    if size not in (32, 64):
        raise ValueError("size must be 32 or 64")

    if not (0 <= margin_ratio < 0.5):
        raise ValueError("invalid margin ratio")

    if foreground not in ("dark_on_light", "light_on_dark"):
        raise ValueError("explicit foreground polarity required")

    im = ImageOps.exif_transpose(image).convert("L")

    if foreground == "light_on_dark":
        im = ImageOps.invert(im)

    margin = round(size * margin_ratio)
    available = size - 2 * margin

    if available <= 0:
        raise ValueError("invalid available image area")

    im = ImageOps.contain(
        im,
        (available, available),
        method=Image.Resampling.LANCZOS,
    )

    canvas = Image.new("L", (size, size), 255)

    x = (size - im.width) // 2
    y = (size - im.height) // 2

    canvas.paste(im, (x, y))

    return canvas


def to_model_tensor(image, channels=1, model_size=None):
    """Convert grayscale PIL image to float32 torch tensor."""

    import torch

    if channels not in (1, 3):
        raise ValueError("channels must be 1 or 3")

    im = image.convert("L")

    if model_size is not None:
        if not isinstance(model_size, int) or model_size <= 0:
            raise ValueError("model_size must be a positive integer")

        im = im.resize(
            (model_size, model_size),
            Image.Resampling.BILINEAR,
        )

    array = np.asarray(im, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(array).unsqueeze(0)

    if channels == 3:
        tensor = tensor.repeat(3, 1, 1)

    return tensor
