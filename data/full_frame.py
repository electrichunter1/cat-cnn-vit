"""Fit the entire RGB photograph inside a fixed canvas without cropping."""
from PIL import Image, ImageOps

MODE = "letterbox"
FILL_RGB = (124, 116, 104)  # Rounded ImageNet normalization mean in uint8 RGB.


def letterbox_geometry(width, height, size=128):
    if any(type(value) is not int or value <= 0 for value in (width, height, size)):
        raise ValueError("Image dimensions and canvas size must be positive integers")
    scale = min(size / width, size / height)
    new_width = max(1, min(size, round(width * scale)))
    new_height = max(1, min(size, round(height * scale)))
    left, top = (size - new_width) // 2, (size - new_height) // 2
    return {"source_width": width, "source_height": height,
            "resized_width": new_width, "resized_height": new_height,
            "left": left, "top": top, "right": size - left - new_width,
            "bottom": size - top - new_height, "canvas_size": size,
            "source_box_xyxy": [0, 0, width, height]}


class FullFrameResize:
    """Aspect-preserving resize plus padding; suitable for Windows worker pickle."""
    def __init__(self, size=128):
        letterbox_geometry(1, 1, size)
        self.size = size

    def __call__(self, image):
        image = ImageOps.exif_transpose(image).convert("RGB")
        g = letterbox_geometry(*image.size, self.size)
        resized = image.resize((g["resized_width"], g["resized_height"]), Image.Resampling.BILINEAR)
        canvas = Image.new("RGB", (self.size, self.size), FILL_RGB)
        canvas.paste(resized, (g["left"], g["top"]))
        return canvas

    def __repr__(self):
        return f"FullFrameResize(size={self.size}, crop=False, fill={FILL_RGB})"


def checkpoint_preprocessing(checkpoint):
    """Old checkpoints retain their historical whole-image stretch behavior."""
    mode = checkpoint.get("preprocessing", "stretch")
    if mode not in ("stretch", MODE):
        raise ValueError(f"Unsupported saved preprocessing: {mode}")
    return mode
