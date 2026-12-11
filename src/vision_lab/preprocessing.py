import re
from pathlib import Path
from typing import Literal

import cv2
import numpy as np

from vision_lab.types import PieceType, SampleItem

ThresholdMode = Literal["auto", "otsu", "adaptive", "fixed"]

SUPPORTED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def load_grayscale(path: Path) -> np.ndarray:
    """Load an image from disk directly as single-channel uint8 grayscale."""
    if not path.exists():
        raise ValueError(f"El archivo no existe: {path}")
    raw = np.fromfile(str(path), dtype=np.uint8)
    gray = cv2.imdecode(raw, cv2.IMREAD_GRAYSCALE)
    if gray is None or gray.size == 0:
        raise ValueError(f"No se pudo decodificar la imagen: {path}")
    return gray


def save_image(path: Path, image: np.ndarray) -> None:
    """Write an image to disk using cv2.imencode for Unicode-safe paths."""
    if image.size == 0:
        raise ValueError("No se puede guardar una imagen vacia.")
    ext = path.suffix if path.suffix else ".png"
    ok, encoded = cv2.imencode(ext, image)
    if not ok:
        raise ValueError(f"No se pudo codificar la imagen para: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(encoded.tobytes())


def _invert_if_light_background(binary: np.ndarray) -> np.ndarray:
    border_pixels = np.concatenate([binary[0, :], binary[-1, :], binary[:, 0], binary[:, -1]])
    white_border_ratio = (
        np.count_nonzero(border_pixels > 127) / border_pixels.size
        if border_pixels.size > 0
        else 0.0
    )
    if white_border_ratio > 0.75:
        return cv2.bitwise_not(binary)
    return binary


def to_binary_mask(
    gray: np.ndarray,
    mode: ThresholdMode = "auto",
    fixed_threshold: int = 128,
) -> np.ndarray:
    """Produce a denoised binary foreground mask using the selected thresholding strategy."""
    if gray.size == 0:
        raise ValueError("La imagen de entrada esta vacia.")
    if gray.ndim != 2:
        gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
    if gray.dtype != np.uint8:
        gray = np.clip(gray, 0, 255).astype(np.uint8)

    if mode == "fixed":
        _, binary = cv2.threshold(gray, fixed_threshold, 255, cv2.THRESH_BINARY)
    elif mode == "otsu":
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        _, binary = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        binary = _invert_if_light_background(binary)
    elif mode == "adaptive":
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        binary = cv2.adaptiveThreshold(
            blurred,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV,
            21,
            5,
        )
    elif mode == "auto":
        extreme_pixels = np.count_nonzero((gray < 30) | (gray > 225))
        near_binary_ratio = extreme_pixels / float(gray.size)
        if near_binary_ratio > 0.85:
            _, binary = cv2.threshold(gray, 128, 255, cv2.THRESH_BINARY)
            binary = _invert_if_light_background(binary)
        else:
            blurred = cv2.GaussianBlur(gray, (5, 5), 0)
            _, binary = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            binary = _invert_if_light_background(binary)
    else:
        raise ValueError(f"Modo de umbralizacion no soportado: {mode}")

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    return cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)


def _derive_sample_metadata(stem: str) -> tuple[str, PieceType]:
    normalized = stem.replace("_", " ").replace("-", " ")
    spaced = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", normalized)
    display_name = " ".join(spaced.split())

    lower = display_name.lower()
    if "macho" in lower:
        expected_type: PieceType = "Macho"
    elif "hembra" in lower:
        expected_type = "Hembra"
    else:
        expected_type = "Indeterminado"

    return display_name, expected_type


def load_dataset(
    dataset_dir: Path,
    threshold_mode: ThresholdMode = "auto",
) -> list[SampleItem]:
    """Load all supported images in a directory as a sorted list of SampleItems."""
    if not dataset_dir.exists() or not dataset_dir.is_dir():
        raise ValueError(f"Carpeta de dataset invalida: {dataset_dir}")

    image_paths = sorted(
        p
        for p in dataset_dir.iterdir()
        if p.is_file() and p.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS
    )
    if not image_paths:
        raise ValueError(f"No se encontraron imagenes en: {dataset_dir}")

    items: list[SampleItem] = []
    for path in image_paths:
        gray = load_grayscale(path)
        mask = to_binary_mask(gray, mode=threshold_mode)
        name, expected_type = _derive_sample_metadata(path.stem)
        items.append(
            SampleItem(
                name=name,
                path=path,
                expected_type=expected_type,
                gray=gray,
                mask=mask,
            )
        )
    return items
