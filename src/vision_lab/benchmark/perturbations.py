import cv2
import numpy as np

DEFAULT_SCENARIOS: tuple[str, ...] = (
    "identity",
    "rot_20",
    "rot_45_scale_85",
    "rot_90",
    "rot_180",
    "scale_75",
    "brightness_noise",
    "gaussian_blur",
    "partial_occlusion",
)


def list_scenarios() -> list[str]:
    """Return the ordered list of built-in benchmark perturbation scenarios."""
    return list(DEFAULT_SCENARIOS)


def resolve_scenarios(selection: str | list[str]) -> list[str]:
    """Resolve 'all' or a comma-separated list of scenario names."""
    if isinstance(selection, str):
        tokens = [tok.strip().lower() for tok in selection.split(",") if tok.strip()]
    else:
        tokens = [tok.strip().lower() for tok in selection if tok.strip()]
    tokens = list(dict.fromkeys(tokens))

    if not tokens or "all" in tokens:
        return list(DEFAULT_SCENARIOS)

    valid = set(DEFAULT_SCENARIOS)
    for token in tokens:
        if token not in valid:
            available = ", ".join(DEFAULT_SCENARIOS)
            raise ValueError(f"Escenario '{token}' desconocido. Disponibles: {available}")
    return tokens


def _affine_transform(gray: np.ndarray, angle: float, scale: float) -> np.ndarray:
    h, w = gray.shape[:2]
    center = (w / 2.0, h / 2.0)
    matrix = cv2.getRotationMatrix2D(center, angle, scale)
    return cv2.warpAffine(
        gray,
        matrix,
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )


def apply_scenario(gray: np.ndarray, scenario: str, seed: int = 42) -> np.ndarray:
    """Apply a deterministic perturbation scenario to a grayscale image."""
    key = scenario.strip().lower()
    if key == "identity":
        return gray.copy()
    if key == "rot_20":
        transformed = _affine_transform(gray, angle=20.0, scale=0.92)
        return cv2.GaussianBlur(transformed, (3, 3), 0)
    if key == "rot_45_scale_85":
        return _affine_transform(gray, angle=45.0, scale=0.85)
    if key == "rot_90":
        return cv2.rotate(gray, cv2.ROTATE_90_CLOCKWISE)
    if key == "rot_180":
        return cv2.rotate(gray, cv2.ROTATE_180)
    if key == "scale_75":
        return _affine_transform(gray, angle=0.0, scale=0.75)
    if key == "brightness_noise":
        rng = np.random.default_rng(seed)
        noisy = gray.astype(np.float32) * 0.75 + 35.0 + rng.normal(0.0, 12.0, gray.shape)
        return np.clip(noisy, 0, 255).astype(np.uint8)
    if key == "gaussian_blur":
        return cv2.GaussianBlur(gray, (7, 7), 1.5)
    if key == "partial_occlusion":
        occluded = gray.copy()
        h, w = occluded.shape[:2]
        occ_h = max(8, int(round(h * 0.28)))
        occ_w = max(8, int(round(w * 0.28)))
        y0 = max(0, int(round(h * 0.15)))
        x0 = max(0, int(round(w * 0.15)))
        occluded[y0 : min(h, y0 + occ_h), x0 : min(w, x0 + occ_w)] = 0
        return occluded

    available = ", ".join(DEFAULT_SCENARIOS)
    raise ValueError(f"Escenario '{scenario}' desconocido. Disponibles: {available}")
