"""
OCR module for reading plate numbers from a cropped image region.
Primary backend: pytesseract. Falls back to mock when binary is absent.
"""
import os
import warnings
from typing import Optional, Tuple

try:
    import numpy as np
    _numpy_available = True
except ImportError:
    np = None  # type: ignore[assignment]
    _numpy_available = False

try:
    import cv2
    _cv2_available = True
except ImportError:
    cv2 = None  # type: ignore[assignment]
    _cv2_available = False

try:
    import pytesseract
    _tesseract_available = True
except ImportError:
    pytesseract = None  # type: ignore[assignment]
    _tesseract_available = False

OCR_LANGUAGE = os.getenv("OCR_LANGUAGE", "en")
MOCK_OCR = os.getenv("MOCK_OCR", "false").lower() == "true"

# Plates smaller than this width are upscaled before OCR
MIN_PLATE_WIDTH = 300

# Single-word mode (psm 8) suits most plate crops; whitelist keeps only plate chars
TESSERACT_CONFIG = (
    r"--oem 3 --psm 8 "
    r"-c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
)

_ocr_backend: Optional[str] = None  # None | "mock" | "tesseract"


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _get_ocr_backend() -> str:
    """Determine and cache the active OCR backend. Returns "tesseract" or "mock"."""
    global _ocr_backend
    if _ocr_backend is not None:
        return _ocr_backend

    if MOCK_OCR:
        warnings.warn(
            "MOCK_OCR=true — returning mock OCR result instead of running Tesseract.",
            UserWarning,
            stacklevel=3,
        )
        _ocr_backend = "mock"
        return _ocr_backend

    if not _tesseract_available:
        warnings.warn(
            "pytesseract not installed — falling back to mock OCR. "
            "Install it with: pip install pytesseract",
            UserWarning,
            stacklevel=3,
        )
        _ocr_backend = "mock"
        return _ocr_backend

    try:
        pytesseract.get_tesseract_version()
        _ocr_backend = "tesseract"
    except Exception:
        warnings.warn(
            "Tesseract binary not found — falling back to mock OCR. "
            "Install Tesseract: https://github.com/tesseract-ocr/tesseract",
            UserWarning,
            stacklevel=3,
        )
        _ocr_backend = "mock"

    return _ocr_backend


def _load_image(image_crop) -> "np.ndarray":
    """Load image from path or return a copy of the numpy array."""
    if isinstance(image_crop, str):
        if not os.path.isfile(image_crop):
            raise FileNotFoundError(f"Image not found: {image_crop}")
        img = cv2.imread(image_crop)
        if img is None:
            raise ValueError(f"cv2 could not read image: {image_crop}")
        return img
    if _numpy_available and isinstance(image_crop, np.ndarray):
        return image_crop.copy()
    raise TypeError(
        f"image_crop must be a file path (str) or numpy ndarray, "
        f"got {type(image_crop).__name__}"
    )


def _preprocess(img: "np.ndarray") -> "np.ndarray":
    """
    Prepare a BGR plate crop for Tesseract:
      1. Upscale if too narrow (Tesseract performs better on larger text)
      2. Convert to grayscale
      3. Bilateral filter (reduces noise while preserving edges)
      4. Adaptive threshold (handles uneven lighting)
    """
    h, w = img.shape[:2]

    # 1. Resize
    if w < MIN_PLATE_WIDTH:
        scale = MIN_PLATE_WIDTH / w
        img = cv2.resize(
            img,
            (int(w * scale), int(h * scale)),
            interpolation=cv2.INTER_CUBIC,
        )

    # 2. Grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # 3. Bilateral filter — smooths noise without blurring character edges
    denoised = cv2.bilateralFilter(gray, d=9, sigmaColor=75, sigmaSpace=75)

    # 4. Adaptive threshold — binarize relative to local neighbourhood
    thresh = cv2.adaptiveThreshold(
        denoised,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        blockSize=11,
        C=2,
    )
    return thresh


def _mock_result() -> Tuple[Optional[str], int]:
    """Stable mock return used when Tesseract is unavailable."""
    return ("B1234XYZ", 87)


def _run_tesseract(processed: "np.ndarray") -> Tuple[Optional[str], int]:
    """Run Tesseract on a preprocessed (grayscale/binary) image."""
    data = pytesseract.image_to_data(
        processed,
        lang=OCR_LANGUAGE,
        config=TESSERACT_CONFIG,
        output_type=pytesseract.Output.DICT,
    )

    texts = []
    confs = []
    for text, conf in zip(data["text"], data["conf"]):
        if conf == -1:          # non-text region marker
            continue
        text = text.strip()
        if text:
            texts.append(text)
            confs.append(int(conf))

    if not texts:
        return (None, 0)

    raw = "".join(texts)
    plate = normalize_plate(raw)
    avg_conf = int(sum(confs) / len(confs))
    return (plate if plate else None, avg_conf)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def recognize_plate(image_crop) -> Tuple[Optional[str], int]:
    """
    Run OCR on a cropped plate image with preprocessing.

    Args:
        image_crop: file path (str) or BGR numpy array cropped to the plate region.

    Returns:
        (plate_number, confidence) where confidence is 0–100.
        Returns (None, 0) if no text is detected.

    Raises:
        FileNotFoundError: if image_crop is a path that does not exist.
        TypeError: if image_crop is neither str nor numpy ndarray.
        RuntimeError: if cv2 is unavailable (required for preprocessing).
    """
    if not _cv2_available:
        raise RuntimeError(
            "opencv-python is required for plate preprocessing. "
            "Install it with: pip install opencv-python-headless"
        )

    backend = _get_ocr_backend()

    if backend == "mock":
        return _mock_result()

    img = _load_image(image_crop)
    processed = _preprocess(img)
    return _run_tesseract(processed)


def read_plate(image_or_path) -> Tuple[Optional[str], int]:
    """Alias for recognize_plate — kept for backward compatibility."""
    return recognize_plate(image_or_path)


def normalize_plate(raw: str) -> str:
    """Strip whitespace and uppercase — minimal normalization before DB storage."""
    return raw.strip().upper().replace(" ", "")
