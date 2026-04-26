"""
Vehicle detection pipeline: YOLOv8 bounding-box detection only.
OCR plate reading is handled separately by ai.plate_ocr.
"""
import os
import warnings
from dataclasses import dataclass
from typing import Union

# Lazy import — ultralytics takes ~1–2 s to import; must not block module load
# from ultralytics import YOLO  (loaded inside _load_model())

try:
    import numpy as np
    _numpy_available = True
except ImportError:
    np = None  # type: ignore[assignment]
    _numpy_available = False

YOLO_MODEL_PATH = os.getenv("YOLO_MODEL_PATH", "models/yolov8n.pt")
CONFIDENCE_THRESHOLD = float(os.getenv("CONFIDENCE_THRESHOLD", "0.5"))
MOCK_DETECTOR = os.getenv("MOCK_DETECTOR", "false").lower() == "true"
VEHICLE_CLASSES = frozenset({"car", "motorcycle", "bicycle", "truck"})

_model = None  # None | "mock" | YOLO instance


@dataclass
class VehicleDetection:
    class_name: str                    # one of VEHICLE_CLASSES
    confidence: int                    # 0–100, converted from YOLO float × 100
    bbox: tuple                        # (x1, y1, x2, y2) in integer pixels


def _load_model():
    """Lazy-load YOLO, falling back to mock mode if unavailable."""
    global _model
    if _model is not None:
        return _model

    if MOCK_DETECTOR:
        warnings.warn(
            "MOCK_DETECTOR=true — returning fake detections instead of running YOLO.",
            UserWarning,
            stacklevel=3,
        )
        _model = "mock"
        return _model

    if not os.path.isfile(YOLO_MODEL_PATH):
        warnings.warn(
            f"YOLO model not found at '{YOLO_MODEL_PATH}' — "
            "falling back to mock mode. Download the weights or set YOLO_MODEL_PATH.",
            UserWarning,
            stacklevel=3,
        )
        _model = "mock"
        return _model

    try:
        from ultralytics import YOLO
        _model = YOLO(YOLO_MODEL_PATH)
    except Exception as exc:
        warnings.warn(
            f"Failed to load YOLO model ({exc}) — falling back to mock mode.",
            UserWarning,
            stacklevel=3,
        )
        _model = "mock"

    return _model


def _mock_detections() -> list:
    """Return stable fake detections used when YOLO is unavailable."""
    return [
        VehicleDetection(class_name="car",         confidence=85, bbox=(50, 100, 400, 350)),
        VehicleDetection(class_name="motorcycle",  confidence=72, bbox=(420, 110, 580, 340)),
    ]


def detect(image: Union[str, "np.ndarray"]) -> list:  # -> list[VehicleDetection]
    """
    Detect vehicles in an image or video frame.

    Args:
        image: file path (str) or BGR numpy array from cv2 / video capture.

    Returns:
        List of VehicleDetection objects filtered to VEHICLE_CLASSES.
        Returns an empty list when no matching vehicle is found.

    Raises:
        FileNotFoundError: if image is a path that does not exist.
        TypeError: if image is neither a str nor a numpy ndarray.
    """
    # --- input validation ---
    if isinstance(image, str):
        if not os.path.isfile(image):
            raise FileNotFoundError(f"Image not found: {image}")
    elif _numpy_available and isinstance(image, np.ndarray):
        pass  # valid numpy frame
    else:
        raise TypeError(
            f"image must be a file path (str) or numpy ndarray, got {type(image).__name__}"
        )

    model = _load_model()

    if model == "mock":
        return _mock_detections()

    results = model(image, conf=CONFIDENCE_THRESHOLD, verbose=False)

    if not results:
        return []

    detections: list[VehicleDetection] = []
    names = results[0].names  # {class_idx: class_name}

    for box in results[0].boxes:
        class_name = names[int(box.cls.item())]
        if class_name not in VEHICLE_CLASSES:
            continue
        confidence = int(box.conf.item() * 100)
        bbox = tuple(int(v) for v in box.xyxy[0].tolist())
        detections.append(VehicleDetection(class_name=class_name, confidence=confidence, bbox=bbox))

    return detections
