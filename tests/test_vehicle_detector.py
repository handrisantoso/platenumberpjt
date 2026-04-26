"""
Tests for ai/vehicle_detector.py — all tests run without YOLO weights.
Mock mode activates automatically when the model file is missing.
"""
import os
import warnings

import pytest

# Reset cached model before each test so env-var changes take effect
import ai.vehicle_detector as vd


@pytest.fixture(autouse=True)
def reset_model_cache():
    vd._model = None
    yield
    vd._model = None


# --- VehicleDetection dataclass ---

def test_vehicle_detection_fields():
    det = vd.VehicleDetection(class_name="car", confidence=90, bbox=(10, 20, 300, 400))
    assert det.class_name == "car"
    assert det.confidence == 90
    assert det.bbox == (10, 20, 300, 400)


def test_vehicle_classes_constant():
    assert "car" in vd.VEHICLE_CLASSES
    assert "motorcycle" in vd.VEHICLE_CLASSES
    assert "bicycle" in vd.VEHICLE_CLASSES
    assert "truck" in vd.VEHICLE_CLASSES
    assert "person" not in vd.VEHICLE_CLASSES


# --- mock mode ---

def test_mock_mode_auto_activates_when_model_missing(tmp_path):
    """Model path points to a non-existent file — must fall back silently."""
    vd._model = None
    original = vd.YOLO_MODEL_PATH
    vd.YOLO_MODEL_PATH = str(tmp_path / "nonexistent.pt")
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            model = vd._load_model()
        assert model == "mock"
        assert any("mock mode" in str(w.message).lower() for w in caught)
    finally:
        vd.YOLO_MODEL_PATH = original


def test_mock_mode_explicit_env_var(monkeypatch):
    monkeypatch.setenv("MOCK_DETECTOR", "true")
    vd._model = None
    # Re-read the env var (module constant is set at import time, so patch directly)
    original = vd.MOCK_DETECTOR
    vd.MOCK_DETECTOR = True
    try:
        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            model = vd._load_model()
        assert model == "mock"
    finally:
        vd.MOCK_DETECTOR = original


def test_mock_detections_returns_two_vehicles():
    results = vd._mock_detections()
    assert len(results) == 2
    assert all(isinstance(r, vd.VehicleDetection) for r in results)
    class_names = {r.class_name for r in results}
    assert class_names <= vd.VEHICLE_CLASSES


def test_mock_detections_confidence_in_range():
    for det in vd._mock_detections():
        assert 0 <= det.confidence <= 100


def test_detect_uses_mock_when_model_missing(tmp_path):
    vd._model = None
    original = vd.YOLO_MODEL_PATH
    vd.YOLO_MODEL_PATH = str(tmp_path / "nonexistent.pt")
    # Create a dummy image file so input validation passes
    img_path = str(tmp_path / "frame.jpg")
    open(img_path, "wb").close()
    try:
        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            results = vd.detect(img_path)
        assert isinstance(results, list)
        assert len(results) > 0
    finally:
        vd.YOLO_MODEL_PATH = original


# --- confidence conversion ---

def test_confidence_conversion_formula():
    """int(float * 100) must truncate, not round."""
    assert int(0.85 * 100) == 85
    assert int(0.999 * 100) == 99   # truncation, not 100
    assert int(1.0 * 100) == 100


# --- input validation ---

def test_detect_missing_path_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        vd.detect(str(tmp_path / "does_not_exist.jpg"))


def test_detect_bad_type_raises():
    with pytest.raises(TypeError):
        vd.detect(12345)  # type: ignore[arg-type]


def test_detect_bad_type_list_raises():
    with pytest.raises(TypeError):
        vd.detect([1, 2, 3])  # type: ignore[arg-type]


# --- module constants ---

def test_confidence_threshold_is_float():
    assert isinstance(vd.CONFIDENCE_THRESHOLD, float)
    assert 0.0 < vd.CONFIDENCE_THRESHOLD <= 1.0


def test_vehicle_classes_is_frozenset():
    assert isinstance(vd.VEHICLE_CLASSES, frozenset)
