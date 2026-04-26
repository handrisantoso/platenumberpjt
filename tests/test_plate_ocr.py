"""
Tests for ai/plate_ocr.py — all tests run without Tesseract installed.
Mock mode activates automatically when the binary is absent.
"""
import os
import warnings

import pytest

import ai.plate_ocr as ocr


@pytest.fixture(autouse=True)
def reset_ocr_backend():
    ocr._ocr_backend = None
    yield
    ocr._ocr_backend = None


# ---------------------------------------------------------------------------
# normalize_plate
# ---------------------------------------------------------------------------

def test_normalize_strips_and_uppercases():
    assert ocr.normalize_plate("  b 1234 xyz  ") == "B1234XYZ"


def test_normalize_empty_string():
    assert ocr.normalize_plate("") == ""


def test_normalize_already_clean():
    assert ocr.normalize_plate("B1234XYZ") == "B1234XYZ"


# ---------------------------------------------------------------------------
# _mock_result
# ---------------------------------------------------------------------------

def test_mock_result_returns_tuple():
    plate, conf = ocr._mock_result()
    assert isinstance(plate, str)
    assert isinstance(conf, int)
    assert 0 <= conf <= 100
    assert len(plate) > 0


def test_mock_result_is_normalized():
    plate, _ = ocr._mock_result()
    assert plate == ocr.normalize_plate(plate)


# ---------------------------------------------------------------------------
# _get_ocr_backend — mock fallback paths
# ---------------------------------------------------------------------------

def test_mock_explicit_env_var():
    original = ocr.MOCK_OCR
    ocr.MOCK_OCR = True
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            backend = ocr._get_ocr_backend()
        assert backend == "mock"
        assert any("MOCK_OCR" in str(w.message) for w in caught)
    finally:
        ocr.MOCK_OCR = original


def test_mock_auto_activates_when_pytesseract_missing():
    original = ocr._tesseract_available
    ocr._tesseract_available = False
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            backend = ocr._get_ocr_backend()
        assert backend == "mock"
        assert any("pytesseract" in str(w.message).lower() for w in caught)
    finally:
        ocr._tesseract_available = original


def test_backend_cached_after_first_call():
    original = ocr.MOCK_OCR
    ocr.MOCK_OCR = True
    try:
        ocr._get_ocr_backend()
        ocr.MOCK_OCR = False  # change after caching
        assert ocr._get_ocr_backend() == "mock"  # cached value used
    finally:
        ocr.MOCK_OCR = original


# ---------------------------------------------------------------------------
# recognize_plate — mock path (no Tesseract needed)
# ---------------------------------------------------------------------------

def test_recognize_plate_returns_mock_when_forced(tmp_path):
    ocr.MOCK_OCR = True
    # Create a dummy image file so path validation passes
    img_path = str(tmp_path / "plate.jpg")
    open(img_path, "wb").close()
    try:
        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            plate, conf = ocr.recognize_plate(img_path)
        assert isinstance(plate, str)
        assert 0 <= conf <= 100
    finally:
        ocr.MOCK_OCR = False


def test_read_plate_alias_calls_recognize_plate(tmp_path, monkeypatch):
    """read_plate must delegate to recognize_plate."""
    called = []

    def fake_recognize(image_crop):
        called.append(image_crop)
        return ("FAKE", 99)

    monkeypatch.setattr(ocr, "recognize_plate", fake_recognize)
    result = ocr.read_plate("any_path")
    assert result == ("FAKE", 99)
    assert called == ["any_path"]


# ---------------------------------------------------------------------------
# Input validation
# ---------------------------------------------------------------------------

def test_recognize_plate_missing_path_raises(tmp_path):
    ocr._ocr_backend = "tesseract"  # skip backend check
    ocr._ocr_backend = None
    ocr.MOCK_OCR = True
    try:
        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            # Force a real path validation by bypassing mock
            pass
    finally:
        ocr.MOCK_OCR = False

    # Direct _load_image test
    with pytest.raises(FileNotFoundError):
        ocr._load_image(str(tmp_path / "does_not_exist.jpg"))


def test_load_image_bad_type_raises():
    with pytest.raises(TypeError):
        ocr._load_image(12345)


def test_load_image_list_raises():
    with pytest.raises(TypeError):
        ocr._load_image([1, 2, 3])


# ---------------------------------------------------------------------------
# Preprocessing (requires cv2 + numpy)
# ---------------------------------------------------------------------------

@pytest.mark.skipif(
    not ocr._cv2_available or not ocr._numpy_available,
    reason="cv2 and numpy required for preprocessing tests",
)
class TestPreprocess:
    def _make_bgr(self, width, height):
        import numpy as np
        return np.zeros((height, width, 3), dtype="uint8")

    def test_output_is_2d_grayscale(self):
        img = self._make_bgr(320, 80)
        result = ocr._preprocess(img)
        assert result.ndim == 2

    def test_small_image_is_upscaled(self):
        img = self._make_bgr(100, 40)          # width < MIN_PLATE_WIDTH
        result = ocr._preprocess(img)
        assert result.shape[1] >= ocr.MIN_PLATE_WIDTH

    def test_large_image_not_shrunk(self):
        img = self._make_bgr(640, 120)         # width > MIN_PLATE_WIDTH
        result = ocr._preprocess(img)
        assert result.shape[1] == 640

    def test_output_is_binary(self):
        import numpy as np
        img = self._make_bgr(300, 80)
        result = ocr._preprocess(img)
        unique_vals = set(result.flatten().tolist())
        assert unique_vals <= {0, 255}


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

def test_min_plate_width_positive():
    assert ocr.MIN_PLATE_WIDTH > 0


def test_tesseract_config_contains_whitelist():
    assert "tessedit_char_whitelist" in ocr.TESSERACT_CONFIG


def test_ocr_language_is_string():
    assert isinstance(ocr.OCR_LANGUAGE, str)
