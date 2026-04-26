"""
Tests for the full Tracker implementation in ai/tracker.py.
Covers VirtualLine, direction logic, Tracker deduplication, and TrackEvent fields.
"""
from datetime import datetime, timedelta, timezone

import pytest

from ai.tracker import (
    Direction,
    Tracker,
    TrackEvent,
    VirtualLine,
    build_track_event,
    determine_direction_by_line,
)

# ---------------------------------------------------------------------------
# VirtualLine
# ---------------------------------------------------------------------------

def test_virtual_line_from_frame_width():
    line = VirtualLine.from_frame_width(640)
    assert line.position == 320
    assert line.orientation == "vertical"
    assert line.entry_side == "left"


def test_virtual_line_from_frame_height():
    line = VirtualLine.from_frame_height(480)
    assert line.position == 240
    assert line.orientation == "horizontal"
    assert line.entry_side == "top"


def test_virtual_line_custom_entry_side():
    line = VirtualLine.from_frame_width(640, entry_side="right")
    assert line.entry_side == "right"


# ---------------------------------------------------------------------------
# determine_direction_by_line — vertical line
# ---------------------------------------------------------------------------

class TestVerticalLine:
    line = VirtualLine(position=320, orientation="vertical", entry_side="left")

    def test_center_left_of_line_is_entry(self):
        # center_x = (10 + 200) / 2 = 105  → left of 320
        assert determine_direction_by_line((10, 0, 200, 100), self.line) == Direction.ENTRY

    def test_center_right_of_line_is_exit(self):
        # center_x = (400 + 600) / 2 = 500  → right of 320
        assert determine_direction_by_line((400, 0, 600, 100), self.line) == Direction.EXIT

    def test_entry_side_right_flips_logic(self):
        line = VirtualLine(position=320, orientation="vertical", entry_side="right")
        assert determine_direction_by_line((400, 0, 600, 100), line) == Direction.ENTRY
        assert determine_direction_by_line((10, 0, 200, 100), line) == Direction.EXIT


# ---------------------------------------------------------------------------
# determine_direction_by_line — horizontal line
# ---------------------------------------------------------------------------

class TestHorizontalLine:
    line = VirtualLine(position=240, orientation="horizontal", entry_side="top")

    def test_center_above_line_is_entry(self):
        # center_y = (50 + 150) / 2 = 100  → above 240
        assert determine_direction_by_line((0, 50, 100, 150), self.line) == Direction.ENTRY

    def test_center_below_line_is_exit(self):
        # center_y = (300 + 400) / 2 = 350  → below 240
        assert determine_direction_by_line((0, 300, 100, 400), self.line) == Direction.EXIT

    def test_entry_side_bottom_flips_logic(self):
        line = VirtualLine(position=240, orientation="horizontal", entry_side="bottom")
        assert determine_direction_by_line((0, 300, 100, 400), line) == Direction.ENTRY
        assert determine_direction_by_line((0, 50, 100, 150), line) == Direction.EXIT


# ---------------------------------------------------------------------------
# Tracker — basic processing
# ---------------------------------------------------------------------------

@pytest.fixture
def tracker():
    line = VirtualLine.from_frame_width(640)
    return Tracker(camera_id="gate-01", virtual_line=line, dedup_window=30)


BBOX_LEFT  = (10, 100, 200, 300)   # center_x=105, left of 320 → ENTRY
BBOX_RIGHT = (400, 100, 600, 300)  # center_x=500, right of 320 → EXIT


def test_first_detection_returns_event(tracker):
    event = tracker.process("B1234XYZ", 90, BBOX_LEFT, "car")
    assert isinstance(event, TrackEvent)


def test_track_event_fields(tracker):
    event = tracker.process("B1234XYZ", 90, BBOX_LEFT, "car", image_path="/tmp/img.jpg")
    assert event.plate_number == "B1234XYZ"
    assert event.direction == Direction.ENTRY
    assert event.confidence == 90
    assert event.vehicle_type == "car"
    assert event.camera_id == "gate-01"
    assert event.image_path == "/tmp/img.jpg"
    assert isinstance(event.timestamp, datetime)


def test_track_event_timestamp_is_utc(tracker):
    event = tracker.process("B1234XYZ", 90, BBOX_LEFT, "car")
    assert event.timestamp.tzinfo is not None


# ---------------------------------------------------------------------------
# Tracker — deduplication
# ---------------------------------------------------------------------------

def test_duplicate_same_direction_within_window_returns_none(tracker):
    tracker.process("B1234XYZ", 90, BBOX_LEFT, "car")      # first → event
    result = tracker.process("B1234XYZ", 90, BBOX_LEFT, "car")  # duplicate
    assert result is None


def test_different_direction_is_not_duplicate(tracker):
    tracker.process("B1234XYZ", 90, BBOX_LEFT, "car")       # ENTRY
    result = tracker.process("B1234XYZ", 90, BBOX_RIGHT, "car")  # EXIT — new event
    assert result is not None
    assert result.direction == Direction.EXIT


def test_different_plate_is_not_duplicate(tracker):
    tracker.process("B1234XYZ", 90, BBOX_LEFT, "car")
    result = tracker.process("D9999AAA", 88, BBOX_LEFT, "car")
    assert result is not None
    assert result.plate_number == "D9999AAA"


def test_same_plate_allowed_after_window_expires(tracker):
    tracker.process("B1234XYZ", 90, BBOX_LEFT, "car")
    # Manually age the recent entry beyond the window
    from ai.tracker import _RecentEntry
    tracker._recent["B1234XYZ"] = _RecentEntry(
        direction=Direction.ENTRY,
        timestamp=datetime.now(tz=timezone.utc) - timedelta(seconds=31),
    )
    result = tracker.process("B1234XYZ", 90, BBOX_LEFT, "car")
    assert result is not None


# ---------------------------------------------------------------------------
# Tracker — clear_stale
# ---------------------------------------------------------------------------

def test_clear_stale_removes_old_entries(tracker):
    from ai.tracker import _RecentEntry
    tracker._recent["OLD"] = _RecentEntry(
        direction=Direction.ENTRY,
        timestamp=datetime.now(tz=timezone.utc) - timedelta(seconds=60),
    )
    tracker._recent["FRESH"] = _RecentEntry(
        direction=Direction.ENTRY,
        timestamp=datetime.now(tz=timezone.utc),
    )
    removed = tracker.clear_stale()
    assert removed == 1
    assert "OLD" not in tracker._recent
    assert "FRESH" in tracker._recent


def test_clear_stale_returns_zero_when_nothing_stale(tracker):
    tracker.process("B1234XYZ", 90, BBOX_LEFT, "car")
    assert tracker.clear_stale() == 0


def test_reset_clears_all_state(tracker):
    tracker.process("B1234XYZ", 90, BBOX_LEFT, "car")
    tracker.reset()
    assert len(tracker._recent) == 0


# ---------------------------------------------------------------------------
# build_track_event (stateless factory)
# ---------------------------------------------------------------------------

def test_build_track_event_defaults():
    event = build_track_event("B1234XYZ", 88, BBOX_LEFT, frame_width=640)
    assert event.direction == Direction.ENTRY
    assert event.vehicle_type == "unknown"
    assert event.camera_id == "default"
    assert event.image_path is None


def test_build_track_event_custom_fields():
    event = build_track_event(
        "D5678ABC", 75, BBOX_RIGHT, frame_width=640,
        vehicle_type="motorcycle", camera_id="gate-02",
    )
    assert event.direction == Direction.EXIT
    assert event.vehicle_type == "motorcycle"
    assert event.camera_id == "gate-02"


def test_build_track_event_has_timestamp():
    event = build_track_event("B1234XYZ", 88, BBOX_LEFT, frame_width=640)
    assert isinstance(event.timestamp, datetime)
    assert event.timestamp.tzinfo is not None
