"""
Entry/exit tracking logic.

Determines vehicle direction via virtual line crossing and deduplicates
events so the same plate is not counted twice within a short window.
"""
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Dict, Optional, Tuple


class Direction(str, Enum):
    ENTRY = "entry"
    EXIT = "exit"
    UNKNOWN = "unknown"


@dataclass
class VirtualLine:
    """
    A virtual line drawn across the camera frame.

    For a gate-mounted side camera use orientation="vertical" with
    entry_side="left" (vehicles arrive from the left).
    For an overhead camera use orientation="horizontal".
    """
    position: int           # x-pixel for vertical, y-pixel for horizontal
    orientation: str        # "vertical" | "horizontal"
    entry_side: str         # "left"|"right" (vertical) or "top"|"bottom" (horizontal)

    @classmethod
    def from_frame_width(cls, frame_width: int, entry_side: str = "left") -> "VirtualLine":
        """Convenience: vertical line at the horizontal midpoint of the frame."""
        return cls(
            position=frame_width // 2,
            orientation="vertical",
            entry_side=entry_side,
        )

    @classmethod
    def from_frame_height(cls, frame_height: int, entry_side: str = "top") -> "VirtualLine":
        """Convenience: horizontal line at the vertical midpoint of the frame."""
        return cls(
            position=frame_height // 2,
            orientation="horizontal",
            entry_side=entry_side,
        )


@dataclass
class TrackEvent:
    plate_number: str
    direction: Direction
    confidence: int          # 0–100
    vehicle_type: str        # "car" | "motorcycle" | "bicycle" | "truck"
    timestamp: datetime
    camera_id: str
    image_path: Optional[str] = None


@dataclass
class _RecentEntry:
    """Internal record kept per plate for duplicate suppression."""
    direction: Direction
    timestamp: datetime


class Tracker:
    """
    Stateful tracker for a single camera/gate.

    Maintains an in-memory record of recent events per plate and suppresses
    duplicate counts: same plate + same direction within `dedup_window` seconds
    is treated as a single event.
    """

    def __init__(
        self,
        camera_id: str,
        virtual_line: VirtualLine,
        dedup_window: int = 30,
    ) -> None:
        self.camera_id = camera_id
        self.virtual_line = virtual_line
        self.dedup_window = dedup_window
        self._recent: Dict[str, _RecentEntry] = {}

    # ------------------------------------------------------------------
    # Public methods
    # ------------------------------------------------------------------

    def process(
        self,
        plate_number: str,
        confidence: int,
        bbox: Tuple,
        vehicle_type: str,
        image_path: Optional[str] = None,
    ) -> Optional[TrackEvent]:
        """
        Evaluate a single detection.

        Returns a TrackEvent if this detection represents a new crossing,
        or None if it is a duplicate of a recent event.

        Args:
            plate_number: normalised plate string (e.g. "B1234XYZ").
            confidence:   OCR confidence 0–100.
            bbox:         (x1, y1, x2, y2) bounding box in pixels.
            vehicle_type: class name from YOLO ("car", "motorcycle", …).
            image_path:   optional path to the saved image file.
        """
        direction = determine_direction_by_line(bbox, self.virtual_line)
        timestamp = datetime.now(tz=timezone.utc)

        if self._is_duplicate(plate_number, direction, timestamp):
            return None

        self._recent[plate_number] = _RecentEntry(
            direction=direction,
            timestamp=timestamp,
        )

        return TrackEvent(
            plate_number=plate_number,
            direction=direction,
            confidence=confidence,
            vehicle_type=vehicle_type,
            timestamp=timestamp,
            camera_id=self.camera_id,
            image_path=image_path,
        )

    def clear_stale(self) -> int:
        """
        Remove dedup entries older than `dedup_window` seconds.

        Returns the number of entries removed.
        Call periodically in long-running processes to prevent memory growth.
        """
        now = datetime.now(tz=timezone.utc)
        stale = [
            plate
            for plate, entry in self._recent.items()
            if (now - entry.timestamp).total_seconds() > self.dedup_window
        ]
        for plate in stale:
            del self._recent[plate]
        return len(stale)

    def reset(self) -> None:
        """Clear all dedup state (useful between test runs or after a restart)."""
        self._recent.clear()

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _is_duplicate(
        self, plate_number: str, direction: Direction, now: datetime
    ) -> bool:
        entry = self._recent.get(plate_number)
        if entry is None:
            return False
        elapsed = (now - entry.timestamp).total_seconds()
        return entry.direction == direction and elapsed < self.dedup_window


# ---------------------------------------------------------------------------
# Stateless helpers (kept for backward compatibility and simple use cases)
# ---------------------------------------------------------------------------

def determine_direction_by_line(bbox: tuple, virtual_line: VirtualLine) -> Direction:
    """
    Determine direction from a bounding box relative to a VirtualLine.

    For a vertical line the vehicle's horizontal centre is compared to the
    line position; for a horizontal line its vertical centre is used.
    """
    x1, y1, x2, y2 = bbox

    if virtual_line.orientation == "vertical":
        center = (x1 + x2) / 2
        on_entry_side = (
            center < virtual_line.position
            if virtual_line.entry_side == "left"
            else center > virtual_line.position
        )
    else:  # horizontal
        center = (y1 + y2) / 2
        on_entry_side = (
            center < virtual_line.position
            if virtual_line.entry_side == "top"
            else center > virtual_line.position
        )

    return Direction.ENTRY if on_entry_side else Direction.EXIT


def determine_direction(
    bbox: tuple,
    frame_width: int,
    entry_zone_x: Optional[int] = None,
) -> Direction:
    """
    Backward-compatible helper: vertical line at frame centre (or entry_zone_x).

    Prefer using Tracker.process() or determine_direction_by_line() directly
    for new code.
    """
    position = entry_zone_x if entry_zone_x is not None else frame_width // 2
    line = VirtualLine(position=position, orientation="vertical", entry_side="left")
    return determine_direction_by_line(bbox, line)


def build_track_event(
    plate_number: str,
    confidence: int,
    bbox: tuple,
    frame_width: int,
    vehicle_type: str = "unknown",
    camera_id: str = "default",
    image_path: Optional[str] = None,
) -> TrackEvent:
    """
    Convenience factory for single-shot (stateless) event creation.

    Does not apply deduplication. Use Tracker for long-running streams.
    """
    direction = determine_direction(bbox, frame_width)
    return TrackEvent(
        plate_number=plate_number,
        direction=direction,
        confidence=confidence,
        vehicle_type=vehicle_type,
        timestamp=datetime.now(tz=timezone.utc),
        camera_id=camera_id,
        image_path=image_path,
    )
