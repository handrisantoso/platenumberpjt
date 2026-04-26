"""
SQLite database setup and CRUD helpers for the vehicle_events table.
"""
import os
from datetime import datetime, timezone
from typing import Optional

from sqlalchemy import create_engine, distinct, func
from sqlalchemy.orm import Session, sessionmaker, DeclarativeBase

DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///./vehicle_entry.db")

engine = create_engine(DATABASE_URL, connect_args={"check_same_thread": False})
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


class Base(DeclarativeBase):
    pass


# ---------------------------------------------------------------------------
# Table management
# ---------------------------------------------------------------------------

def create_tables() -> None:
    """Create all tables defined in models (idempotent — safe to call on every startup)."""
    from backend import models  # noqa: F401 — registers ORM classes with Base
    Base.metadata.create_all(bind=engine)


def init_db() -> None:
    """Alias for create_tables(), kept for backward compatibility with main.py."""
    create_tables()


def get_db():
    """FastAPI dependency — yields a session and closes it on exit."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


# ---------------------------------------------------------------------------
# vehicle_events CRUD
# ---------------------------------------------------------------------------

def insert_vehicle_event(
    db: Session,
    camera_id: str,
    vehicle_type: str,
    plate_number: str,
    direction: str,
    confidence: Optional[int] = None,
    image_path: Optional[str] = None,
    timestamp: Optional[datetime] = None,
):
    """
    Insert one row into vehicle_events and return the persisted ORM object.

    Args:
        db:           SQLAlchemy session (from get_db()).
        camera_id:    Identifier of the camera/gate that captured this event.
        vehicle_type: Class name from YOLO ("car", "motorcycle", "bicycle", "truck").
        plate_number: Normalised plate string (e.g. "B1234XYZ").
        direction:    "entry" or "exit".
        confidence:   OCR confidence 0–100.
        image_path:   Path to the saved image file, or None.
        timestamp:    UTC datetime; defaults to now if omitted.
    """
    from backend.models import VehicleEvent

    event = VehicleEvent(
        timestamp=timestamp or datetime.now(tz=timezone.utc),
        camera_id=camera_id,
        vehicle_type=vehicle_type,
        plate_number=plate_number,
        direction=direction,
        confidence=confidence,
        image_path=image_path,
    )
    db.add(event)
    db.commit()
    db.refresh(event)
    return event


def get_all_events(
    db: Session,
    limit: int = 100,
    offset: int = 0,
    plate_number: Optional[str] = None,
    camera_id: Optional[str] = None,
    direction: Optional[str] = None,
) -> list:
    """
    Query vehicle_events with optional filters, newest first.

    Args:
        limit:        Maximum rows to return (default 100).
        offset:       Skip this many rows (for pagination).
        plate_number: Filter to a specific plate.
        camera_id:    Filter to a specific camera/gate.
        direction:    Filter to "entry" or "exit".
    """
    from backend.models import VehicleEvent

    q = db.query(VehicleEvent).order_by(VehicleEvent.timestamp.desc())

    if plate_number is not None:
        q = q.filter(VehicleEvent.plate_number == plate_number)
    if camera_id is not None:
        q = q.filter(VehicleEvent.camera_id == camera_id)
    if direction is not None:
        q = q.filter(VehicleEvent.direction == direction)

    return q.offset(offset).limit(limit).all()


def get_summary(db: Session) -> dict:
    """
    Return aggregated statistics for the dashboard.

    Fields returned:
        total_events:     All rows in vehicle_events.
        total_entries:    Rows where direction = "entry".
        total_exits:      Rows where direction = "exit".
        currently_inside: total_entries − total_exits (clamped to 0).
        unique_plates:    Count of distinct plate_number values.
        events_per_camera: {camera_id: total_event_count} for all cameras.
    """
    from backend.models import VehicleEvent

    total_events  = db.query(func.count(VehicleEvent.id)).scalar() or 0
    total_entries = (
        db.query(func.count(VehicleEvent.id))
        .filter(VehicleEvent.direction == "entry")
        .scalar() or 0
    )
    total_exits = (
        db.query(func.count(VehicleEvent.id))
        .filter(VehicleEvent.direction == "exit")
        .scalar() or 0
    )
    unique_plates = (
        db.query(func.count(distinct(VehicleEvent.plate_number)))
        .scalar() or 0
    )
    camera_rows = (
        db.query(VehicleEvent.camera_id, func.count(VehicleEvent.id))
        .group_by(VehicleEvent.camera_id)
        .all()
    )

    return {
        "total_events":      total_events,
        "total_entries":     total_entries,
        "total_exits":       total_exits,
        "currently_inside":  max(total_entries - total_exits, 0),
        "unique_plates":     unique_plates,
        "events_per_camera": {cam: count for cam, count in camera_rows},
    }
