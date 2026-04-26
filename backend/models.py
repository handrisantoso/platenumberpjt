"""
SQLAlchemy ORM models and Pydantic schemas.
"""
from datetime import datetime, timezone
from typing import Optional

from sqlalchemy import Column, Integer, String, DateTime, Enum as SAEnum
from pydantic import BaseModel, ConfigDict

from backend.database import Base


# --- ORM models ---

class Vehicle(Base):
    __tablename__ = "vehicles"

    id = Column(Integer, primary_key=True, index=True)
    plate_number = Column(String, unique=True, index=True, nullable=False)
    owner_name = Column(String, nullable=True)
    unit_number = Column(String, nullable=True)
    vehicle_type = Column(String, nullable=True)  # car / motorcycle
    registered_at = Column(DateTime, default=lambda: datetime.now(tz=timezone.utc))


class EntryEvent(Base):
    __tablename__ = "entry_events"

    id = Column(Integer, primary_key=True, index=True)
    plate_number = Column(String, index=True, nullable=False)
    direction = Column(SAEnum("entry", "exit", name="direction_enum"), nullable=False)
    timestamp = Column(DateTime, default=lambda: datetime.now(tz=timezone.utc))
    image_path = Column(String, nullable=True)
    confidence = Column(Integer, nullable=True)  # OCR confidence 0–100


class VehicleEvent(Base):
    """Unified event table produced by the full AI pipeline (YOLO + OCR + tracker)."""
    __tablename__ = "vehicle_events"

    id           = Column(Integer,  primary_key=True, index=True)
    timestamp    = Column(DateTime, nullable=False, index=True,
                          default=lambda: datetime.now(tz=timezone.utc))
    camera_id    = Column(String,   nullable=False, index=True)
    vehicle_type = Column(String,   nullable=False)          # car / motorcycle / …
    plate_number = Column(String,   nullable=False, index=True)
    direction    = Column(String(10), nullable=False)        # "entry" | "exit"
    confidence   = Column(Integer,  nullable=True)           # OCR confidence 0–100
    image_path   = Column(String,   nullable=True)


# --- Pydantic schemas ---

class VehicleCreate(BaseModel):
    plate_number: str
    owner_name: Optional[str] = None
    unit_number: Optional[str] = None
    vehicle_type: Optional[str] = None


class VehicleOut(VehicleCreate):
    id: int
    registered_at: datetime

    model_config = ConfigDict(from_attributes=True)


class EntryEventCreate(BaseModel):
    plate_number: str
    direction: str  # "entry" | "exit"
    image_path: Optional[str] = None
    confidence: Optional[int] = None


class EntryEventOut(EntryEventCreate):
    id: int
    timestamp: datetime

    model_config = ConfigDict(from_attributes=True)


class VehicleEventCreate(BaseModel):
    camera_id: str
    vehicle_type: str
    plate_number: str
    direction: str                    # "entry" | "exit"
    confidence: Optional[int] = None
    image_path: Optional[str] = None
    timestamp: Optional[datetime] = None


class VehicleEventOut(VehicleEventCreate):
    id: int
    timestamp: datetime

    model_config = ConfigDict(from_attributes=True)
