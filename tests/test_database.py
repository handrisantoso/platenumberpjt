"""
Tests for backend/database.py CRUD helpers.
Uses an in-memory SQLite database so no file is created or left behind.
"""
import pytest
from datetime import datetime, timezone
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from backend.database import Base, create_tables, insert_vehicle_event, get_all_events, get_summary
from backend.models import VehicleEvent  # noqa: F401 — registers table with Base


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def db():
    """In-memory SQLite session, torn down after each test."""
    engine = create_engine("sqlite:///:memory:", connect_args={"check_same_thread": False})
    Base.metadata.create_all(bind=engine)
    Session = sessionmaker(bind=engine)
    session = Session()
    yield session
    session.close()
    Base.metadata.drop_all(bind=engine)


def _insert(db, plate="B1234XYZ", direction="entry", camera_id="gate-01",
            vehicle_type="car", confidence=88, **kw):
    return insert_vehicle_event(
        db,
        camera_id=camera_id,
        vehicle_type=vehicle_type,
        plate_number=plate,
        direction=direction,
        confidence=confidence,
        **kw,
    )


# ---------------------------------------------------------------------------
# create_tables
# ---------------------------------------------------------------------------

def test_create_tables_is_idempotent():
    """Calling create_tables() twice must not raise."""
    create_tables()
    create_tables()


# ---------------------------------------------------------------------------
# insert_vehicle_event
# ---------------------------------------------------------------------------

def test_insert_returns_vehicle_event(db):
    event = _insert(db)
    assert isinstance(event, VehicleEvent)
    assert event.id is not None


def test_insert_stores_all_fields(db):
    ts = datetime(2026, 4, 26, 10, 0, 0, tzinfo=timezone.utc)
    event = _insert(
        db,
        plate="D5678ABC",
        direction="exit",
        camera_id="gate-02",
        vehicle_type="motorcycle",
        confidence=72,
        image_path="/data/uploads/img.jpg",
        timestamp=ts,
    )
    assert event.plate_number == "D5678ABC"
    assert event.direction == "exit"
    assert event.camera_id == "gate-02"
    assert event.vehicle_type == "motorcycle"
    assert event.confidence == 72
    assert event.image_path == "/data/uploads/img.jpg"
    # SQLite strips tzinfo on round-trip; compare naive values
    assert event.timestamp.replace(tzinfo=None) == ts.replace(tzinfo=None)


def test_insert_defaults_timestamp_to_now(db):
    before = datetime.now(tz=timezone.utc)
    event = _insert(db)
    after = datetime.now(tz=timezone.utc)
    # Strip timezone for comparison since SQLite stores naive datetimes
    ts = event.timestamp.replace(tzinfo=timezone.utc) if event.timestamp.tzinfo is None else event.timestamp
    assert before <= ts <= after


def test_insert_allows_null_confidence(db):
    event = insert_vehicle_event(
        db, camera_id="gate-01", vehicle_type="car",
        plate_number="B0001ZZ", direction="entry", confidence=None,
    )
    assert event.confidence is None


def test_insert_allows_null_image_path(db):
    event = _insert(db, image_path=None)
    assert event.image_path is None


# ---------------------------------------------------------------------------
# get_all_events
# ---------------------------------------------------------------------------

def test_get_all_events_returns_list(db):
    result = get_all_events(db)
    assert isinstance(result, list)


def test_get_all_events_newest_first(db):
    from datetime import timedelta
    base = datetime(2026, 4, 26, 8, 0, 0, tzinfo=timezone.utc)
    _insert(db, plate="P001", timestamp=base)
    _insert(db, plate="P002", timestamp=base + timedelta(minutes=5))
    events = get_all_events(db)
    assert events[0].plate_number == "P002"
    assert events[1].plate_number == "P001"


def test_get_all_events_limit(db):
    for i in range(5):
        _insert(db, plate=f"X{i:03d}")
    assert len(get_all_events(db, limit=3)) == 3


def test_get_all_events_offset(db):
    for i in range(4):
        _insert(db, plate=f"Y{i:03d}")
    page1 = get_all_events(db, limit=2, offset=0)
    page2 = get_all_events(db, limit=2, offset=2)
    assert len(page1) == 2
    assert len(page2) == 2
    assert {e.plate_number for e in page1}.isdisjoint({e.plate_number for e in page2})


def test_get_all_events_filter_plate(db):
    _insert(db, plate="TARGET")
    _insert(db, plate="OTHER")
    results = get_all_events(db, plate_number="TARGET")
    assert all(e.plate_number == "TARGET" for e in results)
    assert len(results) == 1


def test_get_all_events_filter_camera(db):
    _insert(db, camera_id="gate-01")
    _insert(db, camera_id="gate-02")
    results = get_all_events(db, camera_id="gate-01")
    assert all(e.camera_id == "gate-01" for e in results)


def test_get_all_events_filter_direction(db):
    _insert(db, direction="entry")
    _insert(db, direction="exit")
    results = get_all_events(db, direction="exit")
    assert all(e.direction == "exit" for e in results)
    assert len(results) == 1


# ---------------------------------------------------------------------------
# get_summary
# ---------------------------------------------------------------------------

def test_summary_empty_db(db):
    s = get_summary(db)
    assert s["total_events"] == 0
    assert s["total_entries"] == 0
    assert s["total_exits"] == 0
    assert s["currently_inside"] == 0
    assert s["unique_plates"] == 0
    assert s["events_per_camera"] == {}


def test_summary_counts(db):
    _insert(db, plate="B001", direction="entry", camera_id="gate-01")
    _insert(db, plate="B002", direction="entry", camera_id="gate-01")
    _insert(db, plate="B001", direction="exit",  camera_id="gate-01")

    s = get_summary(db)
    assert s["total_events"] == 3
    assert s["total_entries"] == 2
    assert s["total_exits"] == 1
    assert s["currently_inside"] == 1
    assert s["unique_plates"] == 2


def test_summary_currently_inside_never_negative(db):
    # More exits than entries (data anomaly) — must clamp to 0
    _insert(db, direction="exit")
    _insert(db, direction="exit")
    s = get_summary(db)
    assert s["currently_inside"] == 0


def test_summary_events_per_camera(db):
    _insert(db, camera_id="gate-01")
    _insert(db, camera_id="gate-01")
    _insert(db, camera_id="gate-02")
    s = get_summary(db)
    assert s["events_per_camera"]["gate-01"] == 2
    assert s["events_per_camera"]["gate-02"] == 1


def test_summary_unique_plates(db):
    _insert(db, plate="AAA")
    _insert(db, plate="AAA")   # same plate twice
    _insert(db, plate="BBB")
    s = get_summary(db)
    assert s["unique_plates"] == 2
