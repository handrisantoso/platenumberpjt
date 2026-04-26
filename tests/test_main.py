"""
Integration tests for backend/main.py endpoints.
Uses an in-memory SQLite database injected via FastAPI's dependency override.
"""
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from backend.database import Base, get_db
from backend.main import app
from backend.models import VehicleEvent  # noqa: F401 — registers table


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def client():
    # StaticPool forces all connections to share one in-memory SQLite database;
    # without it each new connection gets an empty database and loses the schema.
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(bind=engine)
    TestSession = sessionmaker(autocommit=False, autoflush=False, bind=engine)

    def override_get_db():
        db = TestSession()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_get_db
    yield TestClient(app)
    app.dependency_overrides.clear()
    Base.metadata.drop_all(bind=engine)


def _post_event(client, plate="B1234XYZ", direction="entry",
                camera_id="gate-01", vehicle_type="car", confidence=88):
    return client.post("/events", json={
        "camera_id":    camera_id,
        "vehicle_type": vehicle_type,
        "plate_number": plate,
        "direction":    direction,
        "confidence":   confidence,
    })


# ---------------------------------------------------------------------------
# GET /health
# ---------------------------------------------------------------------------

def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


# ---------------------------------------------------------------------------
# POST /events
# ---------------------------------------------------------------------------

def test_create_event_entry(client):
    r = _post_event(client)
    assert r.status_code == 201
    data = r.json()
    assert data["plate_number"] == "B1234XYZ"
    assert data["direction"] == "entry"
    assert data["camera_id"] == "gate-01"
    assert data["vehicle_type"] == "car"
    assert data["confidence"] == 88
    assert "id" in data
    assert "timestamp" in data


def test_create_event_exit(client):
    r = _post_event(client, direction="exit")
    assert r.status_code == 201
    assert r.json()["direction"] == "exit"


def test_create_event_invalid_direction(client):
    r = client.post("/events", json={
        "camera_id": "gate-01", "vehicle_type": "car",
        "plate_number": "B0001", "direction": "sideways",
    })
    assert r.status_code == 422


def test_create_event_optional_fields_null(client):
    r = client.post("/events", json={
        "camera_id": "gate-01", "vehicle_type": "truck",
        "plate_number": "F9900QRS", "direction": "entry",
    })
    assert r.status_code == 201
    data = r.json()
    assert data["confidence"] is None
    assert data["image_path"] is None


def test_create_event_with_image_path(client):
    r = client.post("/events", json={
        "camera_id": "gate-01", "vehicle_type": "car",
        "plate_number": "IMGTEST", "direction": "entry",
        "image_path": "/data/uploads/test.jpg",
    })
    assert r.status_code == 201
    assert r.json()["image_path"] == "/data/uploads/test.jpg"


# ---------------------------------------------------------------------------
# GET /events
# ---------------------------------------------------------------------------

def test_list_events_returns_list(client):
    r = client.get("/events")
    assert r.status_code == 200
    assert isinstance(r.json(), list)


def test_list_events_newest_first(client):
    events = client.get("/events").json()
    timestamps = [e["timestamp"] for e in events]
    assert timestamps == sorted(timestamps, reverse=True)


def test_list_events_limit(client):
    r = client.get("/events?limit=2")
    assert r.status_code == 200
    assert len(r.json()) <= 2


def test_list_events_filter_direction(client):
    r = client.get("/events?direction=entry")
    assert r.status_code == 200
    assert all(e["direction"] == "entry" for e in r.json())


def test_list_events_filter_plate(client):
    _post_event(client, plate="UNIQUEPLATE")
    r = client.get("/events?plate_number=UNIQUEPLATE")
    assert r.status_code == 200
    assert all(e["plate_number"] == "UNIQUEPLATE" for e in r.json())


def test_list_events_filter_camera(client):
    _post_event(client, camera_id="gate-99")
    r = client.get("/events?camera_id=gate-99")
    assert r.status_code == 200
    assert all(e["camera_id"] == "gate-99" for e in r.json())


def test_list_events_invalid_direction_filter(client):
    r = client.get("/events?direction=sideways")
    assert r.status_code == 422


def test_list_events_offset_pagination(client):
    all_events = client.get("/events?limit=1000").json()
    page1 = client.get("/events?limit=2&offset=0").json()
    page2 = client.get("/events?limit=2&offset=2").json()
    ids_p1 = {e["id"] for e in page1}
    ids_p2 = {e["id"] for e in page2}
    assert ids_p1.isdisjoint(ids_p2)


# ---------------------------------------------------------------------------
# GET /summary
# ---------------------------------------------------------------------------

def test_summary_keys(client):
    r = client.get("/summary")
    assert r.status_code == 200
    data = r.json()
    for key in ("total_events", "total_entries", "total_exits",
                "currently_inside", "unique_plates", "events_per_camera"):
        assert key in data, f"missing key: {key}"


def test_summary_currently_inside_non_negative(client):
    data = client.get("/summary").json()
    assert data["currently_inside"] >= 0


def test_summary_events_per_camera_is_dict(client):
    data = client.get("/summary").json()
    assert isinstance(data["events_per_camera"], dict)


# ---------------------------------------------------------------------------
# GET /summary/daily
# ---------------------------------------------------------------------------

def test_summary_daily_returns_list(client):
    r = client.get("/summary/daily")
    assert r.status_code == 200
    assert isinstance(r.json(), list)


def test_summary_daily_item_keys(client):
    _post_event(client, plate="DAILYTEST")
    items = client.get("/summary/daily").json()
    assert len(items) > 0
    for item in items:
        assert "date" in item
        assert "entries" in item
        assert "exits" in item
        assert "total" in item


def test_summary_daily_total_equals_entries_plus_exits(client):
    for item in client.get("/summary/daily").json():
        assert item["total"] == item["entries"] + item["exits"]


def test_summary_daily_newest_first(client):
    items = client.get("/summary/daily").json()
    dates = [i["date"] for i in items]
    assert dates == sorted(dates, reverse=True)


# ---------------------------------------------------------------------------
# CORS headers
# ---------------------------------------------------------------------------

def test_cors_header_present(client):
    r = client.get("/health", headers={"Origin": "http://localhost:3000"})
    assert "access-control-allow-origin" in r.headers
