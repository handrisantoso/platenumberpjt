"""
Tests for vehicle registration routes.
Uses an in-memory SQLite database so runs are fully isolated.
"""
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from backend.database import Base, get_db
from backend.main import app
from backend.models import Vehicle  # noqa: F401 — registers table with Base


@pytest.fixture(scope="module")
def client():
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


def test_health(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"


def test_register_and_get_vehicle(client):
    payload = {
        "plate_number": "TEST001",
        "owner_name": "Test Owner",
        "unit_number": "A-01",
        "vehicle_type": "car",
    }
    resp = client.post("/vehicles/", json=payload)
    assert resp.status_code == 201
    assert resp.json()["plate_number"] == "TEST001"

    resp = client.get("/vehicles/TEST001")
    assert resp.status_code == 200


def test_duplicate_registration(client):
    payload = {"plate_number": "DUPE999"}
    client.post("/vehicles/", json=payload)
    resp = client.post("/vehicles/", json=payload)
    assert resp.status_code == 409
