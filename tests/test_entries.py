"""
Tests for entry/exit event routes.
Uses an in-memory SQLite database so runs are fully isolated.
"""
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from backend.database import Base, get_db
from backend.main import app
from backend.models import EntryEvent  # noqa: F401 — registers table with Base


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


def test_log_entry_event(client):
    resp = client.post("/entries/", json={"plate_number": "B0001ZZ", "direction": "entry"})
    assert resp.status_code == 201
    assert resp.json()["direction"] == "entry"


def test_log_exit_event(client):
    resp = client.post("/entries/", json={"plate_number": "B0001ZZ", "direction": "exit"})
    assert resp.status_code == 201


def test_invalid_direction(client):
    resp = client.post("/entries/", json={"plate_number": "B0001ZZ", "direction": "sideways"})
    assert resp.status_code == 422


def test_list_events(client):
    resp = client.get("/entries/")
    assert resp.status_code == 200
    assert isinstance(resp.json(), list)
