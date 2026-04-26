"""
FastAPI application — Residential Vehicle Entry System.
"""
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import Depends, FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import func
from sqlalchemy.orm import Session

from backend.database import (
    create_tables,
    get_all_events,
    get_db,
    get_summary,
    insert_vehicle_event,
)
from backend.models import VehicleEvent, VehicleEventCreate, VehicleEventOut
from backend.routes import dashboard, entries, vehicles


# ---------------------------------------------------------------------------
# Lifespan — replaces the deprecated @app.on_event("startup")
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    create_tables()
    yield


# ---------------------------------------------------------------------------
# App + middleware
# ---------------------------------------------------------------------------

app = FastAPI(
    title="Residential Vehicle Entry System",
    description="Vehicle plate detection and gate entry/exit tracking.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Existing routers kept for backward compatibility
app.include_router(vehicles.router,  prefix="/vehicles",  tags=["vehicles"])
app.include_router(entries.router,   prefix="/entries",   tags=["entries"])
app.include_router(dashboard.router, prefix="/dashboard", tags=["dashboard"])


# ---------------------------------------------------------------------------
# System
# ---------------------------------------------------------------------------

@app.get("/health", tags=["system"])
def health():
    """Liveness probe."""
    return {"status": "ok"}


# ---------------------------------------------------------------------------
# Events — vehicle_events table
# ---------------------------------------------------------------------------

@app.post("/events", response_model=VehicleEventOut, status_code=201, tags=["events"])
def create_event(payload: VehicleEventCreate, db: Session = Depends(get_db)):
    """
    Log a new vehicle event (produced by the AI pipeline or submitted manually).

    - **direction**: must be `"entry"` or `"exit"`
    - **confidence**: OCR confidence 0–100 (optional)
    - **timestamp**: UTC datetime; defaults to server time when omitted
    """
    if payload.direction not in ("entry", "exit"):
        raise HTTPException(status_code=422, detail="direction must be 'entry' or 'exit'")

    return insert_vehicle_event(
        db,
        camera_id=payload.camera_id,
        vehicle_type=payload.vehicle_type,
        plate_number=payload.plate_number,
        direction=payload.direction,
        confidence=payload.confidence,
        image_path=payload.image_path,
        timestamp=payload.timestamp,
    )


@app.get("/events", response_model=list[VehicleEventOut], tags=["events"])
def list_events(
    limit:        int           = Query(100, ge=1, le=1000, description="Max rows to return"),
    offset:       int           = Query(0,   ge=0,          description="Rows to skip"),
    plate_number: Optional[str] = Query(None, description="Filter by plate number"),
    camera_id:    Optional[str] = Query(None, description="Filter by camera/gate ID"),
    direction:    Optional[str] = Query(None, description="Filter by direction: entry or exit"),
    db: Session = Depends(get_db),
):
    """
    List vehicle events, newest first.
    Supports pagination (`limit` / `offset`) and optional filters.
    """
    if direction is not None and direction not in ("entry", "exit"):
        raise HTTPException(status_code=422, detail="direction must be 'entry' or 'exit'")

    return get_all_events(
        db,
        limit=limit,
        offset=offset,
        plate_number=plate_number,
        camera_id=camera_id,
        direction=direction,
    )


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------

@app.get("/summary", tags=["summary"])
def summary(db: Session = Depends(get_db)):
    """
    Aggregate statistics for the dashboard.

    Returns:
    - `total_events`, `total_entries`, `total_exits`
    - `currently_inside` (entries − exits, clamped to 0)
    - `unique_plates`
    - `events_per_camera` dict
    """
    return get_summary(db)


@app.get("/summary/daily", tags=["summary"])
def summary_daily(db: Session = Depends(get_db)):
    """
    Per-day breakdown of entry and exit counts, newest day first.

    Each item contains: `date` (YYYY-MM-DD), `entries`, `exits`, `total`.

    Note: uses SQLite's `strftime` — not portable to other databases.
    """
    rows = (
        db.query(
            func.strftime("%Y-%m-%d", VehicleEvent.timestamp).label("date"),
            VehicleEvent.direction,
            func.count(VehicleEvent.id).label("count"),
        )
        .group_by(
            func.strftime("%Y-%m-%d", VehicleEvent.timestamp),
            VehicleEvent.direction,
        )
        .order_by(func.strftime("%Y-%m-%d", VehicleEvent.timestamp).desc())
        .all()
    )

    daily: dict = {}
    for date, direction, count in rows:
        if date not in daily:
            daily[date] = {"date": date, "entries": 0, "exits": 0, "total": 0}
        if direction == "entry":
            daily[date]["entries"] += count
        elif direction == "exit":
            daily[date]["exits"] += count
        daily[date]["total"] += count

    return sorted(daily.values(), key=lambda x: x["date"], reverse=True)
