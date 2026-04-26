"""
Dashboard summary routes — aggregated stats for the frontend.
"""
from fastapi import APIRouter, Depends
from sqlalchemy import func
from sqlalchemy.orm import Session

from backend.database import get_db
from backend.models import EntryEvent, Vehicle

router = APIRouter()


@router.get("/summary")
def get_summary(db: Session = Depends(get_db)):
    total_vehicles = db.query(func.count(Vehicle.id)).scalar()
    total_entries = db.query(func.count(EntryEvent.id)).filter(EntryEvent.direction == "entry").scalar()
    total_exits = db.query(func.count(EntryEvent.id)).filter(EntryEvent.direction == "exit").scalar()
    currently_inside = total_entries - total_exits

    return {
        "registered_vehicles": total_vehicles,
        "total_entries_today": total_entries,  # TODO: filter by today
        "total_exits_today": total_exits,
        "currently_inside": max(currently_inside, 0),
    }


@router.get("/recent")
def recent_events(limit: int = 10, db: Session = Depends(get_db)):
    events = (
        db.query(EntryEvent)
        .order_by(EntryEvent.timestamp.desc())
        .limit(limit)
        .all()
    )
    return [
        {
            "id": e.id,
            "plate_number": e.plate_number,
            "direction": e.direction,
            "timestamp": e.timestamp.isoformat(),
        }
        for e in events
    ]
