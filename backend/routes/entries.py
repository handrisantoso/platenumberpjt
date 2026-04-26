"""
Routes for vehicle entry/exit events, including image upload + detection trigger.
"""
from fastapi import APIRouter, Depends, HTTPException, UploadFile, File
from sqlalchemy.orm import Session

from backend.database import get_db
from backend.models import EntryEvent, EntryEventCreate, EntryEventOut

router = APIRouter()


@router.get("/", response_model=list[EntryEventOut])
def list_events(limit: int = 50, db: Session = Depends(get_db)):
    return db.query(EntryEvent).order_by(EntryEvent.timestamp.desc()).limit(limit).all()


@router.post("/", response_model=EntryEventOut, status_code=201)
def log_event(payload: EntryEventCreate, db: Session = Depends(get_db)):
    if payload.direction not in ("entry", "exit"):
        raise HTTPException(status_code=422, detail="direction must be 'entry' or 'exit'")
    event = EntryEvent(**payload.model_dump())
    db.add(event)
    db.commit()
    db.refresh(event)
    return event


@router.post("/upload", response_model=EntryEventOut, status_code=201)
async def upload_and_detect(
    direction: str,
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
):
    """
    Accept an image, run YOLO + OCR detection, and log the resulting event.
    Detection pipeline is stubbed — wire to ai.vehicle_detector when ready.
    """
    # TODO: save file to data/uploads/, call ai.vehicle_detector.detect(path)
    raise HTTPException(status_code=501, detail="Detection pipeline not yet wired")


@router.get("/{plate_number}", response_model=list[EntryEventOut])
def events_for_plate(plate_number: str, db: Session = Depends(get_db)):
    return (
        db.query(EntryEvent)
        .filter(EntryEvent.plate_number == plate_number)
        .order_by(EntryEvent.timestamp.desc())
        .all()
    )
