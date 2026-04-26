# Residential Vehicle Entry System

Automatic gate management system for residential complexes. A camera feed is processed by a
YOLOv8 detection model to locate vehicles, pytesseract reads the license plate, and a virtual
line tracker determines entry vs. exit direction. Events are stored in SQLite and surfaced
through a FastAPI backend and Streamlit dashboard.

---

## System Architecture

```
Camera / Video Frame
        │
        ▼
┌───────────────────┐
│  vehicle_detector │  YOLOv8 → bounding boxes (car, motorcycle, bicycle, truck)
└────────┬──────────┘
         │  crops
         ▼
┌───────────────────┐
│    plate_ocr      │  pytesseract → plate_number + confidence
└────────┬──────────┘
         │  plate + vehicle_type + bbox
         ▼
┌───────────────────┐
│     tracker       │  virtual line crossing → direction (entry / exit)
│                   │  deduplication: same plate + same direction within 30 s → suppressed
└────────┬──────────┘
         │  TrackEvent
         ▼
┌───────────────────┐
│   backend/main    │  FastAPI  POST /events → SQLite vehicle_events table
└────────┬──────────┘
         │
         ▼
┌───────────────────┐
│  dashboard/app    │  Streamlit → reads GET /events, GET /summary, GET /summary/daily
└───────────────────┘
```

**Mock mode**: both `vehicle_detector` and `plate_ocr` auto-fall back to deterministic mock
output when the YOLO weights or Tesseract binary are absent. Set `MOCK_DETECTOR=true` or
`MOCK_OCR=true` to force mock mode.

---

## Folder Structure

```
platenumberpjt/
├── ai/
│   ├── vehicle_detector.py   # YOLOv8 detection pipeline (+ mock fallback)
│   ├── plate_ocr.py          # pytesseract OCR pipeline (+ mock fallback)
│   └── tracker.py            # virtual-line crossing + deduplication
├── backend/
│   ├── main.py               # FastAPI app, lifespan, all routes
│   ├── database.py           # SQLAlchemy engine, session, CRUD helpers
│   ├── models.py             # ORM models + Pydantic schemas
│   └── routes/
│       ├── vehicles.py       # CRUD — registered vehicle registry
│       ├── entries.py        # entry/exit event log + image upload stub
│       └── dashboard.py      # legacy summary endpoints
├── dashboard/
│   └── app.py                # Streamlit dashboard (API-first, CSV fallback)
├── data/
│   ├── sample_events.csv     # 42-row sample dataset (3 cameras, 3 days)
│   ├── load_sample_data.py   # CLI loader: reads CSV → inserts into SQLite
│   ├── sample_images/        # placeholder images referenced by sample CSV
│   └── uploads/              # images saved by POST /entries/upload
├── models/                   # place yolov8n.pt here
├── tests/
│   ├── test_vehicles.py
│   ├── test_entries.py
│   ├── test_main.py
│   ├── test_database.py
│   ├── test_vehicle_detector.py
│   ├── test_plate_ocr.py
│   ├── test_tracker.py
│   └── test_tracker_full.py
├── .env.example
├── requirements.txt
└── CLAUDE.md
```

---

## Installation

### Prerequisites

| Tool | Minimum version | Notes |
|------|----------------|-------|
| Python | 3.10 | f-strings + `match` syntax used |
| Tesseract OCR | 4.x | `sudo apt install tesseract-ocr` (Ubuntu) |
| YOLO weights | — | `yolov8n.pt` (optional — mock mode works without it) |

### Steps

```bash
# 1. Clone and enter the project
git clone <repo-url>
cd platenumberpjt

# 2. Create a virtual environment
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

# 3. Install Python dependencies
pip install -r requirements.txt

# 4. Copy and edit the environment file
cp .env.example .env
# Edit .env if your paths differ from the defaults

# 5. (Optional) Download YOLOv8 nano weights
#    Place yolov8n.pt inside the models/ directory.
#    Without it, the detector runs in mock mode automatically.
```

`.env` defaults (no changes needed for a quick start):

```
DATABASE_URL=sqlite:///./vehicle_entry.db
YOLO_MODEL_PATH=models/yolov8n.pt
CONFIDENCE_THRESHOLD=0.5
OCR_LANGUAGE=en
UPLOAD_DIR=data/uploads
API_BASE_URL=http://localhost:8000
DEBUG=true
```

---

## How to Run the Backend

```bash
# Development server with auto-reload
uvicorn backend.main:app --reload

# Production (multiple workers)
uvicorn backend.main:app --host 0.0.0.0 --port 8000 --workers 4
```

The API auto-creates the SQLite database and all tables on first startup.

Interactive docs: `http://localhost:8000/docs`
ReDoc: `http://localhost:8000/redoc`

### Load sample data (optional)

```bash
# Load the bundled 42-row CSV into vehicle_events
python data/load_sample_data.py

# Wipe the table first, then reload
python data/load_sample_data.py --clear

# Load a custom CSV
python data/load_sample_data.py --csv path/to/other.csv
```

---

## How to Run the Dashboard

The dashboard requires the backend to be running for live data. Without it, it falls back to
reading `data/sample_events.csv` directly.

```bash
streamlit run dashboard/app.py
```

Opens at `http://localhost:8501`. The dashboard shows:

- KPI row — total events, entries, exits, vehicles currently inside
- Vehicle type breakdown (bar chart) + recent unique plates
- Latest events table with direction colour-coding

---

## How to Run Detection

The AI pipeline can be used standalone from Python or wired into a live camera loop.

### Standalone usage

```python
from ai.vehicle_detector import detect
from ai.plate_ocr import recognize_plate
from ai.tracker import Tracker, VirtualLine
import cv2

# Build a tracker for one camera
line = VirtualLine.from_frame_width(frame_width=1280, entry_side="left")
tracker = Tracker(camera_id="CAM-MAIN", virtual_line=line, dedup_window=30)

cap = cv2.VideoCapture(0)           # or a video file path
while True:
    ret, frame = cap.read()
    if not ret:
        break

    detections = detect(frame)
    for det in detections:
        x1, y1, x2, y2 = det.bbox
        crop = frame[y1:y2, x1:x2]
        plate_number, confidence = recognize_plate(crop)

        events = tracker.process(
            plate_number=plate_number,
            vehicle_type=det.class_name,
            bbox=det.bbox,
            confidence=confidence,
        )
        for event in events:
            print(event)            # or POST to /events

cap.release()
```

### Mock mode (no camera, no model weights)

```bash
MOCK_DETECTOR=true MOCK_OCR=true python your_script.py
```

Both modules emit a `UserWarning` once on first call to signal that mock mode is active.

---

## API Endpoints

### System

| Method | Path | Description |
|--------|------|-------------|
| GET | `/health` | Liveness probe — returns `{"status": "ok"}` |

### Vehicle Registry (`/vehicles`)

| Method | Path | Description |
|--------|------|-------------|
| GET | `/vehicles/` | List all registered vehicles |
| POST | `/vehicles/` | Register a new vehicle (409 if duplicate plate) |
| GET | `/vehicles/{plate_number}` | Get one vehicle by plate |
| DELETE | `/vehicles/{plate_number}` | Remove a vehicle registration |

### Vehicle Events (`/events`) — AI pipeline output

| Method | Path | Description |
|--------|------|-------------|
| POST | `/events` | Log a new vehicle event (produced by tracker or manual) |
| GET | `/events` | List events — supports `limit`, `offset`, `plate_number`, `camera_id`, `direction` filters |

### Summary

| Method | Path | Description |
|--------|------|-------------|
| GET | `/summary` | Aggregate stats: total events, entries, exits, inside count, unique plates, per-camera breakdown |
| GET | `/summary/daily` | Per-day breakdown (entries / exits / total), newest day first |

### Legacy Entry Log (`/entries`)

| Method | Path | Description |
|--------|------|-------------|
| GET | `/entries/` | List raw entry/exit events (legacy table) |
| POST | `/entries/` | Manually log an entry/exit event |
| GET | `/entries/{plate_number}` | Events for a specific plate |
| POST | `/entries/upload` | Upload image + auto-detect _(stub — returns 501)_ |

### Legacy Dashboard (`/dashboard`)

| Method | Path | Description |
|--------|------|-------------|
| GET | `/dashboard/summary` | Registered vehicle count + entry/exit totals |
| GET | `/dashboard/recent` | Last N events (default 10) |

---

## Running Tests

```bash
# All tests (uses in-memory SQLite — no real database touched)
pytest tests/ -v

# One module
pytest tests/test_main.py -v

# With coverage
pytest tests/ --cov=backend --cov=ai --cov-report=term-missing
```

All tests run fully isolated using an in-memory SQLite database with `StaticPool`. No
`vehicle_entry.db` is created or modified during test runs.

---

## Future Improvements

- **Wire `/entries/upload`** — connect the 501-stub endpoint to `ai.vehicle_detector` +
  `ai.plate_ocr` so image uploads trigger the full detection pipeline automatically.
- **Live camera integration** — add a background worker that reads from an RTSP stream and
  feeds frames into the detection pipeline.
- **Multi-camera support** — one `Tracker` instance per camera ID; route events to the same
  `/events` endpoint with different `camera_id` values.
- **Today-only filter in `/dashboard/summary`** — the legacy route still counts all-time
  entries/exits; narrow it to the current calendar day.
- **Replace SQLite with PostgreSQL** — `DATABASE_URL` is already configurable via `.env`;
  the `strftime` call in `GET /summary/daily` would need to change to `DATE_TRUNC`.
- **Authentication** — add OAuth2/JWT to protect write endpoints before exposing the API
  externally.
- **Alert system** — push a notification when an unregistered plate is detected (plate not
  in the `vehicles` table).
- **Plate image thumbnails** — store cropped plate images alongside `image_path` and serve
  them from the dashboard.
- **Export** — add a `GET /events/export.csv` endpoint for gate-log reporting.
