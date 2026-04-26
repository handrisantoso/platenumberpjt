# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

**platenumberpjt** — a vehicle plate number recognition system using YOLOv8 for detection and OCR for plate reading, with a SQLite backend for vehicle entry records.

## Environment

Copy `.env.example` to `.env` before running:

```
DATABASE_URL=sqlite:///./vehicle_entry.db
YOLO_MODEL_PATH=models/yolov8n.pt
CONFIDENCE_THRESHOLD=0.5
OCR_LANGUAGE=en
UPLOAD_DIR=data/uploads
DEBUG=true
```

## Project Structure

```
platenumberpjt/
  ai/                   # AI/ML components (vehicle_detector.py)
  models/               # YOLO model weights (yolov8n.pt)
  data/uploads/         # Uploaded images for processing
  vehicle_entry.db      # SQLite database (auto-created)
```

## Key Components

- `ai/vehicle_detector.py` — core detection pipeline (YOLOv8 + OCR)
- SQLite DB stores vehicle entry records keyed by plate number
- Images are stored under `data/uploads/` before inference

## Project Rules

- **Inspect before editing** — read the relevant file(s) before making any change.
- **Small changes** — make the minimal change needed; avoid unrelated edits in the same step.
- **Plan first** — explain the approach before writing or modifying code.
- **Syntax check after changes** — run `python -m py_compile <file>` after editing any Python file.
- **No file deletion without permission** — always confirm with the user before deleting any file.
- **Keep modules separate** — each component (detection, OCR, DB, API) lives in its own module; avoid tight coupling between them.
