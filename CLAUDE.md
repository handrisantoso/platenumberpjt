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

# Claude Code Project Rules

You are working as an agentic coding assistant.

## Rules
- Always inspect existing files before editing.
- Create a short plan before implementation.
- Modify only relevant files.
- Do not delete files without permission.
- Run tests or syntax checks after changes.
- Summarize changed files after every task.
- Keep code modular and production-ready.

## Project Stack
- Python 3.11
- YOLO / Ultralytics
- OCR using Tesseract or YOLO OCR
- FastAPI backend
- SQLite database
- Streamlit dashboard

## Agentic Workflow
1. Understand task.
2. Inspect repository.
3. Propose plan.
4. Edit files.
5. Run checks.
6. Summarize changes.
7. Suggest commit message.
