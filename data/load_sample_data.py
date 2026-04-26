"""
Load sample_events.csv into the vehicle_events SQLite table.

Usage:
    python data/load_sample_data.py               # load defaults
    python data/load_sample_data.py --clear       # wipe table first, then load
    python data/load_sample_data.py --csv path/to/other.csv

The script adds the project root to sys.path automatically so backend imports
work regardless of where the script is invoked from.
"""
import argparse
import csv
import sys
from datetime import datetime
from pathlib import Path

# Ensure project root is on the path when the script is run directly
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.database import SessionLocal, create_tables  # noqa: E402
from backend.database import insert_vehicle_event          # noqa: E402


DEFAULT_CSV = PROJECT_ROOT / "data" / "sample_events.csv"


def _parse_args():
    parser = argparse.ArgumentParser(description="Load sample vehicle events into SQLite.")
    parser.add_argument(
        "--csv",
        default=str(DEFAULT_CSV),
        help=f"Path to the CSV file (default: {DEFAULT_CSV})",
    )
    parser.add_argument(
        "--clear",
        action="store_true",
        help="Delete all existing rows from vehicle_events before loading.",
    )
    return parser.parse_args()


def _clear_table(db) -> int:
    from backend.models import VehicleEvent
    deleted = db.query(VehicleEvent).delete()
    db.commit()
    return deleted


def _parse_confidence(raw: str):
    stripped = raw.strip()
    return int(stripped) if stripped else None


def _parse_image_path(raw: str):
    stripped = raw.strip()
    return stripped if stripped else None


def load(csv_path: str, clear: bool = False) -> int:
    """
    Read csv_path and insert every row into vehicle_events.

    Returns the number of rows inserted.
    """
    create_tables()

    csv_file = Path(csv_path)
    if not csv_file.is_file():
        print(f"ERROR: CSV file not found: {csv_path}", file=sys.stderr)
        sys.exit(1)

    db = SessionLocal()
    try:
        if clear:
            deleted = _clear_table(db)
            print(f"Cleared {deleted} existing row(s) from vehicle_events.")

        count = 0
        with csv_file.open(newline="", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                insert_vehicle_event(
                    db,
                    timestamp=datetime.fromisoformat(row["timestamp"]),
                    camera_id=row["camera_id"].strip(),
                    vehicle_type=row["vehicle_type"].strip(),
                    plate_number=row["plate_number"].strip(),
                    direction=row["direction"].strip(),
                    confidence=_parse_confidence(row.get("confidence", "")),
                    image_path=_parse_image_path(row.get("image_path", "")),
                )
                count += 1
                print(".", end="", flush=True)

        print()  # newline after dots
        return count
    finally:
        db.close()


def main():
    args = _parse_args()
    n = load(csv_path=args.csv, clear=args.clear)
    print(f"Loaded {n} row(s) into vehicle_events.")


if __name__ == "__main__":
    main()
