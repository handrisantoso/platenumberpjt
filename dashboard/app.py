"""
Streamlit dashboard for the Residential Vehicle Entry System.

Data source priority:
  1. FastAPI at API_BASE_URL (default: http://localhost:8000)
  2. Fallback: data/sample_events.csv

Run with:
    streamlit run dashboard/app.py
"""
import os
from datetime import date
from pathlib import Path
from typing import Optional

import pandas as pd
import requests
import streamlit as st

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

API_BASE  = os.getenv("API_BASE_URL", "http://localhost:8000")
CSV_PATH  = Path(__file__).parent.parent / "data" / "sample_events.csv"

VEHICLE_ICONS = {"car": "🚗", "motorcycle": "🏍️", "bicycle": "🚲", "truck": "🚛"}

st.set_page_config(
    page_title="Vehicle Entry Dashboard",
    page_icon="🚗",
    layout="wide",
)


# ---------------------------------------------------------------------------
# Data loading (cached)
# ---------------------------------------------------------------------------

@st.cache_data(ttl=10)
def _fetch_api_events() -> Optional[pd.DataFrame]:
    """Pull up to 1 000 events from the API. Returns None on any connection error."""
    try:
        r = requests.get(f"{API_BASE}/events?limit=1000", timeout=3)
        if r.ok:
            data = r.json()
            df = pd.DataFrame(data) if data else pd.DataFrame()
            if not df.empty:
                df["timestamp"] = pd.to_datetime(df["timestamp"])
            return df
    except requests.RequestException:
        pass
    return None


@st.cache_data(ttl=10)
def _fetch_api_summary() -> Optional[dict]:
    try:
        r = requests.get(f"{API_BASE}/summary", timeout=3)
        return r.json() if r.ok else None
    except requests.RequestException:
        return None


@st.cache_data
def _load_csv() -> pd.DataFrame:
    if not CSV_PATH.exists():
        return pd.DataFrame()
    df = pd.read_csv(CSV_PATH)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df


def _summary_from_df(df: pd.DataFrame) -> dict:
    """Compute summary stats from a local DataFrame (CSV fallback)."""
    if df.empty:
        return {
            "total_events": 0, "total_entries": 0, "total_exits": 0,
            "currently_inside": 0, "unique_plates": 0, "events_per_camera": {},
        }
    entries = int((df["direction"] == "entry").sum())
    exits   = int((df["direction"] == "exit").sum())
    return {
        "total_events":      len(df),
        "total_entries":     entries,
        "total_exits":       exits,
        "currently_inside":  max(entries - exits, 0),
        "unique_plates":     int(df["plate_number"].nunique()),
        "events_per_camera": df.groupby("camera_id").size().to_dict(),
    }


# ---------------------------------------------------------------------------
# Metric helpers
# ---------------------------------------------------------------------------

def _today_stats(df: pd.DataFrame, ref_date: date) -> dict:
    today_df = df[df["timestamp"].dt.date == ref_date] if not df.empty else df
    return {
        "vehicles": int(today_df["plate_number"].nunique()),
        "in":       int((today_df["direction"] == "entry").sum()),
        "out":      int((today_df["direction"] == "exit").sum()),
    }


def _type_counts(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(columns=["vehicle_type", "count"])
    return (
        df.groupby("vehicle_type")
        .size()
        .reset_index(name="count")
        .sort_values("count", ascending=False)
    )


def _recent_plates(df: pd.DataFrame, n: int = 10) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame()
    cols = [c for c in ["plate_number", "vehicle_type", "direction", "camera_id", "timestamp"] if c in df.columns]
    return (
        df.sort_values("timestamp", ascending=False)
        .drop_duplicates(subset="plate_number")
        .head(n)[cols]
        .reset_index(drop=True)
    )


# ---------------------------------------------------------------------------
# Sidebar — data source + controls
# ---------------------------------------------------------------------------

with st.sidebar:
    st.title("⚙️ Settings")

    api_events  = _fetch_api_events()
    api_summary = _fetch_api_summary()
    api_ok      = api_events is not None and api_summary is not None

    if api_ok:
        st.success("✅ API connected")
        df      = api_events
        summary = api_summary
        # Default to today when API is live
        default_date = date.today()
    else:
        st.warning("⚠️ API offline — using sample CSV")
        df      = _load_csv()
        summary = _summary_from_df(df)
        # Default to latest date in CSV so sample data is always visible
        default_date = df["timestamp"].dt.date.max() if not df.empty else date.today()

    st.divider()
    st.subheader("📅 Date filter")
    selected_date = st.date_input("Show stats for", value=default_date)

    st.divider()
    if st.button("🔄 Refresh data"):
        st.cache_data.clear()
        st.rerun()

    st.caption(f"Source: {'FastAPI' if api_ok else 'sample_events.csv'}")


# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------

st.title("🚗 Residential Vehicle Entry System")
st.caption(
    f"Date: **{selected_date}** &nbsp;|&nbsp; "
    f"Source: {'🟢 FastAPI' if api_ok else '🟡 Sample CSV (offline)'}"
)
st.divider()


# ---------------------------------------------------------------------------
# Section 1 — KPI cards
# ---------------------------------------------------------------------------

tstats = _today_stats(df, selected_date)

c1, c2, c3, c4 = st.columns(4)
c1.metric("🚗 Vehicles Today",   tstats["vehicles"])
c2.metric("🟢 IN Today",         tstats["in"])
c3.metric("🔴 OUT Today",        tstats["out"])
c4.metric("📍 Currently Inside", summary.get("currently_inside", 0))

st.divider()


# ---------------------------------------------------------------------------
# Section 2 — Vehicle type breakdown + Recent plates
# ---------------------------------------------------------------------------

left_col, right_col = st.columns([1, 1])

with left_col:
    st.subheader("🔢 Count by Vehicle Type")
    tc = _type_counts(df)
    if tc.empty:
        st.info("No events to display.")
    else:
        # Bar chart with emoji labels
        chart_df = tc.copy()
        chart_df["label"] = chart_df["vehicle_type"].map(
            lambda t: f"{VEHICLE_ICONS.get(t, '🚘')} {t.capitalize()}"
        )
        st.bar_chart(chart_df.set_index("label")["count"], use_container_width=True)

        # Summary table below the chart
        tc["Type"] = tc["vehicle_type"].map(
            lambda t: f"{VEHICLE_ICONS.get(t, '🚘')} {t.capitalize()}"
        )
        st.dataframe(
            tc[["Type", "count"]].rename(columns={"count": "Events"}),
            hide_index=True,
            use_container_width=True,
        )

with right_col:
    st.subheader("🔖 Recent Plate Numbers")
    rp = _recent_plates(df, n=10)
    if rp.empty:
        st.info("No plates recorded.")
    else:
        for _, row in rp.iterrows():
            icon    = VEHICLE_ICONS.get(str(row.get("vehicle_type", "")), "🚘")
            badge   = "🟢 IN" if row.get("direction") == "entry" else "🔴 OUT"
            ts      = row["timestamp"].strftime("%b %d  %H:%M") if "timestamp" in row.index else ""
            cam     = row.get("camera_id", "")
            st.markdown(
                f"{icon} &nbsp; **`{row['plate_number']}`** "
                f"&nbsp; {badge} &nbsp; `{cam}` &nbsp; *{ts}*"
            )

st.divider()


# ---------------------------------------------------------------------------
# Section 3 — Latest events table
# ---------------------------------------------------------------------------

st.subheader("📋 Latest Events")

if df.empty:
    st.info("No events to display.")
else:
    display_cols = ["timestamp", "plate_number", "vehicle_type", "direction", "camera_id", "confidence"]
    present = [c for c in display_cols if c in df.columns]
    latest  = df.sort_values("timestamp", ascending=False).head(20)[present].copy()

    latest["timestamp"] = latest["timestamp"].dt.strftime("%Y-%m-%d %H:%M")

    def _dir_color(val: str) -> str:
        if val == "entry":
            return "color: #27ae60; font-weight: bold"
        if val == "exit":
            return "color: #e74c3c; font-weight: bold"
        return ""

    styled = latest.style.map(_dir_color, subset=["direction"])
    st.dataframe(styled, use_container_width=True, hide_index=True)
