# -*- coding: utf-8 -*-
"""
Step 7: build the dashboard data from the outputs of steps 3-5.

Run it on your computer after pcpa_v4_tcas_ta.py (step 3) and
pcpa_postprocess_steps4and5.py version (8) (steps 4+5). It reads

    POSTPROCESS_DIR/pcpa_event_report_<start>_to_<end>.csv   (one row per encounter, 4 metrics)
    RESULTS_ROOT/<day>/*_AIRBORNE_PCPA_ROWS.csv                (the 5 s points of every encounter)
    CLEANED_ROOT/.../<day>/*SEGMENTED.parquet                  (full tracks, for the flight paths)

and writes a small, self-contained data folder for the dashboard:

    dashboard/data/<AIRPORT>/events.parquet       one row per encounter (+ roles, geometry, encounter type)
    dashboard/data/<AIRPORT>/tracks.parquet       both aircraft, +/- TRACK_WINDOW_MIN around each encounter
    dashboard/data/<AIRPORT>/points.parquet       the 5 s PCPA / proximity points of each encounter
    dashboard/data/<AIRPORT>/meta.json            date range, settings, when it was built

Only the data folder is needed online (GitHub / Hugging Face), not your raw files.

Usage:  python prepare_dashboard_data.py            (uses the SETTINGS below)
"""
import json
import math
import re
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

# =============================================================================
# SETTINGS
# =============================================================================
RESULTS_ROOT = Path(r"C:\Flight Raw Data\Chicago\Results for 2026\2025-08_2025-11 with TCAS-TA Rules")   # step 3 output (day folders)
POSTPROCESS_DIR = RESULTS_ROOT / "postprocess"                                     # steps 4+5 output
CLEANED_ROOT = Path(r"C:\Flight Raw Data\Chicago Extra\Clean Dataset 2026\2025-08_2025-11")   # cleaned day files (tracks)
EVENT_REPORT = None      # None = newest pcpa_event_report_*.csv in POSTPROCESS_DIR, or give a file path
START_DATE, END_DATE = "2025-08-01", "2026-11-30"    # inclusive; only used for the "v3" source

# Which results to read:
#   "ta" : pcpa_v4_tcas_ta.py + steps 4+5 version (8)  -> all 4 metrics (event report + real proximity)
#   "v3" : the older PCPA v3 results + steps 4+5 version (5)/(6): the day folders' *_AIRBORNE_PCPA_ROWS.csv.
#          Only the PROJECTED metrics exist there, with the v3 fixed boxes:
#            TCAS projected = det_pcpa1_indicator (30 s, 0.35 NM, 850 ft)
#            NMAC projected = is_risky_xsmall      (30 s, 500 ft, 100 ft)
#          The proximity metrics are shown as "not available" in the dashboard.
SOURCE = "ta"

AIRPORT = "ORD"                          # folder name in dashboard/data/ (one folder per airport)
AIRPORT_ICAO = "KORD"
AIRPORT_LAT, AIRPORT_LON = 41.9786, -87.9048
MAX_DIST_NM = None                       # keep only encounters within this distance of the airport; None = all
OUT_DIR = Path(__file__).resolve().parent / "data" / AIRPORT

# Flight paths shown in the dashboard: None = the FULL flight segment of both aircraft (as in the cleaned
# file); a number = only that many minutes before and after the encounter (smaller data file).
TRACK_WINDOW_MIN = None
STEP_SEC = 5.0

AIRLINE_CALLSIGN_REGEX = r"^[A-Z]{3}[0-9][A-Z0-9]*$"
# heading difference -> lateral geometry
HEAD_ON_MIN_DEG = 135.0
CROSSING_MIN_DEG = 45.0
LEVEL_MAX_FPM = 300.0                    # |climb rate| below this = level


# =============================================================================
METRICS = ["nmac_prox", "nmac_proj", "tcas_prox", "tcas_proj"]
_CLEANED_INDEX = None
ROLE_FILL = {}


def newest_report() -> Path:
    if EVENT_REPORT is not None:
        return Path(EVENT_REPORT)
    files = sorted(Path(POSTPROCESS_DIR).glob("pcpa_event_report_*.csv"), key=lambda p: p.stat().st_mtime)
    if not files:
        raise SystemExit(f"No pcpa_event_report_*.csv in {POSTPROCESS_DIR}. Run steps 4+5 (version 8) first.")
    return files[-1]


def role_group(role) -> str:
    r = str(role).lower()
    if "arrival" in r:
        return "Arrival"
    if "departure" in r:
        return "Departure"
    if "enroute" in r or "en route" in r:
        return "En route"
    return "Unknown"


def role_airport(role) -> str:
    r = str(role).strip()
    if role_group(r) in ("Arrival", "Departure"):
        return r.split()[0].upper()
    return ""


def is_airline(op) -> bool:
    return isinstance(op, str) and op not in ("", "GA / other", "nan")


def lateral_geometry(hd) -> str:
    if pd.isna(hd):
        return "Unknown"
    hd = abs(float(hd)) % 360
    hd = 360 - hd if hd > 180 else hd
    if hd >= HEAD_ON_MIN_DEG:
        return "Head-on"
    if hd >= CROSSING_MIN_DEG:
        return "Crossing"
    return "Converging / overtaking"


def vertical_state(rate_fpm) -> str:
    if pd.isna(rate_fpm):
        return "?"
    if rate_fpm > LEVEL_MAX_FPM:
        return "climbing"
    if rate_fpm < -LEVEL_MAX_FPM:
        return "descending"
    return "level"


def find_cleaned_file(day: str):
    """Cleaned day file: a *SEGMENTED.parquet/csv in a folder named like the day, or with the date in its name."""
    global _CLEANED_INDEX
    if CLEANED_ROOT is None or not Path(CLEANED_ROOT).exists():
        return None
    if _CLEANED_INDEX is None:
        _CLEANED_INDEX = {}
        for pat in ("*SEGMENTED.csv", "*SEGMENTED.parquet"):      # parquet wins when both exist
            for p in Path(CLEANED_ROOT).rglob(pat):
                _CLEANED_INDEX[p.parent.name[:10]] = p
                m = re.search(r"(20\d{2})-?(\d{2})-?(\d{2})", p.name)
                if m:
                    _CLEANED_INDEX.setdefault(f"{m.group(1)}-{m.group(2)}-{m.group(3)}", p)
        print(f"  cleaned files found under {CLEANED_ROOT}: {len(_CLEANED_INDEX)} days")
    return _CLEANED_INDEX.get(day)


def load_points(days: set) -> pd.DataFrame:
    frames = []
    if not Path(RESULTS_ROOT).exists():
        return pd.DataFrame()
    for f in sorted(Path(RESULTS_ROOT).rglob("*_AIRBORNE_PCPA_ROWS.csv")):
        if f.parent.name[:10] not in days:
            continue
        cols = ["timestamp", "flight_pair_id", "lat_1", "lon_1", "lat_2", "lon_2", "altitude_1", "altitude_2",
                "dL_nm", "dZ_ft", "tCPA", "Current Lateral", "Current Vertical",
                "m_nmac_prox", "m_nmac_proj", "m_tcas_prox", "m_tcas_proj"]
        d = pd.read_csv(f, usecols=lambda c: c in cols, low_memory=False)
        if d.empty or "m_tcas_proj" not in d.columns:
            continue
        d = d[d[[c for c in d.columns if c.startswith("m_")]].fillna(0).sum(axis=1) > 0]
        d["event_id"] = f.parent.name + "|" + d["flight_pair_id"].astype(str)
        frames.append(d.drop(columns=["flight_pair_id"]))
    if not frames:
        return pd.DataFrame()
    p = pd.concat(frames, ignore_index=True)
    p["timestamp"] = pd.to_datetime(p["timestamp"], errors="coerce")
    return p.rename(columns={"Current Lateral": "current_lateral_nm", "Current Vertical": "current_vertical_ft",
                             "m_nmac_prox": "nmac_prox", "m_nmac_proj": "nmac_proj",
                             "m_tcas_prox": "tcas_prox", "m_tcas_proj": "tcas_proj"})


def load_tracks(ev: pd.DataFrame) -> pd.DataFrame:
    if CLEANED_ROOT is None or not Path(CLEANED_ROOT).exists():
        print(f"  CLEANED_ROOT not found ({CLEANED_ROOT}): no flight paths will be shown in the dashboard.")
        return pd.DataFrame()
    w = pd.Timedelta(minutes=TRACK_WINDOW_MIN) if TRACK_WINDOW_MIN is not None else None
    out, missing_days = [], []
    n_days = ev["date"].nunique()
    for k_day, (day, grp) in enumerate(ev.groupby(ev["event_id"].astype(str).str[:10]), 1):
        if k_day % 25 == 0 or k_day == n_days:
            print(f"  flight paths: day {k_day}/{n_days}")
        cf = find_cleaned_file(day)
        if cf is None:
            missing_days.append(day)
            continue
        cols = ["callsign", "timestamp", "latitude", "longitude", "altitude", "groundspeed", "vertical_rate", "track",
                "airport_role", "start_airport", "end_airport", "typecode"]
        if cf.suffix == ".parquet":
            import pyarrow.parquet as pq
            have = set(pq.read_schema(cf).names)
            c = pd.read_parquet(cf, columns=[x for x in cols if x in have])
        else:
            c = pd.read_csv(cf, usecols=lambda x: x in cols, low_memory=False)
        for col in ("vertical_rate", "track", "groundspeed", "airport_role", "start_airport", "end_airport", "typecode"):
            if col not in c.columns:
                c[col] = np.nan
        c["callsign"] = c["callsign"].astype(str).str.strip()
        c["timestamp"] = pd.to_datetime(c["timestamp"], errors="coerce")
        wanted = set(grp["callsign_1"].astype(str).str.strip()) | set(grp["callsign_2"].astype(str).str.strip())
        c = c[c["callsign"].isin(wanted)]
        tracks = dict(tuple(c.groupby("callsign", sort=False)))
        for _, e in grp.iterrows():
            t0, t1 = (e["first_time"] - w, e["last_time"] + w) if w is not None else (None, None)
            for side in ("1", "2"):
                tr = tracks.get(str(e[f"callsign_{side}"]).strip())
                if tr is None:
                    continue
                if w is not None:
                    tr = tr[tr["timestamp"].between(t0, t1)]
                tr = tr.sort_values("timestamp")
                if tr.empty:
                    continue
                for col in ("airport_role", "start_airport", "end_airport", "typecode"):   # v3 results have no roles
                    if pd.isna(e.get(f"{col}_{side}")) and tr[col].notna().any():
                        ROLE_FILL[(e["event_id"], f"{col}_{side}")] = tr[col].dropna().iloc[0]
                out.append(pd.DataFrame({
                    "event_id": e["event_id"], "side": side, "callsign": tr["callsign"].to_numpy(),
                    "timestamp": tr["timestamp"].to_numpy(),
                    "lat": tr["latitude"].astype("float32").to_numpy(), "lon": tr["longitude"].astype("float32").to_numpy(),
                    "alt_ft": tr["altitude"].astype("float32").to_numpy(),
                    "gs_kt": pd.to_numeric(tr["groundspeed"], errors="coerce").astype("float32").to_numpy(),
                    "vrate_fpm": pd.to_numeric(tr["vertical_rate"], errors="coerce").astype("float32").to_numpy(),
                    "track_deg": pd.to_numeric(tr["track"], errors="coerce").astype("float32").to_numpy(),
                }))
    if missing_days:
        print(f"  cleaned file not found for {len(missing_days)} day(s), no flight paths there: {missing_days[:5]} ...")
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def fill_geometry_from_tracks(ev: pd.DataFrame, tr: pd.DataFrame) -> pd.DataFrame:
    """Heading difference (when step 4 has none, e.g. proximity-only encounters) and climb/descent of each aircraft."""
    if tr.empty:
        ev["vrate_1"] = np.nan
        ev["vrate_2"] = np.nan
        return ev
    tr = tr.sort_values("timestamp")
    groups = {k: g for k, g in tr.groupby(["event_id", "side"], sort=False)}
    empty = tr.iloc[:0]
    hd, v1, v2 = [], [], []
    for _, e in ev.iterrows():
        t = e["event_time"]
        vals = {}
        for side in ("1", "2"):
            s = groups.get((e["event_id"], side), empty)
            if s.empty:
                vals[side] = (np.nan, np.nan)
                continue
            k = (s["timestamp"] - t).abs().idxmin()
            near = s[(s["timestamp"] - t).abs() <= pd.Timedelta(seconds=30)]
            rate = near["vrate_fpm"].median()
            if pd.isna(rate) and len(near) > 1:
                dt = (near["timestamp"].iloc[-1] - near["timestamp"].iloc[0]).total_seconds()
                rate = (near["alt_ft"].iloc[-1] - near["alt_ft"].iloc[0]) / dt * 60 if dt > 0 else np.nan
            course = s.loc[k, "track_deg"]
            if pd.isna(course) and len(near) > 1:      # course from the positions
                a, b = near.iloc[0], near.iloc[-1]
                course = np.degrees(np.arctan2((b["lon"] - a["lon"]) * math.cos(math.radians(a["lat"])),
                                               b["lat"] - a["lat"])) % 360
            vals[side] = (course, rate)
        d = abs(vals["1"][0] - vals["2"][0]) if not (pd.isna(vals["1"][0]) or pd.isna(vals["2"][0])) else np.nan
        hd.append(min(d, 360 - d) if pd.notna(d) else np.nan)
        v1.append(vals["1"][1])
        v2.append(vals["2"][1])
    ev["vrate_1"], ev["vrate_2"] = v1, v2
    ev["heading_diff_deg"] = ev["heading_diff_deg"].fillna(pd.Series(hd, index=ev.index))
    return ev


def longest_run(ts: pd.Series) -> int:
    t = pd.to_datetime(ts).drop_duplicates().sort_values()
    if t.empty:
        return 0
    new = t.diff().dt.total_seconds().fillna(1e9) > STEP_SEC * 1.5
    return int(new.cumsum().value_counts().max())


def operator_of(callsign) -> str:
    cs = re.sub(r"[a-z_].*$", "", str(callsign).strip())
    return cs[:3] if re.match(AIRLINE_CALLSIGN_REGEX, cs) else "GA / other"


def events_from_v3_rows() -> pd.DataFrame:
    """One row per pair encounter from the step-4 *_AIRBORNE_PCPA_ROWS.csv of the PCPA v3 results."""
    start, end = pd.Timestamp(START_DATE), pd.Timestamp(END_DATE)
    files = []
    for f in sorted(Path(RESULTS_ROOT).rglob("*_AIRBORNE_PCPA_ROWS.csv")):
        try:
            day = pd.Timestamp(f.parent.name[:10])
        except ValueError:
            continue
        if start <= day <= end:
            files.append(f)
    if not files:
        raise SystemExit(f"No *_AIRBORNE_PCPA_ROWS.csv in the day folders under {RESULTS_ROOT}. Run step 4 first.")
    print(f"  reading {len(files)} day files (*_AIRBORNE_PCPA_ROWS.csv) ...")
    out, pts = [], []
    for f in files:
        d = pd.read_csv(f, low_memory=False)
        if d.empty:
            continue
        day = f.parent.name[:10]
        if "geometry_filtered" in d.columns:
            d = d[~d["geometry_filtered"].astype(str).str.lower().isin(["true", "1"])]
        num = lambda c: pd.to_numeric(d[c], errors="coerce").fillna(0) if c in d.columns else pd.Series(0, index=d.index)
        d = d.assign(tcas_proj=(num("det_pcpa1_indicator") == 1).astype(int),
                     nmac_proj=((num("is_risky_xsmall") == 1)).astype(int),
                     nmac_prox=0, tcas_prox=0)
        d = d[(d["tcas_proj"] == 1) | (d["nmac_proj"] == 1)].copy()
        if d.empty:
            continue
        d["timestamp"] = pd.to_datetime(d["timestamp"], errors="coerce")
        d["event_id"] = f.parent.name + "|" + d["flight_pair_id"].astype(str)
        for eid, g in d.sort_values("timestamp").groupby("event_id", sort=False):
            g0 = g.iloc[0]
            anchor = g[g["tcas_proj"] == 1].iloc[0] if (g["tcas_proj"] == 1).any() else g0
            e = {"event_id": eid, "date": day, "first_time": g["timestamp"].min(), "last_time": g["timestamp"].max(),
                 "time_period": g0.get("time_period")}
            for s_ in ("1", "2"):
                for c in ("callsign", "aircraft_study_class", "typecode", "airport_role", "start_airport", "end_airport"):
                    e[f"{c}_{s_}"] = g0.get(f"{c}_{s_}", np.nan)
                e[f"operator_{s_}"] = operator_of(g0.get(f"callsign_{s_}"))
            for m in METRICS:
                sel = g[g[m] == 1]
                e[m] = int(len(sel) > 0)
                e[f"{m}_points"] = int(sel["timestamp"].nunique())
                e[f"{m}_duration_s"] = int(sel["timestamp"].nunique() * STEP_SEC)
                e[f"{m}_max_consecutive"] = longest_run(sel["timestamp"])
            e["lat"] = float((anchor["lat_1"] + anchor["lat_2"]) / 2.0)
            e["lon"] = float((anchor["lon_1"] + anchor["lon_2"]) / 2.0)
            for c in ("altitude_1", "altitude_2", "speed_1", "speed_2", "heading_diff_deg", "lateral_range_rate_kt",
                      "vertical_range_rate_fpm"):
                e[c] = anchor.get(c, np.nan)
            e["min_current_lateral_nm"] = pd.to_numeric(g.get("Current Lateral"), errors="coerce").min()
            e["min_current_vertical_ft"] = pd.to_numeric(g.get("Current Vertical"), errors="coerce").min()
            e["min_projected_dL_nm"] = pd.to_numeric(g.get("dL_nm"), errors="coerce").min()
            e["min_projected_dZ_ft"] = pd.to_numeric(g.get("dZ_ft"), errors="coerce").min()
            e["min_tCPA_s"] = pd.to_numeric(g.get("tCPA"), errors="coerce").min()
            e["max_p_pcpa"] = pd.to_numeric(g.get("p_pcpa1_violation"), errors="coerce").max()
            out.append(e)
        keep = [c for c in ["event_id", "timestamp", "lat_1", "lon_1", "lat_2", "lon_2", "altitude_1", "altitude_2",
                            "dL_nm", "dZ_ft", "tCPA", "Current Lateral", "Current Vertical"] + METRICS if c in d.columns]
        pts.append(d[keep])
    ev = pd.DataFrame(out)
    p = pd.concat(pts, ignore_index=True).rename(columns={"Current Lateral": "current_lateral_nm",
                                                          "Current Vertical": "current_vertical_ft"})
    return ev, p


def main():
    if SOURCE == "v3":
        print(f"PCPA v3 results (projected metrics only): {RESULTS_ROOT}")
        ev, points = events_from_v3_rows()
        rep_path = Path(RESULTS_ROOT)
    else:
        rep_path = newest_report()
        print(f"Event report: {rep_path}")
        ev = pd.read_csv(rep_path, low_memory=False)
        points = None
    for c in ("first_time", "last_time", "closest_time"):
        if c in ev.columns:
            ev[c] = pd.to_datetime(ev[c], errors="coerce")
    if "closest_time" not in ev.columns:
        ev["closest_time"] = pd.NaT
    for m in METRICS:
        ev[m] = pd.to_numeric(ev.get(m), errors="coerce").fillna(0).astype(int)
        for suf in ("_points", "_duration_s", "_max_consecutive"):
            ev[m + suf] = pd.to_numeric(ev.get(m + suf), errors="coerce").fillna(0)
    ev = ev[ev[METRICS].sum(axis=1) > 0].copy()

    ev["dist_to_airport_nm"] = np.hypot((ev["lat"] - AIRPORT_LAT) * 60.0,
                                        (ev["lon"] - AIRPORT_LON) * 60.0 * math.cos(math.radians(AIRPORT_LAT)))
    if MAX_DIST_NM is not None:
        ev = ev[ev["dist_to_airport_nm"] <= MAX_DIST_NM].copy()

    # sustained version of each metric (same rule as the weekly summary of step 5)
    for m in METRICS:
        if m.endswith("prox"):
            ev[f"{m}_min3"] = ((ev[m] == 1) & (ev[f"{m}_duration_s"] >= 3 * STEP_SEC)).astype(int)
        else:
            ev[f"{m}_min3"] = ((ev[m] == 1) & (ev[f"{m}_max_consecutive"] >= 3)).astype(int)

    ev["event_time"] = ev["closest_time"].fillna(ev["first_time"])
    ev["date"] = ev["event_time"].dt.strftime("%Y-%m-%d").fillna(ev["date"].astype(str))
    ev["week_start"] = (ev["event_time"].dt.normalize()
                        - pd.to_timedelta(ev["event_time"].dt.weekday, unit="D")).dt.strftime("%Y-%m-%d")
    ev["hour"] = ev["event_time"].dt.hour
    for s in ("1", "2"):
        ev[f"role_group_{s}"] = ev[f"airport_role_{s}"].map(role_group)
        ev[f"role_airport_{s}"] = ev[f"airport_role_{s}"].map(role_airport)
        ev[f"operator_{s}"] = ev[f"operator_{s}"].fillna("GA / other")
    a1, a2 = ev["operator_1"].map(is_airline), ev["operator_2"].map(is_airline)
    ev["encounter_type"] = np.select([a1 & a2, a1 ^ a2], ["Airline - airline", "Airline - GA/other"],
                                     "GA/other - GA/other")

    print(f"  {len(ev):,} encounters, {ev['date'].nunique()} days, weeks {ev['week_start'].min()} .. {ev['week_start'].max()}")
    tracks = load_tracks(ev)
    for (eid, col), val in ROLE_FILL.items():          # roles / airports / type from the cleaned files
        if col not in ev.columns:
            ev[col] = np.nan
        ev[col] = ev[col].astype(object)
        ev.loc[ev["event_id"] == eid, col] = val
    for s in ("1", "2"):
        ev[f"role_group_{s}"] = ev[f"airport_role_{s}"].map(role_group)
        ev[f"role_airport_{s}"] = ev[f"airport_role_{s}"].map(role_airport)
    ev = fill_geometry_from_tracks(ev, tracks)
    ev["lateral_geometry"] = ev["heading_diff_deg"].map(lateral_geometry)
    ev["vertical_geometry"] = [" / ".join(sorted([vertical_state(a), vertical_state(b)]))
                               for a, b in zip(ev["vrate_1"], ev["vrate_2"])]

    if points is None:
        points = load_points(set(ev["date"]))
    if not points.empty:
        points = points[points["event_id"].isin(set(ev["event_id"]))]

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ev.to_parquet(OUT_DIR / "events.parquet", index=False)
    for name, df in (("tracks", tracks), ("points", points)):
        f = OUT_DIR / f"{name}.parquet"
        if not df.empty:
            df.to_parquet(f, index=False)
        elif f.exists():
            f.unlink()          # do not keep an old (e.g. demo) file next to new events
    meta = {"airport": AIRPORT, "airport_icao": AIRPORT_ICAO, "airport_lat": AIRPORT_LAT, "airport_lon": AIRPORT_LON,
            "first_day": str(ev["date"].min()), "last_day": str(ev["date"].max()),
            "source_report": rep_path.name, "track_window_min": TRACK_WINDOW_MIN,
            "max_dist_nm": MAX_DIST_NM, "built": datetime.now().strftime("%Y-%m-%d %H:%M"), "demo": False,
            "source": SOURCE, "has_tracks": not tracks.empty,
            "n_events": int(len(ev)), "n_days_with_events": int(ev["date"].nunique()),
            "unavailable_metrics": ["nmac_prox", "tcas_prox"] if SOURCE == "v3" else [],
            "source_note": ("PCPA v3 results with the fixed boxes: TCAS projected = 30 s / 0.35 NM / 850 ft, "
                            "NMAC projected = 30 s / 500 ft / 100 ft. Proximity was not computed in this run "
                            "(it comes with the TCAS TA run).") if SOURCE == "v3" else ""}
    (OUT_DIR / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"Saved to {OUT_DIR}: events {len(ev):,}, track rows {len(tracks):,}, points {len(points):,}")


if __name__ == "__main__":
    main()
