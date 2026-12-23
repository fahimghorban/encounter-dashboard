# -*- coding: utf-8 -*-
"""
Weekly airborne encounter dashboard (ORD first, more airports later).

Shows NMAC and TCAS (TA thresholds) encounters, each as proximity (real distance) and as
projected (PCPA), per week: counts, duration, airlines, arrival / departure / en route role,
encounter geometry, a map and the flight paths of each encounter.

Data: data/<AIRPORT>/events.parquet, tracks.parquet, points.parquet, meta.json
(made by prepare_dashboard_data.py). Run:  streamlit run app.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

DATA_DIR = Path(__file__).resolve().parent / "data"

METRICS = ["nmac_prox", "nmac_proj", "tcas_prox", "tcas_proj"]
LABEL = {"nmac_prox": "NMAC proximity", "nmac_proj": "NMAC projected (PCPA)",
         "tcas_prox": "TCAS proximity", "tcas_proj": "TCAS projected (PCPA)"}
SHORT = {"nmac_prox": "NMAC prox", "nmac_proj": "NMAC proj", "tcas_prox": "TCAS prox", "tcas_proj": "TCAS proj"}
HELP = {
    "nmac_prox": "Real distance inside the NMAC box (500 ft horizontal and 100 ft vertical), from the "
                 "positions interpolated to 1 s. Duration = seconds inside the box.",
    "nmac_proj": "Projected closest point (PCPA) inside the NMAC box: closing, tCPA <= 30 s, "
                 "predicted miss <= 500 ft / 100 ft. Duration = PCPA points x 5 s.",
    "tcas_prox": "Real distance inside the TCAS TA box (DMOD / ZTHR of the sensitivity level for the "
                 "altitude). Duration = seconds inside the box.",
    "tcas_proj": "Projected closest point inside the TCAS TA thresholds (TAU, DMOD, ZTHR by altitude band). "
                 "Duration = PCPA points x 5 s.",
}
# categorical slots (fixed order, validated palette)
COLOR = {"nmac_prox": "#257de0", "nmac_proj": "#f47230", "tcas_prox": "#00b894", "tcas_proj": "#f2a600"}
SEVERITY_COLOR = {"NMAC": "#f47230", "TCAS only": "#257de0"}
SIDE_COLOR = {"1": "#257de0", "2": "#f47230"}
NEUTRAL = "#8a8a8a"
ONE = "#6a4ce2"          # single-series charts that are not one metric
NMAC_LAT_FT, NMAC_VERT_FT = 500.0, 100.0
SHOW_EXCLUDED_TABLE = True     # False for a customer version: hides the "Excluded: data problem" table
EXCLUDED = None
FT_PER_NM = 6076.12
NMAC_LAT_NM = NMAC_LAT_FT / FT_PER_NM
OUTCOME_COLOR = {"Entered NMAC box": "#f47230", "Entered TCAS TA box": "#f2a600", "Did not enter a box": "#257de0"}
SCEN_ORDER = ["Crossing", "Head On", "Criss Cross", "Merging Spacing", "Merging Parallel",
              "Same Direction (undetermined)", "Not classified"]
SCEN_COLOR = {"Crossing": "#257de0", "Head On": "#f47230", "Criss Cross": "#00b894", "Merging Spacing": "#f2a600",
              "Merging Parallel": "#6a4ce2", "Same Direction (undetermined)": NEUTRAL, "Not classified": "#c8c8c8"}
GEO_COLOR = {"Head-on": "#f47230", "Crossing": "#257de0", "Converging / overtaking": "#00b894", "Unknown": NEUTRAL}
SCEN_HELP = ("Scenario = Random Forest model trained on the labeled pairs (anchor = last projected TCAS point, "
             "features from -120 s to +300 s). Encounters with less than 60 s of track after the anchor get a "
             "heading-only rule: >= 155° Head On, < 20° Same Direction (undetermined), otherwise Crossing.")

st.set_page_config(page_title="Weekly airborne encounter report", page_icon="✈️", layout="wide")


# =============================================================================
# data
# =============================================================================
def airports() -> list:
    return sorted(p.name for p in DATA_DIR.iterdir() if (p / "events.parquet").exists()) if DATA_DIR.exists() else []


@st.cache_resource(show_spinner=False)
def load_paths(path: str):
    """Flight paths / PCPA points, kept small in memory (text columns as categories) and indexed by encounter.

    cache_resource: one shared copy for all visitors (no copy per rerun), so the app stays far below the
    1 GB memory limit of Streamlit Community Cloud."""
    import pyarrow.parquet as pq
    if not Path(path).exists():
        return None
    names = pq.read_schema(path).names
    unused = {"vrate_fpm", "track_deg"}          # not drawn in the app
    t = pq.read_table(path, columns=[c for c in names if c not in unused and not c.startswith("__")],
                      read_dictionary=[c for c in ("event_id", "side", "callsign") if c in names])
    df = t.to_pandas()
    del t
    for c in df.columns:
        if df[c].dtype == "float64":
            df[c] = df[c].astype("float32")
    codes = df["event_id"].cat.codes.to_numpy()
    order = np.argsort(codes, kind="stable")
    df = df.iloc[order].reset_index(drop=True)
    codes = codes[order]
    cats = list(df["event_id"].cat.categories)
    starts = np.searchsorted(codes, np.arange(len(cats)), "left")
    ends = np.searchsorted(codes, np.arange(len(cats)), "right")
    return df, {c: (int(a), int(b)) for c, a, b in zip(cats, starts, ends)}


def load(airport: str):
    ev, meta = load_events(airport)
    global EXCLUDED
    EXCLUDED = ev[ev["excluded"]].copy()
    ev = ev[~ev["excluded"]]
    d = DATA_DIR / airport
    return ev, load_paths(str(d / "tracks.parquet")), load_paths(str(d / "points.parquet")), meta


@st.cache_data(show_spinner=False)
def load_events(airport: str):
    d = DATA_DIR / airport
    ev = pd.read_parquet(d / "events.parquet")
    meta = json.loads((d / "meta.json").read_text()) if (d / "meta.json").exists() else {}
    for m in METRICS:
        for suf in ("", "_min3", "_duration_s", "_points", "_max_consecutive"):
            c = m + suf
            if c not in ev.columns:
                ev[c] = 0
            ev[c] = pd.to_numeric(ev[c], errors="coerce").fillna(0)
    for c in ("first_time", "last_time", "closest_time", "event_time"):
        if c in ev.columns:
            ev[c] = pd.to_datetime(ev[c], errors="coerce")
    ev["closest_lat_nm"] = ev.get("closest_lateral_nm", pd.Series(np.nan, index=ev.index)).fillna(
        ev.get("min_current_lateral_nm"))
    ev["closest_vert_ft"] = ev.get("closest_vertical_ft", pd.Series(np.nan, index=ev.index)).fillna(
        ev.get("min_current_vertical_ft"))
    ev["mean_alt_ft"] = ev[["altitude_1", "altitude_2"]].mean(axis=1)
    ev["pair"] = ev["callsign_1"].astype(str) + " / " + ev["callsign_2"].astype(str)
    ev["data_flag"] = ev["data_flag"].fillna("").astype(str) if "data_flag" in ev.columns else ""
    if "closest_source" not in ev.columns:
        ev["closest_source"] = np.where(ev.get("closest_lateral_nm", pd.Series(np.nan, index=ev.index)).notna(),
                                        "step 3", "separate minima at the scored points")
    ev["excluded"] = ev["excluded"].fillna(False).astype(bool) if "excluded" in ev.columns else False
    ev["noise_reason"] = ev["noise_reason"].fillna("").astype(str) if "noise_reason" in ev.columns else ""
    ev["outcome"] = np.select([ev["nmac_prox"] == 1, ev["tcas_prox"] == 1],
                              ["Entered NMAC box", "Entered TCAS TA box"], "Did not enter a box")
    if "scenario" not in ev.columns:
        ev["scenario"], ev["scenario_method"], ev["scenario_confidence"] = "Not classified", "", np.nan
    ev["scenario"] = ev["scenario"].fillna("Not classified").astype(str)
    ev["scenario_method"] = ev["scenario_method"].fillna("").astype(str)
    return ev, meta


@st.cache_data(show_spinner=False)
def load_daily(airport: str) -> pd.DataFrame:
    f = DATA_DIR / airport / "daily.parquet"
    return pd.read_parquet(f) if f.exists() else pd.DataFrame(columns=["date"])


AIRSPACE_KINDS = ["B", "C", "D", "E surface", "ARTCC"]
AIRSPACE_LABEL = {"B": "Class B", "C": "Class C", "D": "Class D", "E surface": "Class E surface area",
                  "ARTCC": "ARTCC boundary (Center)"}
AIRSPACE_STYLE = {"B": ("#1b64be", 2.0), "C": ("#c2185b", 2.0), "D": ("#1b64be", 1.2),
                  "E surface": ("#c2185b", 1.0), "ARTCC": ("#555555", 2.5)}


@st.cache_data(show_spinner=False)
def load_airspace(airport: str) -> list:
    """FAA class airspace + ARTCC boundary in the map area (data/<AIRPORT>/airspace.geojson)."""
    f = DATA_DIR / airport / "airspace.geojson"
    if not f.exists():
        return []
    out = []
    for ft in json.loads(f.read_text(encoding="utf-8"))["features"]:
        p, g = ft["properties"], ft["geometry"]
        polys = [g["coordinates"]] if g["type"] == "Polygon" else g["coordinates"] if g["type"] == "MultiPolygon" else []
        lat, lon = [], []
        for poly in polys:
            for ring in poly:
                lon += [c[0] for c in ring] + [None]
                lat += [c[1] for c in ring] + [None]

        def h(v, code):
            if v is None:
                return "adjoining airspace" if code == "adjoining" else "?"
            return "surface" if code == "SFC" or v == 0 else f"{v:,.0f} ft {code or ''}".strip()
        if p["kind"] == "ARTCC":
            txt = f"{p['name'].title()} Center (ARTCC) boundary"
        else:
            txt = (f"{AIRSPACE_LABEL[p['kind']]}: {str(p['name']).title()}<br>"
                   f"{h(p['lower_ft'], p['lower_code'])} to {h(p['upper_ft'], p['upper_code'])}")
        out.append({"kind": p["kind"], "lat": lat, "lon": lon, "text": txt})
    return out


def add_airspace(fig, airport: str, kinds: list):
    """Outlines of the chosen airspace kinds, drawn under the encounter dots (FAA chart colours)."""
    shown = set()
    for a in load_airspace(airport):
        if a["kind"] not in kinds:
            continue
        col, w = AIRSPACE_STYLE[a["kind"]]
        fig.add_trace(go.Scattermap(lat=a["lat"], lon=a["lon"], mode="lines", line=dict(width=w, color=col),
                                    name=AIRSPACE_LABEL[a["kind"]], legendgroup=a["kind"],
                                    showlegend=a["kind"] not in shown, opacity=0.8,
                                    text=a["text"], hoverinfo="text"))
        shown.add(a["kind"])


@st.cache_data(show_spinner=False)
def load_airports(airport: str) -> pd.DataFrame:
    f = DATA_DIR / airport / "airports.csv"
    return pd.read_csv(f) if f.exists() else pd.DataFrame()


def add_airports(fig, airport: str, mode: str, size: float = 1.0):
    """Airport pins (FAA). mode: 'Towered (Class B/C/D)' or 'All public-use' or 'None'."""
    ap = load_airports(airport)
    if ap.empty or mode == "None":
        return
    keep_full = dict(selected=dict(marker=dict(opacity=1)), unselected=dict(marker=dict(opacity=1)))
    tw = ap[ap["towered"] == 1]
    if mode == "All public-use":
        ot = ap[ap["towered"] == 0]
        fig.add_trace(go.Scattermap(lat=ot["lat"], lon=ot["lon"], mode="markers+text", name="Other airports",
                                    marker=dict(size=6 * size, color="#555555"), text=ot["ident"],
                                    textposition="top right", textfont=dict(size=10, color="#555555"),
                                    customdata=ot["name"], hovertemplate="%{text} %{customdata}<extra></extra>",
                                    **keep_full))
    fig.add_trace(go.Scattermap(lat=tw["lat"], lon=tw["lon"], mode="markers+text", name="Towered airports",
                                marker=dict(size=10 * size, color="#191919"), text=tw["ident"],
                                textposition="top right", textfont=dict(size=12, color="#191919"),
                                customdata=tw["name"], hovertemplate="%{text} %{customdata}<extra></extra>",
                                **keep_full))


def rows_of(store, eid: str) -> pd.DataFrame:
    if store is None or eid not in store[1]:
        return pd.DataFrame()
    a, b = store[1][eid]
    out = store[0].iloc[a:b].copy()
    for c in ("event_id", "side", "callsign"):
        if c in out.columns:
            out[c] = out[c].astype(str)
    return out


def flag_cols(sustained: bool) -> dict:
    return {m: (f"{m}_min3" if sustained else m) for m in METRICS}


def week_label(ws: str) -> str:
    a = pd.Timestamp(ws)
    b = a + pd.Timedelta(days=6)
    return f"{a:%b %d} - {b:%b %d, %Y}"


def fmt_dur(sec: float) -> str:
    sec = float(sec)
    if sec < 120:
        return f"{sec:.0f} s"
    return f"{sec / 60:.1f} min"


def style(fig, height=340, legend=True):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=78 if legend else 40, b=10),
                      title=dict(y=0.98, yanchor="top", x=0, xanchor="left", font=dict(size=15)),
                      legend=dict(orientation="h", yanchor="bottom", y=1.01, x=0, title=None) if legend else None,
                      showlegend=legend, hoverlabel=dict(namelength=-1))
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor="rgba(128,128,128,0.18)", zeroline=False)
    return fig


# =============================================================================
# sidebar
# =============================================================================
aps = airports()
if not aps:
    st.error(f"No data found in {DATA_DIR}. Run prepare_dashboard_data.py first.")
    st.stop()

with st.sidebar:
    st.header("Filters")
    airport = st.selectbox("Airport", aps, index=aps.index("ORD") if "ORD" in aps else 0)
    ev_all, tracks, points, meta = load(airport)
    if len(ev_all):   # every Monday in the data range, also weeks without encounters
        weeks = list(pd.date_range(pd.Timestamp(ev_all["week_start"].min()), pd.Timestamp(ev_all["week_start"].max()),
                                   freq="7D").strftime("%Y-%m-%d"))
    else:
        weeks = []
    period_kind = st.radio("Period", ["Week", "Custom dates", "All"], horizontal=True)
    d_min = pd.Timestamp(ev_all["date"].min()).date() if len(ev_all) else pd.Timestamp.today().date()
    d_max = pd.Timestamp(ev_all["date"].max()).date() if len(ev_all) else d_min
    if period_kind == "Week":
        def days_in(ws):
            a = pd.Timestamp(ws)
            return int(((pd.date_range(a, periods=7) >= pd.Timestamp(d_min)) &
                        (pd.date_range(a, periods=7) <= pd.Timestamp(d_max))).sum())
        full = [w for w in weeks[::-1] if days_in(w) == 7]
        default = weeks[::-1].index(full[0]) if full else 0
        week = st.selectbox("Week (Monday - Sunday)", weeks[::-1], index=default,
                            format_func=lambda w: week_label(w) + ("" if days_in(w) == 7 else f"  (partial: {days_in(w)} days)"))
        d0, d1 = pd.Timestamp(week), pd.Timestamp(week) + pd.Timedelta(days=6)
    elif period_kind == "Custom dates":
        rng = st.date_input("From - to", value=(max(d_min, d_max - pd.Timedelta(days=13)), d_max),
                            min_value=d_min, max_value=d_max)
        rng = rng if isinstance(rng, (list, tuple)) and len(rng) == 2 else (rng[0] if isinstance(rng, (list, tuple)) else rng,) * 2
        d0, d1 = pd.Timestamp(rng[0]), pd.Timestamp(rng[1])
        week = "Custom"
    else:
        d0, d1 = pd.Timestamp(d_min), pd.Timestamp(d_max)
        week = "All weeks"
    UNAV = meta.get("unavailable_metrics", [])
    avail = [m for m in METRICS if m not in UNAV]
    sel_metrics = st.multiselect("Metrics", avail, default=avail, format_func=lambda m: LABEL[m])
    if UNAV:
        st.caption("Not available in this data: " + ", ".join(LABEL[m] for m in UNAV) + ".")
    sustained = st.radio("Count an encounter when", ["at least 1 point", "sustained"], horizontal=False,
                         help="Sustained = at least 3 consecutive PCPA points (projected) or at least 15 s inside "
                              "the box (proximity).") == "sustained"
    period = st.radio("Time of day", ["All", "Day", "Night"], horizontal=True)
    max_d = float(np.ceil(ev_all["dist_to_airport_nm"].max())) if len(ev_all) else 50.0
    radius = st.slider(f"Distance from {meta.get('airport', airport)} (NM)", 0.0, max_d, max_d, 1.0, format="%.0f")
    alt_max = float(np.ceil(ev_all["mean_alt_ft"].max() / 1000) * 1000) if len(ev_all) else 20000.0
    alt_rng = st.slider("Altitude (ft MSL)", 0.0, alt_max, (0.0, alt_max), 500.0, format="%.0f")
    enc_types = sorted(ev_all["encounter_type"].dropna().unique())
    sel_types = st.multiselect("Encounter type", enc_types, default=enc_types)
    HAS_SCEN = bool((ev_all["scenario"] != "Not classified").any())
    if (ev_all["data_flag"] != "").any():
        DATA_CHECK = st.radio("Data check", ["All encounters", "Hide flagged", "Only flagged"],
                              help="Flagged = a possible position-data problem at the closest approach: stopped "
                                   "(<30 kt), position jump, at the start/end of a track, short track, gap in "
                                   "positions, or both aircraft flying together (duplicate or formation). "
                                   "Flagged is not the same as false: check the flight paths.")
    else:
        DATA_CHECK = "All encounters"
    if HAS_SCEN:
        scens = [s_ for s_ in SCEN_ORDER if s_ in set(ev_all["scenario"])]
        sel_scen = st.multiselect("Scenario", scens, default=scens, help=SCEN_HELP)
    else:
        sel_scen = None
    if load_airspace(airport):
        AIRSPACE_SEL = st.multiselect("Airspace on the maps", AIRSPACE_KINDS, default=["B", "C", "D"],
                                      format_func=lambda k: AIRSPACE_LABEL[k],
                                      help="Official FAA airspace (Aeronautical Information Services). "
                                           "ATC sectors are not published by the FAA, so they are not shown.")
    else:
        AIRSPACE_SEL = []
    if not load_airports(airport).empty:
        AIRPORT_PINS = st.radio("Airports on the maps", ["Towered (Class B/C/D)", "All public-use", "None"],
                                help="FAA airport list. Towered = inside a Class B, C or D surface area.")
    else:
        AIRPORT_PINS = "None"
    st.caption(f"Data: {meta.get('first_day', '?')} to {meta.get('last_day', '?')} · built {meta.get('built', '?')}  \n"
               "Times are local.")

if not sel_metrics:
    st.warning("Pick at least one metric.")
    st.stop()

FC = flag_cols(sustained)


def apply_filters(d: pd.DataFrame, max_nm=None) -> pd.DataFrame:
    d = d[d["dist_to_airport_nm"] <= (radius if max_nm is None else max_nm) + 1e-9]
    d = d[d["mean_alt_ft"].between(alt_rng[0], alt_rng[1])]
    d = d[d["encounter_type"].isin(sel_types)]
    if sel_scen is not None:
        d = d[d["scenario"].isin(sel_scen)]
    if DATA_CHECK == "Hide flagged":
        d = d[d["data_flag"] == ""]
    elif DATA_CHECK == "Only flagged":
        d = d[d["data_flag"] != ""]
    if period != "All":
        d = d[d["time_period"].astype(str).str.lower() == period.lower()]
    hit = d[[FC[m] for m in sel_metrics]].sum(axis=1) > 0
    d = d[hit].copy()
    d["metrics_hit"] = d.apply(lambda r: ", ".join(SHORT[m] for m in sel_metrics if r[FC[m]] == 1), axis=1)
    nmac_cols = [FC[m] for m in sel_metrics if m.startswith("nmac")]
    d["severity"] = np.where(d[nmac_cols].sum(axis=1) > 0, "NMAC", "TCAS only") if nmac_cols else "TCAS only"
    return d


ev_f = apply_filters(ev_all)                   # all weeks, filtered
_dates = pd.to_datetime(ev_f["date"])
ev = ev_f[(_dates >= d0) & (_dates <= d1)]
span = d1 - d0 + pd.Timedelta(days=1)
prev = None
if week != "All weeks":
    _p = ev_f[(_dates >= d0 - span) & (_dates < d0)]
    prev = _p
PERIOD_TXT = ("Week of " + week_label(week) if period_kind == "Week"
              else f"{d0:%b %d, %Y} - {d1:%b %d, %Y}" if period_kind == "Custom dates" else "All weeks")
PREV_TXT = "previous week" if period_kind == "Week" else f"previous {span.days} days"

# =============================================================================
# header + KPIs
# =============================================================================
ap_name = meta.get("airport", airport)
st.title(f"{ap_name} airborne encounters")
st.markdown(f"**{PERIOD_TXT}** · "
            f"{len(ev):,} encounters · within {radius:.0f} NM of {ap_name} · "
            f"{'sustained' if sustained else 'at least 1 point'}")
if meta.get("demo"):
    st.warning("DEMO DATA. " + meta.get("demo_note", "These numbers are not real."), icon="⚠️")
if meta.get("source_note"):
    st.info(meta["source_note"], icon="ℹ️")

cols = st.columns(len(sel_metrics))
for c, m in zip(cols, sel_metrics):
    cur = ev[ev[FC[m]] == 1]
    delta = None
    if prev is not None:
        prev_n = int((prev[FC[m]] == 1).sum())
        delta = f"{len(cur) - prev_n:+d} vs {PREV_TXT}"
    with c:
        st.metric(LABEL[m], f"{len(cur):,}", delta=delta, delta_color="inverse", help=HELP[m], border=True)
        dur = cur[f"{m}_duration_s"]
        st.caption(f"Total {fmt_dur(dur.sum())} · median {fmt_dur(dur.median() if len(dur) else 0)} per encounter")

# =============================================================================
# encounters + flight paths
# =============================================================================
def separation(tr_e: pd.DataFrame) -> pd.DataFrame:
    a = tr_e[tr_e["side"] == "1"].sort_values("timestamp")
    b = tr_e[tr_e["side"] == "2"].sort_values("timestamp")
    if a.empty or b.empty:
        return pd.DataFrame()
    m = pd.merge_asof(a, b, on="timestamp", suffixes=("_1", "_2"), tolerance=pd.Timedelta(seconds=3),
                      direction="nearest").dropna(subset=["lat_2"])
    lat0 = np.radians(m["lat_1"].mean())
    dx = (m["lon_1"] - m["lon_2"]) * 60.0 * np.cos(lat0)
    dy = (m["lat_1"] - m["lat_2"]) * 60.0
    m["lateral_ft"] = np.hypot(dx, dy) * 6076.12
    m["vertical_ft"] = (m["alt_ft_1"] - m["alt_ft_2"]).abs()
    return m


def arrowheads(t: pd.DataFrame, size_deg: float, n: int = 10):
    """Chevron arrowheads along a track (line segments separated by None), pointing in the flight direction."""
    t = t.dropna(subset=["lat", "lon"])
    if len(t) < 3:
        return [], []
    idx = np.unique(np.linspace(1, len(t) - 2, min(n, len(t) - 2)).astype(int))
    lat, lon = t["lat"].to_numpy(dtype=float), t["lon"].to_numpy(dtype=float)
    coslat = np.cos(np.radians(np.nanmean(lat)))
    la, lo = [], []
    for i in idx:
        j = min(i + 2, len(t) - 1)
        dy, dx = lat[j] - lat[i - 1], (lon[j] - lon[i - 1]) * coslat
        if dx == 0 and dy == 0:
            continue
        ang = np.arctan2(dy, dx)
        for side in (+1, -1):
            a = ang + np.pi + side * np.radians(30)
            la += [lat[i], lat[i] + size_deg * np.sin(a), None]
            lo += [lon[i], lon[i] + size_deg * np.cos(a) / coslat, None]
    return la, lo


def scen_txt(e) -> str:
    if e.get("scenario", "Not classified") == "Not classified":
        return str(e.get("lateral_geometry"))
    cf = e.get("scenario_confidence")
    how = f"Random Forest {cf:.0%}" if e.get("scenario_method") == "Random Forest" and pd.notna(cf) else "heading only"
    return f"{e['scenario']} ({how})"


def show_encounter(e: pd.Series, key_prefix: str = "ev"):
    eid = e["event_id"]
    tr_e = rows_of(tracks, eid)
    pt_e = rows_of(points, eid)
    name = {"1": str(e["callsign_1"]), "2": str(e["callsign_2"])}

    st.markdown(f"#### {name['1']} and {name['2']}  \n"
                f"{e['event_time']:%a %b %d, %Y %H:%M:%S} local · {e['metrics_hit']} · {scen_txt(e)} · "
                f"{e['mean_alt_ft']:,.0f} ft · {e['dist_to_airport_nm']:.1f} NM from {ap_name}")
    info = pd.DataFrame({
        "": ["Operator", "Class", "Role", "From", "To", "Altitude (ft)", "Speed (kt)"],
        name["1"]: [e.get("operator_1"), e.get("aircraft_study_class_1"), e.get("airport_role_1"), e.get("start_airport_1"),
                    e.get("end_airport_1"), f"{e.get('altitude_1', np.nan):,.0f}", f"{e.get('speed_1', np.nan):,.0f}"],
        name["2"]: [e.get("operator_2"), e.get("aircraft_study_class_2"), e.get("airport_role_2"), e.get("start_airport_2"),
                    e.get("end_airport_2"), f"{e.get('altitude_2', np.nan):,.0f}", f"{e.get('speed_2', np.nan):,.0f}"],
    }).astype(str)
    mt = pd.DataFrame([{"Metric": LABEL[m], "Flag": "yes" if e[m] == 1 else "no",
                        "Duration": fmt_dur(e[f"{m}_duration_s"]) if e[m] == 1 else "",
                        "Sustained": "yes" if e[f"{m}_min3"] == 1 else "no"} for m in METRICS])
    c1, c2 = st.columns(2)
    c1.dataframe(info, hide_index=True, width="stretch")
    c2.dataframe(mt, hide_index=True, width="stretch")
    sep = []
    if pd.notna(e.get("closest_lat_nm")):
        sep.append(f"closest lateral {e['closest_lat_nm']:.3f} NM ({e['closest_lat_nm'] * FT_PER_NM:,.0f} ft) with "
                   f"{e['closest_vert_ft']:,.0f} ft vertical")
    if pd.notna(e.get("min_projected_dL_nm")):
        sep.append(f"projected miss {e['min_projected_dL_nm']:.3f} NM / {e['min_projected_dZ_ft']:,.0f} ft "
                   f"in {e['min_tCPA_s']:.0f} s")
    if sep:
        c2.caption("; ".join(sep).capitalize() + ".")
    if e.get("data_flag"):
        c2.warning(f"Data check: {e['data_flag']}. This may be a position-data problem; check the flight paths.",
                   icon="⚠️")

    if tr_e.empty:
        st.info("No flight path for this encounter. Flight paths are added when prepare_dashboard_data.py runs "
                "with CLEANED_ROOT pointing to the cleaned day files." if not meta.get("has_tracks", True) else
                "No flight path for this encounter (its cleaned day file or callsign was not found when the data "
                "was prepared).")
        return
    c1, c2 = st.columns([3, 2])
    with c1:
        la0, la1, lo0, lo1 = tr_e["lat"].min(), tr_e["lat"].max(), tr_e["lon"].min(), tr_e["lon"].max()
        span_deg = max(la1 - la0, (lo1 - lo0) * 0.75, 0.02)
        fig = go.Figure()
        add_airspace(fig, airport, AIRSPACE_SEL)
        add_airports(fig, airport, AIRPORT_PINS, size=0.9)
        for s in ("1", "2"):
            t = tr_e[tr_e["side"] == s].sort_values("timestamp")
            ext = max(t["lat"].max() - t["lat"].min(), (t["lon"].max() - t["lon"].min()) * 0.75) if len(t) else 0
            ala, alo = arrowheads(t, span_deg * 0.025, n=int(np.clip(round(10 * ext / span_deg), 2, 10)))
            if ala:
                fig.add_trace(go.Scattermap(lat=ala, lon=alo, mode="lines", line=dict(width=3, color=SIDE_COLOR[s]),
                                            showlegend=False, hoverinfo="skip"))
            fig.add_trace(go.Scattermap(lat=t["lat"], lon=t["lon"], mode="lines", name=name[s],
                                        line=dict(width=3, color=SIDE_COLOR[s]),
                                        text=[f"{name[s]}<br>{x:%H:%M:%S}<br>{a:,.0f} ft · {g:,.0f} kt"
                                              for x, a, g in zip(t["timestamp"], t["alt_ft"], t["gs_kt"])],
                                        hoverinfo="text"))
            k = (t["timestamp"] - e["event_time"]).abs().idxmin()
            fig.add_trace(go.Scattermap(lat=[t.loc[k, "lat"]], lon=[t.loc[k, "lon"]], mode="markers",
                                        marker=dict(size=13, color=SIDE_COLOR[s]), showlegend=False,
                                        hoverinfo="text", text=[f"{name[s]} at the encounter"]))
            # direction: start of the window
            fig.add_trace(go.Scattermap(lat=[t["lat"].iloc[0]], lon=[t["lon"].iloc[0]], mode="markers",
                                        marker=dict(size=8, color="white"), showlegend=False,
                                        hoverinfo="text", text=[f"{name[s]} start of window"]))
        if not pt_e.empty:
            pp = pt_e[pt_e["tcas_proj"].eq(1) | pt_e["nmac_proj"].eq(1)]
            if not pp.empty:
                fig.add_trace(go.Scattermap(lat=(pp["lat_1"] + pp["lat_2"]) / 2, lon=(pp["lon_1"] + pp["lon_2"]) / 2,
                                            mode="markers", name="PCPA points",
                                            marker=dict(size=9, color="#191919"),
                                            text=[f"PCPA {x:%H:%M:%S}<br>projected {dl:.3f} NM / {dz:,.0f} ft "
                                                  f"in {tc:.0f} s" for x, dl, dz, tc in
                                                  zip(pp["timestamp"], pp["dL_nm"], pp["dZ_ft"], pp["tCPA"])],
                                            hoverinfo="text"))
        zoom = float(np.clip(np.log2(360.0 / span_deg) - 1.3, 5, 13))
        fig.update_layout(map=dict(style="carto-positron", zoom=zoom,
                                   center=dict(lat=float((la0 + la1) / 2), lon=float((lo0 + lo1) / 2))),
                          height=480, margin=dict(l=0, r=0, t=0, b=0),
                          legend=dict(orientation="h", y=1.0, x=0))
        st.plotly_chart(fig, width="stretch", key=f"{key_prefix}_plan_{eid}")
        win = meta.get("track_window_min")
        st.caption("Arrows = flight direction. Large dot = position at the encounter, white dot = where the shown track starts"
                   + (f" ({win:.0f} min before)." if win else " (full flight segment)."))
    with c2:
        fig = go.Figure()
        for s in ("1", "2"):
            t = tr_e[tr_e["side"] == s].sort_values("timestamp")
            fig.add_trace(go.Scatter(x=t["timestamp"], y=t["alt_ft"], mode="lines", name=name[s],
                                     line=dict(width=2, color=SIDE_COLOR[s])))
        fig.add_vrect(x0=e["first_time"], x1=max(e["last_time"], e["first_time"] + pd.Timedelta(seconds=5)),
                      fillcolor="rgba(128,128,128,0.2)", line_width=0)
        fig.update_layout(title="Altitude (ft)", hovermode="x unified")
        st.plotly_chart(style(fig, 230), width="stretch", key=f"{key_prefix}_alt_{eid}")
        sp = separation(tr_e)
        if not sp.empty:
            from plotly.subplots import make_subplots
            fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.12,
                                subplot_titles=("Lateral distance (NM)", "Vertical distance (ft)"))
            fig.add_trace(go.Scatter(x=sp["timestamp"], y=sp["lateral_ft"] / FT_PER_NM, mode="lines", name="Lateral",
                                     line=dict(width=2, color=COLOR["tcas_prox"])), row=1, col=1)
            fig.add_trace(go.Scatter(x=sp["timestamp"], y=sp["vertical_ft"], mode="lines", name="Vertical",
                                     line=dict(width=2, color=COLOR["tcas_proj"])), row=2, col=1)
            fig.add_hline(y=NMAC_LAT_NM, line=dict(color=NEUTRAL, dash="dot"), row=1, col=1,
                          annotation_text="NMAC 500 ft (0.08 NM)", annotation_position="top left")
            fig.add_hline(y=NMAC_VERT_FT, line=dict(color=NEUTRAL, dash="dot"), row=2, col=1,
                          annotation_text="NMAC 100 ft", annotation_position="top left")
            for r in (1, 2):
                fig.add_vrect(x0=e["first_time"], x1=max(e["last_time"], e["first_time"] + pd.Timedelta(seconds=5)),
                              fillcolor="rgba(128,128,128,0.2)", line_width=0, row=r, col=1)
            fig.update_yaxes(rangemode="tozero")
            fig.update_layout(hovermode="x unified")
            fig = style(fig, 330, legend=False)
            fig.update_layout(margin=dict(t=30))
            fig.update_annotations(font_size=13)
            st.plotly_chart(fig, width="stretch", key=f"{key_prefix}_sep_{eid}")
        st.caption("Shaded = time of the encounter flags.")


def show_airline(op: str):
    """All statistics of one operator for the period and filters."""
    oe = ev[(ev["operator_1"] == op) | (ev["operator_2"] == op)].copy()
    own = np.where(oe["operator_1"] == op, "1", "2")
    pick = lambda c: np.where(own == "1", oe[f"{c}_1"], oe[f"{c}_2"])
    other = lambda c: np.where(own == "1", oe[f"{c}_2"], oe[f"{c}_1"])
    oe["own_callsign"], oe["other_operator"] = pick("callsign"), other("operator")
    oe["own_role"] = np.where(pick("role_airport") != "", pd.Series(pick("role_airport")) + " " +
                              pd.Series(pick("role_group")).str.lower(), pick("role_group"))
    both = int(((oe["operator_1"] == op) & (oe["operator_2"] == op)).sum())
    st.markdown(f"**{op}** · {PERIOD_TXT} · {len(oe):,} encounters · {oe['own_callsign'].nunique():,} different flights"
                + (f" · {both} between two {op} aircraft" if both else ""))
    cols = st.columns(len(sel_metrics) + 1)
    cols[0].metric("Encounters", f"{len(oe):,}", border=True,
                   help="Pairs with this operator on at least one side, for the sidebar filters.")
    cols[0].caption(f"vs airline {int((oe['other_operator'] != 'GA / other').sum())} · "
                    f"vs GA / other {int((oe['other_operator'] == 'GA / other').sum())}")
    for c, m in zip(cols[1:], sel_metrics):
        cur = oe[oe[FC[m]] == 1]
        c.metric(LABEL[m], f"{len(cur):,}", border=True, help=HELP[m])
        c.caption(f"Total {fmt_dur(cur[f'{m}_duration_s'].sum())} · median "
                  f"{fmt_dur(cur[f'{m}_duration_s'].median() if len(cur) else 0)}")

    def hbar(df, col, title, colors=None, order=None, k=None):
        v = df.groupby(col).size().rename("Encounters").reset_index()
        v = v.set_index(col).reindex([o for o in order if o in set(v[col])]).reset_index() if order else \
            v.sort_values("Encounters")
        if k:
            v = v.nlargest(k, "Encounters").sort_values("Encounters")
        f = px.bar(v, y=col, x="Encounters", orientation="h", title=title, text="Encounters", labels={col: ""},
                   color=col if colors else None, color_discrete_map=colors,
                   color_discrete_sequence=None if colors else [ONE])
        f.update_traces(textposition="outside", cliponaxis=False)
        return style(f, max(260, 28 * len(v) + 90), legend=False)

    c1, c2, c3 = st.columns(3)
    if HAS_SCEN:
        c1.plotly_chart(hbar(oe, "scenario", "Scenario", SCEN_COLOR, SCEN_ORDER[::-1]), width="stretch", key="op_scen")
    else:
        c1.plotly_chart(hbar(oe, "lateral_geometry", "Lateral geometry", GEO_COLOR), width="stretch", key="op_geo")
    c2.plotly_chart(hbar(oe, "own_role", f"Role of the {op} aircraft"), width="stretch", key="op_role")
    c3.plotly_chart(hbar(oe, "other_operator", "Other aircraft (top 10)", k=10), width="stretch", key="op_other")
    c1, c2, c3 = st.columns(3)
    c1.plotly_chart(hbar(oe, "encounter_type", "Encounter type"), width="stretch", key="op_type")
    c2.plotly_chart(hbar(oe, "vertical_geometry", "Vertical geometry"), width="stretch", key="op_vert")
    ab = oe.assign(band=(oe["mean_alt_ft"] // 1000 * 1000).astype(int))
    ab["Altitude"] = ab["band"].map(lambda b: f"{b:,}-{b + 1000:,}")
    c3.plotly_chart(hbar(ab, "Altitude", "Altitude (ft MSL)", order=[f"{b:,}-{b + 1000:,}" for b in
                         sorted(ab["band"].unique())]), width="stretch", key="op_alt")

    ow = ev_f[(ev_f["operator_1"] == op) | (ev_f["operator_2"] == op)]
    wk_ = (ow.groupby("week_start")[[FC[m] for m in sel_metrics]].sum().reindex(weeks, fill_value=0)
           .rename(columns={FC[m]: LABEL[m] for m in sel_metrics}))
    fig = px.line(wk_.reset_index(names="week_start").melt("week_start", var_name="Metric", value_name="Encounters"),
                  x="week_start", y="Encounters", color="Metric", markers=True, title=f"{op} encounters per week (all weeks)",
                  color_discrete_map={LABEL[m]: COLOR[m] for m in METRICS}, labels={"week_start": "Week starting"})
    fig.update_traces(line=dict(width=2), marker=dict(size=6))
    fig.update_layout(hovermode="x unified")
    st.plotly_chart(style(fig, 300), width="stretch", key="op_week")

    tbl = oe.sort_values("event_time", ascending=False).reset_index(drop=True)
    tbl["Time"] = tbl["event_time"].dt.strftime("%Y-%m-%d %H:%M")
    show = ["Time", "own_callsign", "other_operator", "metrics_hit", "scenario" if HAS_SCEN else "lateral_geometry",
            "own_role", "mean_alt_ft", "dist_to_airport_nm"]
    st.caption(f"{op} encounters. Click a row to see the flight paths.")
    sel = st.dataframe(tbl[show].rename(columns={"own_callsign": f"{op} flight", "other_operator": "Other",
                                                 "metrics_hit": "Metrics", "scenario": "Scenario",
                                                 "lateral_geometry": "Geometry", "own_role": "Role",
                                                 "mean_alt_ft": "Altitude (ft)", "dist_to_airport_nm": "Dist (NM)"})
                       .round({"Altitude (ft)": 0, "Dist (NM)": 1}),
                       hide_index=True, width="stretch", height=260, on_select="rerun", selection_mode="single-row",
                       key=f"op_tbl_{op}")
    rows = sel.selection.rows if sel and sel.selection else []
    if rows:
        show_encounter(tbl.iloc[rows[0]], key_prefix="air")


def sigma_chart(x, y, use, title, ytitle, fmt, key, hover_extra=None):
    """Series with mean and +1/+2/+3 sigma lines (mean and sigma from the points where use is True)."""
    y = pd.Series(np.asarray(y, dtype=float))
    use = pd.Series(np.asarray(use, dtype=bool)) & y.notna()
    mu, sd = float(y[use].mean()), float(y[use].std(ddof=1))
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x, y=y, mode="lines+markers", name=ytitle, line=dict(width=2, color=ONE),
                             marker=dict(size=7, color=np.where(use, ONE, "#c8c8c8")),
                             customdata=hover_extra, hovertemplate="%{x|%b %d, %Y}<br>%{y:" + fmt + "}"
                             + ("<br>%{customdata}" if hover_extra is not None else "") + "<extra></extra>"))
    hi = use & (y > mu + 2 * sd)
    if hi.any():
        fig.add_trace(go.Scatter(x=np.asarray(x)[hi.to_numpy()], y=y[hi], mode="markers", name="above +2σ",
                                 marker=dict(size=12, color="rgba(0,0,0,0)", line=dict(width=2, color="#191919")),
                                 hoverinfo="skip"))
    fig.add_hline(y=mu, line=dict(color="#191919", width=1.5),
                  annotation_text=f"mean {mu:{fmt}}", annotation_position="top right")
    for k, dash in ((1, "dot"), (2, "dash"), (3, "longdash")):
        fig.add_hline(y=mu + k * sd, line=dict(color=NEUTRAL, width=1.2, dash=dash),
                      annotation_text=f"+{k}σ {mu + k * sd:{fmt}}", annotation_position="top right",
                      annotation_font_color="#555555")
    if week != "All weeks":
        fig.add_vrect(x0=d0 - pd.Timedelta(days=3 if len(x) < 200 else 0), x1=d1 + pd.Timedelta(days=3 if len(x) < 200 else 0),
                      fillcolor="rgba(128,128,128,0.15)", line_width=0)
    fig.update_layout(title=title, yaxis_title=ytitle, hovermode="closest")
    fig.update_yaxes(rangemode="tozero")
    st.plotly_chart(style(fig, 340), width="stretch", key=key)
    return mu, sd, int(use.sum())


tab_over, tab_map, tab_air, tab_geo, tab_ev = st.tabs(
    ["Overview", "Map", "Airlines & roles", "Geometry", "Encounters & flight paths"])

# =============================================================================
# overview
# =============================================================================
with tab_over:
    wk = (ev_f.groupby("week_start")[[FC[m] for m in sel_metrics]].sum()
          .reindex(weeks, fill_value=0).rename(columns={FC[m]: LABEL[m] for m in sel_metrics}))
    wk_long = wk.reset_index().melt("week_start", var_name="Metric", value_name="Encounters")
    fig = px.line(wk_long, x="week_start", y="Encounters", color="Metric", markers=True,
                  color_discrete_map={LABEL[m]: COLOR[m] for m in METRICS},
                  labels={"week_start": "Week starting"}, title="Encounters per week")
    fig.update_traces(line=dict(width=2), marker=dict(size=8))
    if week != "All weeks":
        fig.add_vrect(x0=d0 - pd.Timedelta(days=d0.weekday()) - pd.Timedelta(days=3),
                      x1=d1 - pd.Timedelta(days=d1.weekday()) + pd.Timedelta(days=3),
                      fillcolor="rgba(128,128,128,0.15)", line_width=0)
    fig.update_layout(hovermode="x unified")
    st.plotly_chart(style(fig), width="stretch")

    c1, c2 = st.columns(2)
    with c1:
        if week != "All weeks" and span.days <= 31:
            days = pd.date_range(d0, d1).strftime("%Y-%m-%d")
            dd = ev.groupby("date")[[FC[m] for m in sel_metrics]].sum().reindex(days, fill_value=0)
            dd.index = pd.to_datetime(dd.index).strftime("%a %b %d")
            dd = dd.rename(columns={FC[m]: LABEL[m] for m in sel_metrics})
            dl = dd.reset_index(names="Day").melt("Day", var_name="Metric", value_name="Encounters")
            fig = px.bar(dl, x="Day", y="Encounters", color="Metric", barmode="group", title="Encounters per day",
                         color_discrete_map={LABEL[m]: COLOR[m] for m in METRICS})
        else:
            dd = ev.groupby("date").size().rename("Encounters").reset_index()
            fig = px.bar(dd, x="date", y="Encounters", title="Encounters per day",
                         color_discrete_sequence=[ONE])
        fig.update_traces(marker_line_width=0)
        st.plotly_chart(style(fig, 320), width="stretch")
    with c2:
        hh = ev.groupby("hour").size().reindex(range(24), fill_value=0).rename("Encounters").reset_index()
        fig = px.bar(hh, x="hour", y="Encounters", title="Encounters by hour of day (local)",
                     color_discrete_sequence=[ONE], labels={"hour": "Hour"})
        fig.update_xaxes(dtick=2)
        st.plotly_chart(style(fig, 320, legend=False), width="stretch")

    st.subheader("Encounters compared with the usual level")
    c1, c2, _ = st.columns([2, 1, 2])
    sig_m = c1.selectbox("Metric", sel_metrics, format_func=lambda m: LABEL[m], key="sig_metric",
                         index=sel_metrics.index("tcas_proj") if "tcas_proj" in sel_metrics else 0)
    gran = c2.radio("Per", ["Week", "Day"], horizontal=True, key="sig_gran")
    all_days = pd.date_range(d_min, d_max).strftime("%Y-%m-%d")
    dly = pd.DataFrame({"date": all_days,
                        "n": ev_f[ev_f[FC[sig_m]] == 1].groupby("date").size().reindex(all_days, fill_value=0).to_numpy()})
    dly = dly.merge(load_daily(airport), on="date", how="left")
    has = lambda c: c in dly.columns and dly[c].notna().any()
    expo_col = next((c for c in ("n_flights_box", "pairs_analyzed") if has(c)), None)
    area_nm = np.inf                       # area of the normalized chart (encounters and flights from the same area)
    _lim = meta.get("max_dist_nm")
    if _lim is not None and has(f"n_flights_{int(_lim)}nm"):      # data already limited to a radius: same radius for flights
        expo_col, area_nm = f"n_flights_{int(_lim)}nm", float(_lim)
    elif expo_col == "n_flights_box" and has("n_flights_30nm"):
        area = st.radio("Area for the normalized chart (encounters and flights counted in the same area)",
                        ["Whole study box", f"Within 30 NM of {meta.get('airport', airport)}"], horizontal=True,
                        key="norm_area")
        if area != "Whole study box":
            expo_col, area_nm = "n_flights_30nm", 30.0
    expo_name = {"n_flights_box": "flights in the study box", "n_flights_30nm": "flights within 30 NM",
                 "pairs_analyzed": "aircraft pairs analyzed"}.get(expo_col)
    _ea = apply_filters(ev_all, max_nm=area_nm)
    dly["n_area"] = _ea[_ea[FC[sig_m]] == 1].groupby("date").size().reindex(all_days, fill_value=0).to_numpy()
    ok = pd.Series(True, index=dly.index)
    if "hours_with_data" in dly.columns:
        ok &= dly["hours_with_data"].fillna(0) >= 20
    if expo_col:
        ok &= dly[expo_col].fillna(0) > 0
    dly["ok"] = ok
    dly["d"] = pd.to_datetime(dly["date"])
    if gran == "Week":
        dly["unit"] = dly["d"] - pd.to_timedelta(dly["d"].dt.day_of_week, unit="D")
        g = dly.groupby("unit")
        u = pd.DataFrame({"n": g["n"].sum(), "days": g.size(), "ok_days": g["ok"].sum(),
                          "n_ok": g.apply(lambda x: x.loc[x["ok"], "n_area"].sum(), include_groups=False)})
        if expo_col:
            u["expo"] = g.apply(lambda x: x.loc[x["ok"], expo_col].sum(), include_groups=False)
        u_raw = u["days"] == 7
        u_norm = u["ok_days"] >= 5
        unit_txt = "week"
    else:
        u = dly.set_index("d")[["n", "n_area", "ok"] + ([expo_col] if expo_col else [])].rename(columns={expo_col: "expo"})
        u["n_ok"], u["days"], u["ok_days"] = u["n_area"], 1, u["ok"].astype(int)
        u_raw = pd.Series(True, index=u.index) if "hours_with_data" not in dly.columns else u["ok"]
        u_norm = u["ok"]
        unit_txt = "day"
    note = np.where(u["days"] < 7, "partial week", "") if gran == "Week" else np.where(~u["ok"], "low data coverage", "")
    mu, sd, nu = sigma_chart(u.index, u["n"], u_raw.to_numpy(), f"{LABEL[sig_m]} encounters per {unit_txt}",
                             "Encounters", ".1f", "sig_raw", hover_extra=note)
    basis = ("full weeks" if gran == "Week" else
             "days with at least 20 h of OpenSky data" if "hours_with_data" in dly.columns else "days")
    st.caption(f"Mean and σ from {nu} {basis}; grey dots are left out of them. σ = standard deviation. "
               "Counts follow the sidebar filters. Circled = above +2σ.")
    if expo_col:
        u["rate"] = np.where(u["expo"] > 0, u["n_ok"] / u["expo"] * 1000.0, np.nan)
        mu2, sd2, nu2 = sigma_chart(u.index, u["rate"], u_norm.to_numpy(),
                                    f"{LABEL[sig_m]} encounters per 1,000 {expo_name}, per {unit_txt}",
                                    f"per 1,000 {expo_name}", ".2f", "sig_norm", hover_extra=note)
        if expo_col in ("n_flights_box", "n_flights_30nm"):
            where = ("the whole study box" if expo_col == "n_flights_box"
                     else f"30 NM of {meta.get('airport', airport)}")
            st.caption(f"Normalized = encounters / flights × 1,000, both counted within {where} (the sidebar distance "
                       "slider is not used here; the other filters are). Flights = all OpenSky flights (airline, GA and "
                       "helicopters) with at least one position in that area on that local day "
                       "(opensky_flight_counts_chicago.py). Days with less than 20 h of OpenSky data are left out"
                       f"{' (a week needs at least 5 good days)' if gran == 'Week' else ''}.")
        else:
            st.caption("Normalized = encounters / aircraft pairs analyzed by step 3 × 1,000 (no OpenSky flight counts "
                       "in the data yet; add region_counts_per_day.csv to get the rate per 1,000 flights).")
    else:
        st.caption("No daily exposure in the data (daily.parquet), so there is no normalized chart.")

    st.subheader("Duration")
    rows = []
    for m in sel_metrics:
        cur = ev[ev[FC[m]] == 1]
        rows.append({"Metric": LABEL[m], "Encounters": len(cur),
                     "Total duration": fmt_dur(cur[f"{m}_duration_s"].sum()),
                     "Median per encounter": fmt_dur(cur[f"{m}_duration_s"].median() if len(cur) else 0),
                     "Longest": fmt_dur(cur[f"{m}_duration_s"].max() if len(cur) else 0),
                     "Sustained (>= 3 points / 15 s)": int(cur[f"{m}_min3"].sum())})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.caption("Projected (PCPA) duration = number of 5 s points x 5 s. Proximity duration = seconds inside the box "
               "from positions interpolated to 1 s.")
    CAP = 180
    dl = pd.concat([ev.loc[ev[FC[m]] == 1, [f"{m}_duration_s"]].set_axis(["s"], axis=1).assign(Metric=LABEL[m])
                    for m in sel_metrics], ignore_index=True)
    c1, c2 = st.columns(2)
    with c1:
        if dl.empty:
            st.info("No encounters in this period.")
        else:
            dl["s_c"] = dl["s"].clip(upper=CAP)
            present = [LABEL[m] for m in sel_metrics if LABEL[m] in set(dl["Metric"])]
            fig = px.histogram(dl, x="s_c", color="Metric", facet_col="Metric", facet_col_wrap=2 if len(present) > 2 else 0,
                               color_discrete_map={LABEL[m]: COLOR[m] for m in METRICS},
                               category_orders={"Metric": present},
                               title=f"Duration per encounter, {PERIOD_TXT.lower() if week == 'All weeks' else PERIOD_TXT}",
                               labels={"s_c": "Seconds", "count": "Encounters"})
            fig.update_traces(xbins=dict(start=0, end=CAP + 5, size=5), marker_line_width=0.5,
                              marker_line_color="white")
            fig.for_each_annotation(lambda a: a.update(text=a.text.split("=")[-1]))
            fig.update_yaxes(matches=None, showticklabels=True, title=None)
            fig.update_xaxes(title=None)
            st.plotly_chart(style(fig, 420, legend=False), width="stretch", key="dur_hist")
            st.caption(f"5 s bins; the last bar holds everything of {CAP} s or longer. Metrics with no encounters in "
                       "this period are not shown.")
    with c2:
        wd = (ev_f.groupby("week_start").apply(
            lambda x: pd.Series({LABEL[m]: x.loc[x[FC[m]] == 1, f"{m}_duration_s"].sum() / 60.0 for m in sel_metrics}),
            include_groups=False).reindex(weeks, fill_value=0))
        wdl = wd.reset_index(names="week_start").melt("week_start", var_name="Metric", value_name="Minutes")
        fig = px.line(wdl, x="week_start", y="Minutes", color="Metric", markers=True, title="Total duration per week (minutes)",
                      color_discrete_map={LABEL[m]: COLOR[m] for m in METRICS}, labels={"week_start": "Week starting"})
        fig.update_traces(line=dict(width=2), marker=dict(size=7))
        fig.update_layout(hovermode="x unified")
        if week != "All weeks":
            fig.add_vrect(x0=d0 - pd.Timedelta(days=3), x1=d1 + pd.Timedelta(days=3),
                          fillcolor="rgba(128,128,128,0.15)", line_width=0)
        st.plotly_chart(style(fig, 420), width="stretch", key="dur_week")

# =============================================================================
# map
# =============================================================================
with tab_map:
    if ev.empty:
        st.info("No encounters for these filters.")
    else:
        c1, c2, c3 = st.columns([2, 2, 1])
        color_by = c1.radio("Dots coloured by", ["Severity"] + (["Scenario"] if HAS_SCEN else [])
                            + ["Lateral geometry", "Encounter type"], horizontal=True)
        show_heat = c2.toggle("Heatmap", value=True)
        heat_r = c3.slider("Heat radius (px)", 5, 60, 25) if show_heat else 25
        key = {"Severity": "severity", "Scenario": "scenario", "Lateral geometry": "lateral_geometry",
               "Encounter type": "encounter_type"}[color_by]
        cats = sorted(ev[key].dropna().unique())
        if key == "scenario":
            cats = [c for c in SCEN_ORDER if c in set(cats)]
        palette = {"severity": SEVERITY_COLOR, "scenario": SCEN_COLOR, "lateral_geometry": GEO_COLOR}.get(
            key, dict(zip(cats, ["#257de0", "#f47230", "#00b894", NEUTRAL])))
        mp = ev.reset_index(drop=True).assign(
            time=lambda d: d["event_time"].dt.strftime("%Y-%m-%d %H:%M:%S"),
            lat_sep=lambda d: d["closest_lat_nm"].round(3),
            vert_sep=lambda d: d["closest_vert_ft"].round(0))
        fig = go.Figure()
        add_airspace(fig, airport, AIRSPACE_SEL)
        if show_heat:
            fig.add_trace(go.Densitymap(lat=mp["lat"], lon=mp["lon"], radius=heat_r, showscale=False, opacity=0.65,
                                        colorscale=[[0, "rgba(253,224,197,0)"], [0.05, "rgba(253,224,197,0.55)"],
                                                    [0.35, "#f8a15e"], [0.7, "#e0622a"], [1, "#a8341b"]],
                                        hoverinfo="skip", name="Density"))
        for c in cats:
            g = mp[mp[key] == c]
            fig.add_trace(go.Scattermap(
                lat=g["lat"], lon=g["lon"], mode="markers", name=str(c),
                marker=dict(size=11, color=palette.get(c, NEUTRAL), opacity=0.9),
                customdata=g["event_id"],
                text=[f"<b>{p}</b><br>{t}<br>{mh}<br>closest {ls:.3f} NM / {vs:,.0f} ft<br>{a:,.0f} ft · {gm}"
                      for p, t, mh, ls, vs, a, gm in zip(g["pair"], g["time"], g["metrics_hit"], g["lat_sep"],
                                                        g["vert_sep"], g["mean_alt_ft"], g["scenario"] if HAS_SCEN else g["lateral_geometry"])],
                hovertemplate="%{text}<extra></extra>"))
        if AIRPORT_PINS != "None" and not load_airports(airport).empty:
            add_airports(fig, airport, AIRPORT_PINS)
        elif "airport_lat" in meta:
            fig.add_trace(go.Scattermap(lat=[meta["airport_lat"]], lon=[meta["airport_lon"]], mode="markers+text",
                                        marker=dict(size=14, color="#191919"), text=[ap_name],
                                        textposition="top right", name=ap_name, hoverinfo="skip",
                                        selected=dict(marker=dict(opacity=1)), unselected=dict(marker=dict(opacity=1))))
        fig.update_layout(map=dict(style="carto-positron", zoom=8.3,
                                   center=dict(lat=meta.get("airport_lat", float(mp["lat"].mean())),
                                               lon=meta.get("airport_lon", float(mp["lon"].mean())))),
                          height=600, margin=dict(l=0, r=0, t=0, b=0), clickmode="event+select",
                          legend=dict(orientation="h", y=1.0, x=0, title=None))
        st.caption(f"{len(mp):,} encounters, {PERIOD_TXT}. Click a dot to see the full flight paths below.")
        ms = st.plotly_chart(fig, width="stretch", on_select="rerun", selection_mode="points", key="enc_map")
        picked = None
        try:
            pts = ms.selection.points if ms and ms.selection else []
            if pts:
                picked = pts[0].get("customdata")
                picked = picked[0] if isinstance(picked, (list, tuple)) else picked
        except AttributeError:
            pass
        ids = mp.sort_values("event_time", ascending=False)["event_id"].tolist()
        lbl = mp.set_index("event_id").apply(lambda r: f"{r['time']}  {r['pair']}  ({r['metrics_hit']})", axis=1)
        idx = ids.index(picked) if picked in ids else 0
        chosen = st.selectbox("Encounter", ids, index=idx, format_func=lambda i: lbl[i], key=f"map_pick_{picked}")
        st.divider()
        show_encounter(mp[mp["event_id"] == chosen].iloc[0], key_prefix="map")

# =============================================================================
# airlines & roles
# =============================================================================
with tab_air:
    if ev.empty:
        st.info("No encounters for these filters.")
    else:
        sides = pd.concat([
            ev[["event_id", f"operator_{s}", f"role_group_{s}", f"role_airport_{s}", f"airport_role_{s}"]]
            .set_axis(["event_id", "operator", "role", "role_airport", "airport_role"], axis=1)
            for s in ("1", "2")], ignore_index=True)
        c1, c2 = st.columns(2)
        with c1:
            include_ga = st.checkbox("Include GA / other", value=False)
            ops = sides if include_ga else sides[sides["operator"] != "GA / other"]
            top = ops.drop_duplicates(["event_id", "operator"]).groupby("operator").size().nlargest(15)
            top = top.rename("Encounters").reset_index().sort_values("Encounters")
            fig = px.bar(top, y="operator", x="Encounters", orientation="h", title="Operators involved (top 15)",
                         color_discrete_sequence=[ONE], labels={"operator": ""}, text="Encounters")
            fig.update_traces(textposition="outside", cliponaxis=False)
            fig.update_layout(clickmode="event+select")
            ob = st.plotly_chart(style(fig, max(320, 26 * len(top) + 80), legend=False), width="stretch",
                                 on_select="rerun", selection_mode="points", key="op_bar")
            st.caption("Click a bar to see that airline's statistics below.")
        with c2:
            sides["Role"] = np.where(sides["role_airport"] != "", sides["role_airport"] + " " + sides["role"].str.lower(),
                                     sides["role"])
            rl = sides.groupby("Role").size().rename("Aircraft").reset_index().sort_values("Aircraft")
            fig = px.bar(rl, y="Role", x="Aircraft", orientation="h", title="Role of each aircraft",
                         color_discrete_sequence=[ONE], labels={"Role": ""}, text="Aircraft")
            fig.update_traces(textposition="outside", cliponaxis=False)
            st.plotly_chart(style(fig, max(320, 26 * len(rl) + 80), legend=False), width="stretch")

        c3, c4 = st.columns(2)
        with c3:
            et = ev.groupby("encounter_type").size().rename("Encounters").reset_index()
            fig = px.bar(et, x="encounter_type", y="Encounters", title="Encounter type",
                         color_discrete_sequence=[ONE], labels={"encounter_type": ""}, text="Encounters")
            st.plotly_chart(style(fig, 300, legend=False), width="stretch")
        with c4:
            pr = ev.assign(r=[" / ".join(sorted([a, b])) for a, b in zip(ev["role_group_1"], ev["role_group_2"])])
            pr = pr.groupby("r").size().rename("Encounters").reset_index().sort_values("Encounters")
            fig = px.bar(pr, y="r", x="Encounters", orientation="h", title="Role pair",
                         color_discrete_sequence=[ONE], labels={"r": ""}, text="Encounters")
            st.plotly_chart(style(fig, 300, legend=False), width="stretch")

        st.subheader("Airline table")
        oth = pd.concat([ev[["event_id", "operator_2"]].set_axis(["event_id", "other"], axis=1),
                         ev[["event_id", "operator_1"]].set_axis(["event_id", "other"], axis=1)], ignore_index=True)
        tab = sides.assign(other=oth["other"].to_numpy()).drop_duplicates(["event_id", "operator"])
        at = tab.pivot_table(index="operator", columns="role", values="event_id", aggfunc="count", fill_value=0)
        at.insert(0, "Encounters", tab.groupby("operator").size())
        at["vs airline"] = tab[tab["other"] != "GA / other"].groupby("operator").size()
        at["vs GA / other"] = tab[tab["other"] == "GA / other"].groupby("operator").size()
        at = at.fillna(0).astype(int).sort_values("Encounters", ascending=False)
        st.dataframe(at, width="stretch")

        st.divider()
        st.subheader("Airline details")
        op_list = at.index.tolist()
        picked_op = None
        try:
            pts = ob.selection.points if ob and ob.selection else []
            if pts:
                picked_op = pts[0].get("y")
        except AttributeError:
            pass
        op_default = picked_op if picked_op in op_list else next((o for o in op_list if o != "GA / other"), op_list[0])
        op = st.selectbox("Airline", op_list, index=op_list.index(op_default), key=f"op_pick_{picked_op}",
                          format_func=lambda o: f"{o}  ({at.loc[o, 'Encounters']} encounters)")
        show_airline(op)

# =============================================================================
# geometry
# =============================================================================
with tab_geo:
    if ev.empty:
        st.info("No encounters for these filters.")
    else:
        if HAS_SCEN:
            c1, c2 = st.columns(2)
            with c1:
                sv = ev.assign(Method=np.where(ev["scenario_method"] == "Random Forest", "Random Forest",
                                               "Heading only (short track)"))
                sv = sv.groupby(["scenario", "Method"]).size().rename("Encounters").reset_index()
                fig = px.bar(sv, y="scenario", x="Encounters", color="Method", orientation="h",
                             title="Encounter scenario", labels={"scenario": ""},
                             category_orders={"scenario": SCEN_ORDER},
                             color_discrete_map={"Random Forest": ONE, "Heading only (short track)": "#b9a9f2"})
                fig.update_traces(marker_line_width=2, marker_line_color="white")
                st.plotly_chart(style(fig, 340), width="stretch", key="geo_scen")
            with c2:
                rf_ = ev[ev["scenario_method"] == "Random Forest"]
                fig = px.strip(rf_, x="scenario_confidence", y="scenario", color="scenario", color_discrete_map=SCEN_COLOR,
                               category_orders={"scenario": SCEN_ORDER}, hover_name="pair",
                               labels={"scenario_confidence": "Model confidence (probability of the class)", "scenario": ""},
                               title="Random Forest confidence")
                fig.update_traces(marker=dict(size=7, opacity=0.6))
                fig.update_xaxes(range=[0, 1.02], tickformat=".0%")
                st.plotly_chart(style(fig, 340, legend=False), width="stretch", key="geo_conf")
            n_rf = int((ev["scenario_method"] == "Random Forest").sum())
            st.caption(SCEN_HELP + f" Here {n_rf:,} of {len(ev):,} encounters used the Random Forest"
                       + (f" (trained on {meta['scenario_training']})." if meta.get("scenario_training") else ".")
                       + " Low-confidence ones are worth a spot check in the Encounters tab.")
            st.divider()
        c1, c2 = st.columns(2)
        with c1:
            order = ["Head-on", "Crossing", "Converging / overtaking", "Unknown"]
            lg = ev.groupby("lateral_geometry").size().reindex(order).dropna().rename("Encounters").reset_index()
            fig = px.bar(lg, x="lateral_geometry", y="Encounters", title="Lateral geometry (heading difference)",
                         color_discrete_sequence=[ONE], labels={"lateral_geometry": ""}, text="Encounters")
            st.plotly_chart(style(fig, 300, legend=False), width="stretch")
            st.caption("Head-on >= 135°, crossing 45-135°, converging / overtaking < 45°.")
        with c2:
            vg = ev.groupby("vertical_geometry").size().rename("Encounters").reset_index().sort_values("Encounters")
            fig = px.bar(vg, y="vertical_geometry", x="Encounters", orientation="h", title="Vertical geometry",
                         color_discrete_sequence=[ONE], labels={"vertical_geometry": ""}, text="Encounters")
            st.plotly_chart(style(fig, 300, legend=False), width="stretch")
            st.caption("Climbing / descending = more than 300 ft/min within 30 s of the encounter.")

        c3, c4 = st.columns(2)
        with c3:
            sc = ev.assign(lat_ft=(ev["closest_lat_nm"] * FT_PER_NM).round(0))
            fig = px.scatter(sc, x="closest_lat_nm", y="closest_vert_ft", color="outcome",
                             color_discrete_map=OUTCOME_COLOR, category_orders={"outcome": list(OUTCOME_COLOR)[::-1]},
                             hover_name="pair", hover_data={"metrics_hit": True, "lat_ft": True, "mean_alt_ft": ":.0f",
                                                            "data_flag": True, "closest_source": True},
                             labels={"closest_lat_nm": "Closest lateral distance (NM)", "closest_vert_ft": "Vertical at closest (ft)",
                                     "metrics_hit": "Metrics", "mean_alt_ft": "Altitude (ft)", "outcome": "",
                                     "lat_ft": "Lateral (ft)", "data_flag": "Data check", "closest_source": "From"},
                             title="Closest approach (real positions)")
            fig.update_traces(marker=dict(size=8, line=dict(width=1, color="white")))
            fig.add_shape(type="rect", x0=0, y0=0, x1=NMAC_LAT_NM, y1=NMAC_VERT_FT, line=dict(color=NEUTRAL, dash="dot"))
            fig.add_annotation(x=NMAC_LAT_NM, y=NMAC_VERT_FT, text="NMAC box", showarrow=False, xanchor="left",
                               yanchor="bottom", font=dict(color=NEUTRAL))
            st.plotly_chart(style(fig, 420), width="stretch", key="geo_closest")
            st.caption("Colour = did the pair really get inside the box (from positions interpolated to 1 s), for "
                       "every encounter in the filters. Drag to zoom, double-click to reset. Closest approach = time of the smallest "
                       "horizontal distance, and the vertical distance at that same time. Encounters that reached the TCAS "
                       "box use step 3's measurement; the others are computed the same way from the flight paths. "
                       "The TCAS TA box is not drawn because its size depends on altitude.")
        with c4:
            ab = ev.assign(band=(ev["mean_alt_ft"] // 1000 * 1000).astype(int))
            ab = ab.groupby("band").size().rename("Encounters").reset_index()
            ab["Altitude band"] = ab["band"].map(lambda b: f"{b:,}-{b + 1000:,}")
            fig = px.bar(ab, y="Altitude band", x="Encounters", orientation="h", title="Altitude (ft MSL)",
                         color_discrete_sequence=[ONE], labels={"Altitude band": ""})
            st.plotly_chart(style(fig, 360, legend=False), width="stretch")

        st.divider()
        st.subheader("Did the projected encounters really happen?")
        rows_ = []
        for m in ("tcas_proj", "nmac_proj"):
            if m not in sel_metrics:
                continue
            p_ = ev[ev[FC[m]] == 1]
            if p_.empty:
                continue
            n = len(p_)
            for box, col in (("TCAS TA box", f"{m}_then_tcas"), ("NMAC box", f"{m}_then_nmac")):
                if col not in p_.columns:
                    continue
                v_ = p_[col].replace("", "not checked (no flight path)")
                cnt = lambda k: f"{int((v_ == k).sum()):,} ({(v_ == k).mean():.1%})"
                rows_.append({"Projected": LABEL[m], "Encounters": n, "Real proximity": box,
                              "Entered after the projection": cnt("entered after the projection"),
                              "Already inside when first projected": cnt("already inside when first projected"),
                              "Entered at another time": cnt("entered at another time"),
                              "Never entered": cnt("never entered")})
        if rows_:
            st.dataframe(pd.DataFrame(rows_), hide_index=True, width="stretch")
            st.caption("For each pair, in time order: did the pair really get inside the box (positions interpolated "
                       "to 1 s, untrusted positions left out) from its first projected point until 60 s after its last "
                       "projected point? 'Already inside' = the pair was inside the box at the first projected point or "
                       "up to 60 s before it, so the projection came late. 'Another time' = inside the box only outside "
                       "that window. Projected points use positions that passed the noise re-check.")

        st.subheader("Very close pairs")
        c1, c2 = st.columns(2)
        lim_nm = c1.number_input("Closest lateral below (NM)", 0.0, 1.0, round(NMAC_LAT_NM, 3), 0.01, format="%.3f")
        lim_ft = c2.number_input("and vertical below (ft)", 0, 1000, int(NMAC_VERT_FT), 25)
        vc = ev[(ev["closest_lat_nm"] <= lim_nm) & (ev["closest_vert_ft"] <= lim_ft)].sort_values("closest_lat_nm")
        if vc.empty:
            st.info("No pairs that close in this period and filters.")
        else:
            vc = vc.reset_index(drop=True)
            vt = vc.assign(Time=vc["event_time"].dt.strftime("%Y-%m-%d %H:%M:%S"),
                           **{"Lateral (NM)": vc["closest_lat_nm"].round(3), "Lateral (ft)": (vc["closest_lat_nm"] * FT_PER_NM).round(0),
                              "Vertical (ft)": vc["closest_vert_ft"].round(0), "Altitude (ft)": vc["mean_alt_ft"].round(0),
                              "Seconds in NMAC box": vc["nmac_prox_duration_s"].round(0),
                              "Speeds (kt)": [f"{a:,.0f} / {b:,.0f}" for a, b in zip(vc["speed_1"], vc["speed_2"])]})
            cols_ = ["Time", "callsign_1", "callsign_2", "Lateral (NM)", "Lateral (ft)", "Vertical (ft)", "Seconds in NMAC box",
                     "Altitude (ft)", "Speeds (kt)", "data_flag"]
            st.caption(f"{len(vc)} pairs. Two airliners a few hundred feet apart at the same altitude are almost "
                       "always a position-data problem; the Data check column says what looks wrong. Click a row to "
                       "see the flight paths.")
            sv = st.dataframe(vt[cols_].rename(columns={"callsign_1": "Aircraft 1", "callsign_2": "Aircraft 2",
                                                       "data_flag": "Data check"}),
                              hide_index=True, width="stretch", height=300, on_select="rerun",
                              selection_mode="single-row", key="vc_tbl")
            st.download_button("Download these pairs (CSV)", vc.drop(columns=["metrics_hit"]).to_csv(index=False).encode(),
                               file_name=f"{ap_name}_very_close_pairs.csv", mime="text/csv")
            rows_sel = sv.selection.rows if sv and sv.selection else []
            if rows_sel:
                show_encounter(vc.iloc[rows_sel[0]], key_prefix="vc")

with tab_ev:
    if ev.empty:
        st.info("No encounters for these filters.")
    else:
        tbl = ev.sort_values("event_time", ascending=False).assign(
            Time=lambda d: d["event_time"].dt.strftime("%Y-%m-%d %H:%M"),
            **{"Closest lateral (NM)": lambda d: d["closest_lat_nm"].round(3),
               "Vertical (ft)": lambda d: d["closest_vert_ft"].round(0),
               "Altitude (ft)": lambda d: d["mean_alt_ft"].round(0),
               "Dist (NM)": lambda d: d["dist_to_airport_nm"].round(1)})
        for m in sel_metrics:
            tbl[f"{SHORT[m]} (s)"] = np.where(tbl[FC[m]] == 1, tbl[f"{m}_duration_s"].map(lambda v: f"{v:.0f}"), "")
        show = (["Time", "callsign_1", "callsign_2", "metrics_hit"] + (["scenario"] if HAS_SCEN else [])
                + ["lateral_geometry", "airport_role_1", "airport_role_2"]
                + [f"{SHORT[m]} (s)" for m in sel_metrics]
                + ["Closest lateral (NM)", "Vertical (ft)", "Altitude (ft)", "Dist (NM)", "encounter_type", "data_flag"])
        tbl = tbl.reset_index(drop=True)
        st.caption("Click a row to see the flight paths.")
        sel = st.dataframe(tbl[show].rename(columns={"callsign_1": "Aircraft 1", "callsign_2": "Aircraft 2",
                                                     "metrics_hit": "Metrics", "lateral_geometry": "Heading geometry",
                                                     "scenario": "Scenario",
                                                     "airport_role_1": "Role 1", "airport_role_2": "Role 2",
                                                     "encounter_type": "Type", "data_flag": "Data check"}),
                           hide_index=True, width="stretch", height=330, on_select="rerun", selection_mode="single-row")
        rows = sel.selection.rows if sel and sel.selection else []
        i = rows[0] if rows else 0
        st.download_button("Download these encounters (CSV)",
                           ev.drop(columns=["metrics_hit"]).to_csv(index=False).encode(),
                           file_name=f"{ap_name}_encounters_{d0:%Y%m%d}_{d1:%Y%m%d}.csv", mime="text/csv")
        st.divider()
        show_encounter(tbl.iloc[i])

if SHOW_EXCLUDED_TABLE and EXCLUDED is not None and len(EXCLUDED):
    with tab_ev:
        _d = pd.to_datetime(EXCLUDED["date"])
        xe = EXCLUDED[(_d >= d0) & (_d <= d1)].sort_values("event_time", ascending=False).reset_index(drop=True)
        st.divider()
        st.subheader(f"Excluded: data problem ({len(xe):,} in this period, {len(EXCLUDED):,} in all)")
        st.caption("These pairs were flagged by steps 4+5 but are left out of every count, chart and map, because the "
                   "encounter disappears when the untrusted positions are left out. Reasons: a position that does not "
                   "fit the aircraft's own speed and track, a frozen position (fixed-wing below 30 kt), a ground-speed "
                   "spike, a first/last or isolated position with nothing around it to confirm it, an aircraft seen "
                   "for less than 1 minute, or two airliners on one approach line closer than 0.25 NM or flying "
                   "together (positions of two aircraft mixed up). Click a row to see the flight paths.")
        if not xe.empty:
            xe["metrics_hit"] = xe.apply(lambda r: ", ".join(SHORT[m] for m in METRICS if r.get(f"{m}_raw", 0) == 1), axis=1)
            xt = xe.assign(Time=xe["event_time"].dt.strftime("%Y-%m-%d %H:%M:%S"),
                           **{"Lateral (NM)": xe["closest_lat_nm"].round(3), "Vertical (ft)": xe["closest_vert_ft"].round(0),
                              "Altitude (ft)": xe["mean_alt_ft"].round(0)})
            xs = st.dataframe(xt[["Time", "callsign_1", "callsign_2", "metrics_hit", "Lateral (NM)", "Vertical (ft)",
                                  "Altitude (ft)", "noise_reason"]]
                              .rename(columns={"callsign_1": "Aircraft 1", "callsign_2": "Aircraft 2",
                                               "metrics_hit": "Reported as", "noise_reason": "Why excluded"}),
                              hide_index=True, width="stretch", height=300, on_select="rerun",
                              selection_mode="single-row", key="excl_tbl")
            st.download_button("Download excluded pairs (CSV)", xe.to_csv(index=False).encode(),
                               file_name=f"{ap_name}_excluded_data_problem.csv", mime="text/csv")
            xr = xs.selection.rows if xs and xs.selection else []
            if xr:
                show_encounter(xe.iloc[xr[0]], key_prefix="excl")
