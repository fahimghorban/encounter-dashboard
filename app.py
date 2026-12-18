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
    return ev, meta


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
    st.caption(f"Data: {meta.get('first_day', '?')} to {meta.get('last_day', '?')} · built {meta.get('built', '?')}  \n"
               "Times are local.")

if not sel_metrics:
    st.warning("Pick at least one metric.")
    st.stop()

FC = flag_cols(sustained)


def apply_filters(d: pd.DataFrame) -> pd.DataFrame:
    d = d[d["dist_to_airport_nm"] <= radius + 1e-9]
    d = d[d["mean_alt_ft"].between(alt_rng[0], alt_rng[1])]
    d = d[d["encounter_type"].isin(sel_types)]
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


def show_encounter(e: pd.Series, key_prefix: str = "ev"):
    eid = e["event_id"]
    tr_e = rows_of(tracks, eid)
    pt_e = rows_of(points, eid)
    name = {"1": str(e["callsign_1"]), "2": str(e["callsign_2"])}

    st.markdown(f"#### {name['1']} and {name['2']}  \n"
                f"{e['event_time']:%a %b %d, %Y %H:%M:%S} local · {e['metrics_hit']} · {e['lateral_geometry']} · "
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
        sep.append(f"closest lateral {e['closest_lat_nm'] * 6076.12:,.0f} ft with {e['closest_vert_ft']:,.0f} ft vertical")
    if pd.notna(e.get("min_projected_dL_nm")):
        sep.append(f"projected miss {e['min_projected_dL_nm'] * 6076.12:,.0f} ft / {e['min_projected_dZ_ft']:,.0f} ft "
                   f"in {e['min_tCPA_s']:.0f} s")
    if sep:
        c2.caption("; ".join(sep).capitalize())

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
                                            text=[f"PCPA {x:%H:%M:%S}<br>projected {dl * 6076.12:,.0f} ft / {dz:,.0f} ft "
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
                                subplot_titles=("Lateral distance (ft)", "Vertical distance (ft)"))
            fig.add_trace(go.Scatter(x=sp["timestamp"], y=sp["lateral_ft"], mode="lines", name="Lateral",
                                     line=dict(width=2, color=COLOR["tcas_prox"])), row=1, col=1)
            fig.add_trace(go.Scatter(x=sp["timestamp"], y=sp["vertical_ft"], mode="lines", name="Vertical",
                                     line=dict(width=2, color=COLOR["tcas_proj"])), row=2, col=1)
            fig.add_hline(y=NMAC_LAT_FT, line=dict(color=NEUTRAL, dash="dot"), row=1, col=1,
                          annotation_text="NMAC 500 ft", annotation_position="top left")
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

# =============================================================================
# map
# =============================================================================
with tab_map:
    if ev.empty:
        st.info("No encounters for these filters.")
    else:
        c1, c2, c3 = st.columns([2, 2, 1])
        color_by = c1.radio("Dots coloured by", ["Severity", "Lateral geometry", "Encounter type"], horizontal=True)
        show_heat = c2.toggle("Heatmap", value=True)
        heat_r = c3.slider("Heat radius (px)", 5, 60, 25) if show_heat else 25
        key = {"Severity": "severity", "Lateral geometry": "lateral_geometry", "Encounter type": "encounter_type"}[color_by]
        cats = sorted(ev[key].dropna().unique())
        palette = SEVERITY_COLOR if key == "severity" else dict(zip(cats, ["#257de0", "#f47230", "#00b894", NEUTRAL]))
        mp = ev.reset_index(drop=True).assign(
            time=lambda d: d["event_time"].dt.strftime("%Y-%m-%d %H:%M:%S"),
            lat_sep=lambda d: (d["closest_lat_nm"] * 6076.12).round(0),
            vert_sep=lambda d: d["closest_vert_ft"].round(0))
        fig = go.Figure()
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
                text=[f"<b>{p}</b><br>{t}<br>{mh}<br>closest {ls:,.0f} ft / {vs:,.0f} ft<br>{a:,.0f} ft · {gm}"
                      for p, t, mh, ls, vs, a, gm in zip(g["pair"], g["time"], g["metrics_hit"], g["lat_sep"],
                                                        g["vert_sep"], g["mean_alt_ft"], g["lateral_geometry"])],
                hovertemplate="%{text}<extra></extra>"))
        if "airport_lat" in meta:
            fig.add_trace(go.Scattermap(lat=[meta["airport_lat"]], lon=[meta["airport_lon"]], mode="markers+text",
                                        marker=dict(size=14, color="#191919"), text=[ap_name],
                                        textposition="top right", name=ap_name, hoverinfo="skip"))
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
            st.plotly_chart(style(fig, max(320, 26 * len(top) + 80), legend=False), width="stretch")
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

# =============================================================================
# geometry
# =============================================================================
with tab_geo:
    if ev.empty:
        st.info("No encounters for these filters.")
    else:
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
            sc = ev.assign(lat_ft=ev["closest_lat_nm"] * 6076.12)
            fig = px.scatter(sc, x="lat_ft", y="closest_vert_ft", color="severity", color_discrete_map=SEVERITY_COLOR,
                             hover_name="pair", hover_data={"metrics_hit": True, "mean_alt_ft": ":.0f"},
                             labels={"lat_ft": "Closest lateral distance (ft)", "closest_vert_ft": "Vertical at closest (ft)",
                                     "metrics_hit": "Metrics", "mean_alt_ft": "Altitude (ft)", "severity": ""},
                             title="Closest approach")
            fig.add_shape(type="rect", x0=0, y0=0, x1=NMAC_LAT_FT, y1=NMAC_VERT_FT, line=dict(color=NEUTRAL, dash="dot"))
            fig.add_annotation(x=NMAC_LAT_FT, y=NMAC_VERT_FT, text="NMAC box", showarrow=False, xanchor="left",
                               yanchor="bottom", font=dict(color=NEUTRAL))
            fig.update_traces(marker=dict(size=9, line=dict(width=1, color="white")))
            st.plotly_chart(style(fig, 360), width="stretch")
        with c4:
            ab = ev.assign(band=(ev["mean_alt_ft"] // 1000 * 1000).astype(int))
            ab = ab.groupby("band").size().rename("Encounters").reset_index()
            ab["Altitude band"] = ab["band"].map(lambda b: f"{b:,}-{b + 1000:,}")
            fig = px.bar(ab, y="Altitude band", x="Encounters", orientation="h", title="Altitude (ft MSL)",
                         color_discrete_sequence=[ONE], labels={"Altitude band": ""})
            st.plotly_chart(style(fig, 360, legend=False), width="stretch")

with tab_ev:
    if ev.empty:
        st.info("No encounters for these filters.")
    else:
        tbl = ev.sort_values("event_time", ascending=False).assign(
            Time=lambda d: d["event_time"].dt.strftime("%Y-%m-%d %H:%M"),
            **{"Closest lateral (ft)": lambda d: (d["closest_lat_nm"] * 6076.12).round(0),
               "Vertical (ft)": lambda d: d["closest_vert_ft"].round(0),
               "Altitude (ft)": lambda d: d["mean_alt_ft"].round(0),
               "Dist (NM)": lambda d: d["dist_to_airport_nm"].round(1)})
        for m in sel_metrics:
            tbl[f"{SHORT[m]} (s)"] = np.where(tbl[FC[m]] == 1, tbl[f"{m}_duration_s"].map(lambda v: f"{v:.0f}"), "")
        show = (["Time", "callsign_1", "callsign_2", "metrics_hit", "lateral_geometry", "airport_role_1", "airport_role_2"]
                + [f"{SHORT[m]} (s)" for m in sel_metrics]
                + ["Closest lateral (ft)", "Vertical (ft)", "Altitude (ft)", "Dist (NM)", "encounter_type"])
        tbl = tbl.reset_index(drop=True)
        st.caption("Click a row to see the flight paths.")
        sel = st.dataframe(tbl[show].rename(columns={"callsign_1": "Aircraft 1", "callsign_2": "Aircraft 2",
                                                     "metrics_hit": "Metrics", "lateral_geometry": "Geometry",
                                                     "airport_role_1": "Role 1", "airport_role_2": "Role 2",
                                                     "encounter_type": "Type"}),
                           hide_index=True, width="stretch", height=330, on_select="rerun", selection_mode="single-row")
        rows = sel.selection.rows if sel and sel.selection else []
        i = rows[0] if rows else 0
        st.download_button("Download these encounters (CSV)",
                           ev.drop(columns=["metrics_hit"]).to_csv(index=False).encode(),
                           file_name=f"{ap_name}_encounters_{d0:%Y%m%d}_{d1:%Y%m%d}.csv", mime="text/csv")
        st.divider()
        show_encounter(tbl.iloc[i])
