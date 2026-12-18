---
title: Weekly Airborne Encounter Report
emoji: ✈️
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 8501
pinned: false
---

# Weekly airborne encounter dashboard (ORD first)

Streamlit app that shows, per week, the airborne encounters around an airport for four metrics:

| Metric | Meaning | Duration |
|---|---|---|
| NMAC proximity | real distance inside 500 ft / 100 ft | seconds inside the box (1 s interpolation) |
| NMAC projected (PCPA) | predicted closest point inside 500 ft / 100 ft, tCPA <= 30 s | PCPA points x 5 s |
| TCAS proximity | real distance inside the TCAS TA box (DMOD / ZTHR by altitude) | seconds inside the box |
| TCAS projected (PCPA) | TCAS TA thresholds (TAU / DMOD / ZTHR by altitude band) | PCPA points x 5 s |

Pages: weekly KPIs with change vs the previous week, weekly trend, per-day and per-hour counts,
duration table, map, operators and arrival / departure / en route roles, encounter geometry
(head-on / crossing / converging, climbing / level / descending), closest-approach scatter, and an
encounter list where clicking a row shows both flight paths, altitude profiles and separation.
"Sustained" switch = at least 3 consecutive PCPA points, or at least 15 s inside the proximity box.

## Pipeline

1. `pcpa_v4_tcas_ta.py` (step 3) -> day folders with `aria_scores_grouped_AT_LEAST_ONE_MULTIENGINE.csv`
   and `pair_closest_approach.csv`
2. `pcpa_postprocess_steps4and5.py` version (8) -> `postprocess/pcpa_event_report_<dates>.csv`
3. `prepare_dashboard_data.py` (step 7, this folder): set `RESULTS_ROOT`, `CLEANED_ROOT` at the top, run it.
   It writes `data/ORD/events.parquet`, `tracks.parquet` (full flight segments of both aircraft, or +/- TRACK_WINDOW_MIN),
   `points.parquet` and `meta.json`. Only this `data/` folder goes online, not the raw files.
   `SOURCE = "ta"` reads the TCAS TA results (all 4 metrics). `SOURCE = "v3"` reads the older PCPA v3 results
   (day folders' `*_AIRBORNE_PCPA_ROWS.csv` from steps 4+5 version 5/6): projected metrics only, with the v3
   fixed boxes; the proximity metrics are hidden and a note says so.
   For another airport: change `AIRPORT`, `AIRPORT_ICAO`, `AIRPORT_LAT/LON`; it gets its own folder
   and appears in the Airport menu.

The `data/ORD` shipped now is DEMO data (`tools/make_demo_data.py`: one real day, 2026-06-20,
copied over 10 weeks with random NMAC flags). The app shows a banner while `meta.json` says `demo`.
Running step 7 on the real results replaces it.

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```
Opens http://localhost:8501.

## Put it online (later)

GitHub: push this folder as a repository (data folder included; keep files < 100 MB).
Hugging Face: create a Space with the **Docker** SDK and push the same files (this README's header
and the `Dockerfile` are already set up for it). Streamlit Community Cloud also works straight from
the GitHub repository (main file `app.py`).
