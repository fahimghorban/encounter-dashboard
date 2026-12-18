# -*- coding: utf-8 -*-
"""
Make DEMO data for the dashboard from one real day of prepared data.

The encounters of the real day are copied to random days over N_WEEKS weeks (shifted by whole
days, with their tracks and points), and a few are flagged as NMAC so every chart has
something to show. meta.json gets "demo": true and the app shows a banner. Counts are NOT real.

    python tools/make_demo_data.py <real data folder> <demo output folder>
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

N_WEEKS = 10
SEED = 7


def main(src: Path, dst: Path):
    rng = np.random.default_rng(SEED)
    ev = pd.read_parquet(src / "events.parquet")
    tr = pd.read_parquet(src / "tracks.parquet")
    pt = pd.read_parquet(src / "points.parquet") if (src / "points.parquet").exists() else pd.DataFrame()
    base_day = pd.Timestamp(ev["date"].min())
    last_monday = base_day - pd.Timedelta(days=base_day.weekday())
    first_monday = last_monday - pd.Timedelta(weeks=N_WEEKS - 1)
    E, T, P = [], [], []
    k = 0
    for w in range(N_WEEKS):
        n = int(rng.integers(len(ev) // 2, len(ev) * 2))
        for _ in range(n):
            i = int(rng.integers(len(ev)))
            day = first_monday + pd.Timedelta(weeks=w, days=int(rng.integers(7)))
            shift = day - base_day
            e = ev.iloc[[i]].copy()
            old = e["event_id"].iloc[0]
            new = f"{day:%Y-%m-%d}|demo{k:05d}|" + old.split("|", 1)[1]
            k += 1
            e["event_id"] = new
            for c in ("first_time", "last_time", "closest_time", "event_time"):
                e[c] = e[c] + shift
            e["date"] = f"{day:%Y-%m-%d}"
            e["week_start"] = f"{day - pd.Timedelta(days=day.weekday()):%Y-%m-%d}"
            jit = rng.normal(0, 0.03, 2)
            e["lat"] += jit[0]
            e["lon"] += jit[1]
            if rng.random() < 0.08:   # demo NMAC flags
                for m in ("nmac_prox", "nmac_proj"):
                    if rng.random() < 0.6:
                        e[m] = 1
                        pts = int(rng.integers(1, 5))
                        e[f"{m}_points"] = pts
                        e[f"{m}_duration_s"] = pts * 5
                        e[f"{m}_max_consecutive"] = pts
                        e[f"{m}_min3"] = int(pts >= 3)
            E.append(e)
            t = tr[tr["event_id"] == old].copy()
            t["event_id"] = new
            t["timestamp"] = t["timestamp"] + shift
            t["lat"] += jit[0]
            t["lon"] += jit[1]
            T.append(t)
            if not pt.empty:
                p = pt[pt["event_id"] == old].copy()
                p["event_id"] = new
                p["timestamp"] = p["timestamp"] + shift
                for s in ("1", "2"):
                    p[f"lat_{s}"] += jit[0]
                    p[f"lon_{s}"] += jit[1]
                P.append(p)
    dst.mkdir(parents=True, exist_ok=True)
    pd.concat(E, ignore_index=True).to_parquet(dst / "events.parquet", index=False)
    pd.concat(T, ignore_index=True).to_parquet(dst / "tracks.parquet", index=False)
    if P:
        pd.concat(P, ignore_index=True).to_parquet(dst / "points.parquet", index=False)
    meta = json.loads((src / "meta.json").read_text())
    allev = pd.concat(E, ignore_index=True)
    meta.update({"first_day": str(allev["date"].min()), "last_day": str(allev["date"].max()), "demo": True, "demo_note": f"Built from the real day {base_day:%Y-%m-%d} copied over {N_WEEKS} weeks; "
                                           "some NMAC flags added at random. Counts are not real."})
    (dst / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"Demo data: {k} encounters over {N_WEEKS} weeks -> {dst}")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
