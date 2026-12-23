#!/usr/bin/env python3
"""
closest_approach.py -- bug check for "chokepoint never reached". For each port
(replicate seeding), run the sim, then compute the CLOSEST that ANY infected
vessel ever came to each chokepoint (over its whole track, not just the slot it
was infected). Interpretation:
  * closest approach < 200 km but chokepoint marked NOT reached  -> the breach
    rule (which only tests a vessel in the slot it becomes infected) is hiding a
    real reach -> definition problem, not a geography problem.
  * closest approach a few hundred km (200-600)                  -> near miss;
    radius/definition sensitive.
  * closest approach thousands of km                             -> the infection
    genuinely never got there.

Usage:
  python closest_approach.py --data data/rate_1pct.parquet --out-dir results/agg
"""
import argparse, os, csv, time
import numpy as np
import engine as E
from compare_table2 import REGION_PORT

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out-dir", default="results/agg")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    ds = E.load_dataset(a.data)
    codes, lat, lon = ds["codes"], ds["lat"], ds["lon"]
    rows = []
    for region, port in REGION_PORT.items():
        plat, plon = E.SEEDING_PORTS[port]
        pool, start_si = E.candidate_set(ds, plat, plon, E.DIST_KM)
        t0 = time.time()
        ninf, metrics, state = E.run_core(ds, set(pool), start_si, E.DIST_KM, return_state=True)
        inf_rows = state[codes]                       # boolean over all position rows
        ilat, ilon = lat[inf_rows], lon[inf_rows]
        print(f"\n=== {region} / {port}  (infected={ninf}, {time.time()-t0:.0f}s) ===")
        print(f"{'chokepoint':18} {'reached?':9} {'closest_km':>11}")
        for tname, tpos in E.TARGET_LOCATIONS.items():
            d = E.haversine_km(tpos["lat"], tpos["lon"], ilat, ilon)
            mn = float(d.min()) if len(d) else float("nan")
            reached = metrics[tname] is not None
            flag = "" if reached else ("  <-- within 200km but NOT reached!" if mn < 200
                                       else ("  near-miss" if mn < 600 else ""))
            print(f"{tname:18} {('YES' if reached else 'no'):9} {mn:>11.1f}{flag}")
            rows.append({"region": region, "port": port, "chokepoint": tname,
                         "reached": reached, "closest_km": round(mn, 1),
                         "breach_radius_km": E.TARGET_RADIUS_KM, "n_infected": ninf})
    out = os.path.join(a.out_dir, "closest_approach.csv")
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["region", "port", "chokepoint", "reached",
                                          "closest_km", "breach_radius_km", "n_infected"])
        w.writeheader(); w.writerows(rows)
    print(f"\nwrote {out}  (breach radius = {E.TARGET_RADIUS_KM} km)")

if __name__ == "__main__":
    main()
