#!/usr/bin/env python3
"""
compare_table2.py -- validation (c): compare rerun time-to-infection against the
paper's published Table II (1% rate, in DAYS), per starting port and chokepoint.

Reports, per (port, chokepoint): n reached, rerun median/min/max (days), the
Table II value, whether Table II falls inside the rerun [min,max] and the IQR,
and the absolute gap to the median.

Also checks the REPEATED-VALUE pattern the reviewer flagged: identical Table II
values across different starting ports (a signature of shared infection state /
a common breach vessel, which independent single-random-victim runs should not
reproduce). It reports whether the reruns reproduce each repeated group.

Usage:
  python compare_table2.py --in-csv results/reruns.csv [--out-dir results/agg]
"""
import argparse, os, json
import numpy as np, pandas as pd

# Paper Table II, 1% rate, DAYS. Rows = WHO region -> code port.
REGION_PORT = {"Africa": "Port_of_Durban", "Americas": "Los_Angeles",
               "East Med": "Jebel_Ali", "Europe": "Rotterdam",
               "SE Asia": "Mundra", "W. Pacific": "Shanghai"}
COL = {"B.S.": "Bosporus", "S.G.": "Gibraltar", "S.C.": "Suez_Canal",
       "S.H.": "Strait_of_Hormuz", "B.M.": "Bab_el_Mandeb", "S.M.": "Strait_of_Malacca",
       "C.G.H.": "Cape_of_Good_Hope", "P.C.": "Panama_Canal"}
TABLE2 = {  # region: {abbrev: days}
 "Africa":    dict(zip(COL, [32.46,26.20,38.37,34.30,41.32,41.64, 9.26,51.41])),
 "Americas":  dict(zip(COL, [31.11,40.48,38.37,22.31,41.32,41.64,37.89,20.62])),
 "East Med":  dict(zip(COL, [19.27,22.70,14.63, 0.09, 8.50,18.13,32.69,50.41])),
 "Europe":    dict(zip(COL, [10.04, 2.67,31.36,51.51,38.08,46.11,32.10,21.60])),
 "SE Asia":   dict(zip(COL, [24.66,32.90,31.36,10.77,17.07,41.64,32.10,42.97])),
 "W. Pacific":dict(zip(COL, [31.11,38.44,38.37,20.72,41.32, 5.66,24.12,31.87])),
}
PORT_REGION = {v: k for k, v in REGION_PORT.items()}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-csv", required=True)
    ap.add_argument("--out-dir", default=".")
    ap.add_argument("--tol-days", type=float, default=1.0, help="closeness tolerance for 'reproduced'")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    df = pd.read_csv(a.in_csv)

    rows = []
    rerun_med = {}  # (port, choke) -> median days
    for port in sorted(df["port"].unique()):
        region = PORT_REGION.get(port)
        if region is None:
            continue
        g = df[df["port"] == port]
        for ab, choke in COL.items():
            tc = f"{choke}__time_h"
            reached = pd.to_numeric(g[g[tc] != "NOT_REACHED"][tc], errors="coerce").dropna().values / 24.0
            t2 = TABLE2[region][ab]
            rec = {"region": region, "port": port, "chokepoint": choke, "n_reached": int(len(reached)),
                   "rerun_median_d": round(float(np.median(reached)), 2) if len(reached) else None,
                   "rerun_min_d": round(float(reached.min()), 2) if len(reached) else None,
                   "rerun_max_d": round(float(reached.max()), 2) if len(reached) else None,
                   "table2_d": t2}
            if len(reached):
                rec["in_minmax"] = bool(reached.min() <= t2 <= reached.max())
                q1, q3 = np.percentile(reached, [25, 75])
                rec["in_iqr"] = bool(q1 <= t2 <= q3)
                rec["gap_to_median_d"] = round(abs(np.median(reached) - t2), 2)
                rerun_med[(port, choke)] = float(np.median(reached))
            else:
                rec["in_minmax"] = rec["in_iqr"] = False
                rec["gap_to_median_d"] = None
            rows.append(rec)
    out = pd.DataFrame(rows)
    out_csv = os.path.join(a.out_dir, "table2_comparison.csv")
    out.to_csv(out_csv, index=False)
    print("wrote", out_csv)
    with pd.option_context("display.width", 200, "display.max_rows", None):
        print(out.to_string(index=False))

    # ---- repeated-value pattern (reviewer flag) ----
    print("\n=== Table II repeated-value groups (same value across >1 start port) ===")
    report = []
    for ab, choke in COL.items():
        vals = {}
        for region, port in REGION_PORT.items():
            vals.setdefault(round(TABLE2[region][ab], 2), []).append(port)
        for v, ports in vals.items():
            if len(ports) > 1:
                meds = {p: round(rerun_med.get((p, choke), float("nan")), 2) for p in ports}
                reproduced = all(not np.isnan(m) for m in meds.values()) and \
                             (max(meds.values()) - min(meds.values()) <= a.tol_days)
                print(f"  {choke}: Table II = {v} d for {ports}")
                print(f"      rerun medians: {meds}  -> cluster reproduced within {a.tol_days}d: {reproduced}")
                report.append({"chokepoint": choke, "table2_value_d": v, "ports": ports,
                               "rerun_medians_d": meds, "reproduced": reproduced})
    with open(os.path.join(a.out_dir, "table2_repeat_check.json"), "w") as f:
        json.dump(report, f, indent=2)
    print("\nIf these clusters are NOT reproduced by the independent single-victim reruns,")
    print("that supports the reviewer's concern that Table II shared infection state /")
    print("a common breach vessel. Flag to the lead author before the revision.")

if __name__ == "__main__":
    main()
