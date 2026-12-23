#!/usr/bin/env python3
"""
aggregate.py -- summarise reruns. For each (port, rate, chokepoint): fraction of
runs that reached it, and median + interquartile range (Q1, Q3) of time-to-
infection, hops, and collateral AMONG THE RUNS THAT REACHED IT. Writes a summary
CSV and a boxplot figure of the time-to-infection distributions.

Usage:
  python aggregate.py --in-csv results/reruns.csv --out-dir results/agg
"""
import argparse, os, csv
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def iqr(a):
    a = np.asarray(a, float)
    if len(a) == 0:
        return (np.nan, np.nan, np.nan)
    return (float(np.median(a)), float(np.percentile(a, 25)), float(np.percentile(a, 75)))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-csv", required=True)
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    df = pd.read_csv(a.in_csv)
    targets = sorted({c[:-len("__time_h")] for c in df.columns if c.endswith("__time_h")})

    rows = []
    for (port, rate), g in df.groupby(["port", "rate"]):
        n = len(g)
        for t in targets:
            tc, hc, cc = f"{t}__time_h", f"{t}__hops", f"{t}__collateral"
            reached = g[g[tc] != "NOT_REACHED"]
            times = pd.to_numeric(reached[tc], errors="coerce").dropna().values
            hops = pd.to_numeric(reached[hc], errors="coerce").dropna().values
            coll = pd.to_numeric(reached[cc], errors="coerce").dropna().values
            tm, tlo, thi = iqr(times); hm, hlo, hhi = iqr(hops); cm, clo, chi = iqr(coll)
            rows.append({"port": port, "rate": rate, "chokepoint": t, "n_runs": n,
                         "n_reached": len(reached), "frac_reached": round(len(reached)/n, 3) if n else np.nan,
                         "time_median_h": tm, "time_q1_h": tlo, "time_q3_h": thi,
                         "hops_median": hm, "hops_q1": hlo, "hops_q3": hhi,
                         "collateral_median": cm, "collateral_q1": clo, "collateral_q3": chi})
    summ = pd.DataFrame(rows)
    out_csv = os.path.join(a.out_dir, "summary_by_port_chokepoint.csv")
    summ.to_csv(out_csv, index=False)
    print("wrote", out_csv)
    print(summ.to_string(index=False))

    # boxplot: time-to-infection distributions, one subplot per port, box per chokepoint
    for rate, gr in df.groupby("rate"):
        ports = sorted(gr["port"].unique())
        fig, axes = plt.subplots(len(ports), 1, figsize=(11, 2.6 * max(1, len(ports))), squeeze=False)
        for ax, port in zip(axes[:, 0], ports):
            gp = gr[gr["port"] == port]
            data, labels = [], []
            for t in targets:
                vals = pd.to_numeric(gp[gp[f"{t}__time_h"] != "NOT_REACHED"][f"{t}__time_h"],
                                     errors="coerce").dropna().values
                data.append(vals if len(vals) else [np.nan]); labels.append(t.replace("_", " "))
            ax.boxplot(data, showfliers=True)
            ax.set_xticks(range(1, len(labels) + 1))
            ax.set_xticklabels(labels, rotation=30, ha="right")
            ax.set_title(f"{port}  (rate {rate}%)"); ax.set_ylabel("time to infection (h)")
        fig.tight_layout()
        figp = os.path.join(a.out_dir, f"time_to_infection_boxplot_rate{rate}.png")
        fig.savefig(figp, dpi=130); plt.close(fig)
        print("wrote", figp)

if __name__ == "__main__":
    main()
