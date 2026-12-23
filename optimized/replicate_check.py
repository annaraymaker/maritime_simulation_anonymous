#!/usr/bin/env python3
"""
replicate_check.py -- diagnostic: run the engine in the REPO'S OWN seeding mode
(replicate = seed ALL vessels near the port in the first qualifying slot, no
random victim, matching simulation_utils.select_initial_infected) for all six
ports, and compare to the published Table II (1% rate, days).

This isolates the seeding mode: if replicate reproduces Table II but the
single-random-victim reruns did not, the difference was purely seeding. If
replicate ALSO does not reproduce Table II, the gap is something else (shared
infection state, data vintage, parameters, or a different code version).

Usage:
  python replicate_check.py --data data/rate_1pct.parquet --out-dir results/agg
"""
import argparse, os, csv, time
import engine as E
from compare_table2 import TABLE2, REGION_PORT, COL, PORT_REGION

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out-dir", default="results/agg")
    ap.add_argument("--breach-mode", default="infection_slot",
                    choices=["infection_slot", "any_time"])
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    name2ab = {v: k for k, v in COL.items()}
    print(f"[breach_mode = {a.breach_mode}]")

    rows = []
    for region, port in REGION_PORT.items():
        t0 = time.time()
        res = E.run(a.data, port, "replicate", seed=0, breach_mode=a.breach_mode)
        dt = time.time() - t0
        pz = res.get("n_patient_zeros"); ninf = res.get("n_infected")
        print(f"\n=== {region} / {port}  (patient_zeros={pz}, n_infected={ninf}, {dt:.0f}s) ===")
        print(f"{'chokepoint':18} {'replicate_d':>11} {'table2_d':>9} {'gap_d':>7}")
        for choke, t in sorted(res["targets"].items(), key=lambda kv: list(COL.values()).index(kv[0])):
            t2 = TABLE2[region][name2ab[choke]]
            if t.get("reached"):
                rd = round(t["time_to_infection_hours"] / 24.0, 2)
                gap = round(abs(rd - t2), 2)
                print(f"{choke:18} {rd:>11} {t2:>9} {gap:>7}")
            else:
                rd, gap = "NOT_REACHED", ""
                print(f"{choke:18} {'NOT_REACHED':>11} {t2:>9} {'':>7}")
            rows.append({"region": region, "port": port, "chokepoint": choke,
                         "n_patient_zeros": pz, "n_infected": ninf,
                         "replicate_d": rd, "table2_d": t2, "gap_d": gap})
    out = os.path.join(a.out_dir, f"replicate_vs_table2_{a.breach_mode}.csv")
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["region", "port", "chokepoint", "n_patient_zeros",
                                          "n_infected", "replicate_d", "table2_d", "gap_d"])
        w.writeheader(); w.writerows(rows)
    print(f"\nwrote {out}")

if __name__ == "__main__":
    main()
