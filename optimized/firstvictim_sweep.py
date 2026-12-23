#!/usr/bin/env python3
"""
firstvictim_sweep.py -- appendix robustness table: vary the FIRST VICTIM
(20 seeds) at every infection rate, to show time-to-infection is insensitive to
which single vessel is patient zero. Reuses the per-rate sample parquets built
by final_rates.py (data/rates/rate_<label>pct_seed42.parquet) -- no zip pass.

For each rate x port: pick 20 random first victims (seed = base+run_index) from
the port's candidate pool, run the corrected (any_time) sim, record per
chokepoint. Then report, per rate x port x chokepoint, how many DISTINCT victims
were drawn and the min/median/max time across the 20 runs (near-zero spread =
robust).

Usage (run AFTER the overnight full_sweep finishes):
  python firstvictim_sweep.py --data-dir data/rates --out-dir results \
      --runs 20 --base-seed 1000 --workers 10
"""
import argparse, os, csv, logging
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
import engine as E
from compare_table2 import REGION_PORT

def run_cell(args):
    rate_label, parquet, port, runs, base_seed = args
    ds = E.load_dataset(parquet)
    plat, plon = E.SEEDING_PORTS[port]
    pool, si = E.candidate_set(ds, plat, plon, E.DIST_KM)
    per_ch = {ch: [] for ch in E.TARGET_LOCATIONS}
    victims = set()
    if si is not None and pool:
        poolsorted = np.sort(np.fromiter(pool, dtype=np.int64))
        for i in range(runs):
            seed = base_seed + i
            v = int(np.random.default_rng(seed).choice(poolsorted))
            victims.add(v)
            ninf, metrics = E.run_core(ds, {v}, si, E.DIST_KM, breach_mode="any_time")
            for ch in E.TARGET_LOCATIONS:
                mv = metrics[ch]
                per_ch[ch].append((mv[0] - ds["sim_start_ns"]) / 1e9 / 3600 / 24.0 if mv else None)
    rows = []
    for ch in E.TARGET_LOCATIONS:
        vals = [x for x in per_ch[ch] if x is not None]
        rows.append({"rate_pct": rate_label, "port": port, "chokepoint": ch,
                     "pool_size": len(pool), "distinct_victims": len(victims),
                     "n_runs": runs, "n_reached": len(vals),
                     "min_d": round(min(vals), 3) if vals else "",
                     "median_d": round(float(np.median(vals)), 3) if vals else "",
                     "max_d": round(max(vals), 3) if vals else "",
                     "spread_d": round(max(vals) - min(vals), 3) if vals else ""})
    return rows

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/rates")
    ap.add_argument("--out-dir", default="results")
    ap.add_argument("--rates", nargs="+", default=["1", "2.5", "5", "7.5", "10"])
    ap.add_argument("--seed-tag", type=int, default=42, help="sample seed tag in the parquet filenames")
    ap.add_argument("--runs", type=int, default=20)
    ap.add_argument("--base-seed", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    log = logging.getLogger("fv")
    os.makedirs(a.out_dir, exist_ok=True)

    # Process ONE rate at a time (only that rate's dataset is ever loaded), with
    # its 6 ports in parallel. Keeps peak memory ~ one rate x workers.
    allrows = []
    for rl in a.rates:
        p = os.path.join(a.data_dir, f"rate_{rl}pct_seed{a.seed_tag}.parquet")
        if not os.path.exists(p):
            log.warning("missing %s -- skipping rate %s", p, rl); continue
        tasks = [(rl, p, port, a.runs, a.base_seed) for region, port in REGION_PORT.items()]
        nw = min(a.workers, len(tasks))
        with ProcessPoolExecutor(max_workers=nw) as ex:
            for rows in ex.map(run_cell, tasks):
                allrows.extend(rows)
        log.info("rate %s%% done (%d ports x %d victims)", rl, len(tasks), a.runs)

    out = os.path.join(a.out_dir, "appendix_firstvictim_by_rate.csv")
    order = ["Bosporus", "Gibraltar", "Suez_Canal", "Strait_of_Hormuz", "Bab_el_Mandeb",
             "Strait_of_Malacca", "Cape_of_Good_Hope", "Panama_Canal"]
    allrows.sort(key=lambda r: (a.rates.index(r["rate_pct"]),
                                list(REGION_PORT.values()).index(r["port"]) if r["port"] in REGION_PORT.values() else 99,
                                order.index(r["chokepoint"]) if r["chokepoint"] in order else 99))
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(allrows[0].keys())); w.writeheader(); w.writerows(allrows)
    maxspread = max((r["spread_d"] for r in allrows if r["spread_d"] != ""), default=0)
    print(f"\nwrote {out}")
    print(f"largest time spread across first victims, any cell: {maxspread} days "
          f"(near 0 => time-to-infection is robust to the first victim)")

if __name__ == "__main__":
    main()
