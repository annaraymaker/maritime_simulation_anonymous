#!/usr/bin/env python3
"""
final_rates.py -- produce the corrected-rule results for ALL infection rates
(1/2.5/5/7.5/10%), one realization (sampling seed 42) per rate. The first victim
is inert and higher-rate samples are large/stable, so one realization per rate is
the sensible full-set entry (1% keeps its separate 20-sample distribution).

Efficient: seed 42's 10% nested sample is a superset of its lower rates, so a
single zip pass (pass 1 reused from cache) extracts + cleans everything; each
rate is a subset. Then 6 ports per rate, corrected (any_time) breach rule.

Usage:
  python final_rates.py --zip /Volumes/AnnaSSD/ais_data.zip --out-dir results \
      --data-dir data/rates --seed 42 --workers 6
"""
import argparse, os, time, csv, logging, zipfile
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np, pandas as pd
import engine as E, prep_data as P, sample_sweep as SS
from compare_table2 import REGION_PORT

def run_rate(args):
    rate, label, parquet = args
    ds = E.load_dataset(parquet)
    rows = []
    for region, port in REGION_PORT.items():
        plat, plon = E.SEEDING_PORTS[port]
        pool, si = E.candidate_set(ds, plat, plon, E.DIST_KM)
        if si is None or not pool:
            ninf, metrics = 0, {ch: None for ch in E.TARGET_LOCATIONS}
        else:
            ninf, metrics = E.run_core(ds, set(pool), si, E.DIST_KM, breach_mode="any_time")
        for ch in E.TARGET_LOCATIONS:
            mv = metrics[ch]
            days = (mv[0] - ds["sim_start_ns"]) / 1e9 / 3600 / 24.0 if mv else None
            rows.append([region, port, ch, rate, label, int(ds["n_vessels"]), int(ninf),
                         round(days, 2) if days is not None else "NOT_REACHED", mv is not None])
    return rows

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", required=True)
    ap.add_argument("--out-dir", default="results")
    ap.add_argument("--data-dir", default="data/rates")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--rates", nargs="+", type=float, default=[0.01, 0.025, 0.05, 0.075, 0.10])
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--timestamp-col", default="position_updated_at")
    ap.add_argument("--speed-threshold", type=float, default=P.SPEED_THRESHOLD)
    ap.add_argument("--min-slot-cache", default="data/min_slot.parquet")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    log = logging.getLogger("rates")
    os.makedirs(a.out_dir, exist_ok=True); os.makedirs(a.data_dir, exist_ok=True)
    label = {r: (f"{r*100:g}") for r in a.rates}

    zf = zipfile.ZipFile(a.zip)
    members = [n for n in zf.namelist() if n.lower().endswith(".csv")
               and not os.path.basename(n).startswith("._") and not n.startswith("__MACOSX")]
    members.sort(key=P.sort_key)
    log.info("members: %d", len(members))

    min_slot = SS.get_min_slot(zf, members, a.timestamp_col, a.min_slot_cache, log)
    samples = P.select_samples(min_slot, a.rates, a.seed)
    top = max(a.rates)
    union = set(str(m) for m in samples[top])
    log.info("seed %d: rates %s; 10%%-superset union = %d vessels", a.seed,
             [f"{label[r]}%:{len(samples[r])}" for r in a.rates], len(union))

    t1 = time.time()
    cleaned = SS.extract_clean_union(zf, members, union, a.timestamp_col, a.speed_threshold, log)
    log.info("extract+clean done in %.0fs (%d rows)", time.time() - t1, len(cleaned[0]))
    cm = cleaned[0]

    tasks = []
    for r in a.rates:
        sset = np.fromiter((int(x) for x in samples[r]), dtype=np.int64)
        mask = np.isin(cm, sset)
        df = pd.DataFrame({"mmsi": cm[mask].astype(str), "latitude": cleaned[1][mask].astype(float),
                           "longitude": cleaned[2][mask].astype(float),
                           "position_updated_at": pd.to_datetime(cleaned[3][mask], utc=True)})
        p = os.path.join(a.data_dir, f"rate_{label[r]}pct_seed{a.seed}.parquet")
        df.to_parquet(p, index=False); tasks.append((r, label[r], p))
        log.info("rate %s%%: %d vessels, %d rows -> %s", label[r], df["mmsi"].nunique(), len(df), p)
    del cleaned, cm

    allrows = []
    with ProcessPoolExecutor(max_workers=min(a.workers, len(tasks))) as ex:
        futs = {ex.submit(run_rate, t): t[1] for t in tasks}
        for fut in as_completed(futs):
            allrows.extend(fut.result()); log.info("rate %s%% done", futs[fut])

    out_csv = os.path.join(a.out_dir, "FINAL_results_by_rate.csv")
    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["region", "port", "chokepoint", "rate", "rate_label_pct",
                    "n_vessels", "n_infected", "time_to_infection_days", "reached"])
        order = ["Bosporus", "Gibraltar", "Suez_Canal", "Strait_of_Hormuz", "Bab_el_Mandeb",
                 "Strait_of_Malacca", "Cape_of_Good_Hope", "Panama_Canal"]
        allrows.sort(key=lambda x: (x[3], list(REGION_PORT.values()).index(x[1]) if x[1] in REGION_PORT.values() else 99,
                                    order.index(x[2]) if x[2] in order else 99))
        for row in allrows:
            w.writerow(row)
    print(f"\nwrote {out_csv}  ({len(allrows)} rows = {len(a.rates)} rates x 6 ports x 8 chokepoints)")

if __name__ == "__main__":
    main()
