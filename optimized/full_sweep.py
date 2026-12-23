#!/usr/bin/env python3
"""
full_sweep.py -- 20-sample distribution for EVERY infection rate, done
seed-by-seed so memory stays small (overnight run, resumable).

For each sampling seed (default 42..61): one zip pass extracts + glitch-cleans
that seed's 10% sample (a superset of its lower rates), then all 5 rates x 6
ports are simulated (corrected any_time rule) from in-memory arrays. One seed's
data is ~5-8 GB; seeds are processed one at a time and discarded.

Results are appended per (seed,rate,port,chokepoint) to a raw CSV as each seed
finishes, so the run is resumable (already-finished seeds are skipped). At the
end it aggregates to a distribution CSV: min/median/max + fraction-reached per
rate x port x chokepoint, and whether Table II (1%) falls in the spread.

Usage (overnight):
  nohup caffeinate -i python3 -u full_sweep.py --zip /Volumes/AnnaSSD/ais_data.zip \
      --out-dir results/full_sweep > full_$(date +%H%M%S).log 2>&1 &
"""
import argparse, os, time, csv, logging, zipfile
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd
import engine as E, prep_data as P, sample_sweep as SS
from compare_table2 import TABLE2, REGION_PORT, COL

PORT_REGION = {v: k for k, v in REGION_PORT.items()}
NAME2AB = {v: k for k, v in COL.items()}

def _sim_rate(args):
    """One rate: load its parquet ONCE, run all 6 ports. Returns 48 rows.
    One worker per rate keeps at most len(rates) datasets in memory at a time."""
    seed, rate, label, parquet = args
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
            rows.append({"seed": seed, "rate": rate, "rate_label": label, "region": region,
                         "port": port, "chokepoint": ch, "n_vessels": int(ds["n_vessels"]),
                         "n_infected": int(ninf), "time_days": round(days, 3) if days is not None else "",
                         "hops": mv[1] if mv else "", "collateral": mv[2] if mv else "",
                         "reached": mv is not None})
    return rows

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", required=True)
    ap.add_argument("--out-dir", default="results/full_sweep")
    ap.add_argument("--n-seeds", type=int, default=20)
    ap.add_argument("--base-seed", type=int, default=42)
    ap.add_argument("--rates", nargs="+", type=float, default=[0.01, 0.025, 0.05, 0.075, 0.10])
    ap.add_argument("--timestamp-col", default="position_updated_at")
    ap.add_argument("--speed-threshold", type=float, default=P.SPEED_THRESHOLD)
    ap.add_argument("--min-slot-cache", default="data/min_slot.parquet")
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--tmp-dir", default="data/_fulltmp")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    log = logging.getLogger("full")
    os.makedirs(a.out_dir, exist_ok=True)
    raw_csv = os.path.join(a.out_dir, "raw_by_seed.csv")
    label = {r: f"{r*100:g}" for r in a.rates}

    zf = zipfile.ZipFile(a.zip)
    members = [n for n in zf.namelist() if n.lower().endswith(".csv")
               and not os.path.basename(n).startswith("._") and not n.startswith("__MACOSX")]
    members.sort(key=P.sort_key)
    log.info("members: %d", len(members))
    min_slot = SS.get_min_slot(zf, members, a.timestamp_col, a.min_slot_cache, log)

    seeds = list(range(a.base_seed, a.base_seed + a.n_seeds))
    # resume: which seeds already fully logged?
    done = set()
    if os.path.exists(raw_csv):
        prev = pd.read_csv(raw_csv)
        for s, g in prev.groupby("seed"):
            if len(g) == len(a.rates) * len(REGION_PORT) * len(E.TARGET_LOCATIONS):
                done.add(int(s))
    log.info("seeds to do: %s (skipping %d done)", [s for s in seeds if s not in done], len(done))

    fields = ["seed", "rate", "rate_label", "region", "port", "chokepoint",
              "n_vessels", "n_infected", "time_days", "hops", "collateral", "reached"]
    new_file = not os.path.exists(raw_csv) or os.path.getsize(raw_csv) == 0
    fh = open(raw_csv, "a", newline=""); w = csv.DictWriter(fh, fieldnames=fields)
    if new_file:
        w.writeheader(); fh.flush()

    for s in seeds:
        if s in done:
            continue
        t0 = time.time()
        samples = P.select_samples(min_slot, a.rates, s)
        top = max(a.rates); union = set(str(m) for m in samples[top])
        log.info("seed %d: extracting 10%%-superset union = %d vessels", s, len(union))
        cleaned = SS.extract_clean_union(zf, members, union, a.timestamp_col, a.speed_threshold, log)
        cm, cla, clo, ct = cleaned
        # write one small parquet per rate (subset of the seed's cleaned union)
        tmpdir = os.path.join(a.tmp_dir, f"seed{s}"); os.makedirs(tmpdir, exist_ok=True)
        tmp = []
        for r in a.rates:
            sset = np.fromiter((int(x) for x in samples[r]), dtype=np.int64)
            mask = np.isin(cm, sset)
            df = pd.DataFrame({"mmsi": cm[mask].astype(str), "latitude": cla[mask].astype(float),
                               "longitude": clo[mask].astype(float),
                               "position_updated_at": pd.to_datetime(ct[mask], utc=True)})
            p = os.path.join(tmpdir, f"rate_{label[r]}.parquet"); df.to_parquet(p, index=False)
            tmp.append((r, label[r], p))
        del cleaned, cm, cla, clo, ct
        # simulate rates in parallel: ONE worker per rate (<= len(rates) datasets
        # in memory at once), each runs its 6 ports. Bounded memory.
        tasks = [(s, r, lab, p) for (r, lab, p) in tmp]
        nw = min(a.workers, len(tasks))
        with ProcessPoolExecutor(max_workers=nw) as ex:
            for rows in ex.map(_sim_rate, tasks):
                for row in rows:
                    w.writerow(row)
        fh.flush()
        for (_, _, p) in tmp:
            try: os.remove(p)
            except OSError: pass
        try: os.rmdir(tmpdir)
        except OSError: pass
        log.info("seed %d done in %.0fs", s, time.time() - t0)
    fh.close()

    # aggregate
    df = pd.read_csv(raw_csv)
    rows = []
    for (rate_label, port, ch), g in df.groupby(["rate_label", "port", "chokepoint"]):
        reached = g[g["reached"] == True]["time_days"].dropna().values
        region = PORT_REGION[port]
        t2 = TABLE2[region][NAME2AB[ch]] if abs(float(g["rate"].iloc[0]) - 0.01) < 1e-9 else ""
        rec = {"rate_pct": f"{float(g['rate'].iloc[0])*100:g}", "region": region, "port": port, "chokepoint": ch,
               "n_reached": len(reached), "n_samples": len(g.groupby("seed")),
               "min_d": round(float(reached.min()), 2) if len(reached) else "",
               "median_d": round(float(np.median(reached)), 2) if len(reached) else "",
               "max_d": round(float(reached.max()), 2) if len(reached) else "",
               "table2_d": t2,
               "table2_in_range": (bool(reached.min() <= t2 <= reached.max()) if (t2 != "" and len(reached)) else "")}
        rows.append(rec)
    out = os.path.join(a.out_dir, "full_sweep_distribution.csv")
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"\nwrote {out}")
    for rl in [label[r] for r in a.rates]:
        sub = [r for r in rows if str(r["rate_pct"]) == str(rl)]
        inr = sum(1 for r in sub if r["table2_in_range"] is True)
        reach = sum(r["n_reached"] for r in sub)
        print(f"  rate {rl:>4}%: {len(sub)} cells, total reached-samples {reach}"
              + (f", Table II in range {inr}/{len(sub)}" if rl == "1" else ""))

if __name__ == "__main__":
    main()
