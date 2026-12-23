#!/usr/bin/env python3
"""
sample_sweep.py -- vary the vulnerable-vessel SAMPLE (the real source of
randomness, since the first victim is inert) and report the distribution of
time-to-infection per port and chokepoint, vs the paper's Table II.

Steps:
  1. one zip pass -> each vessel's first-seen slot (cached to min_slot.parquet).
  2. build N nested 1% samples under sampling seeds base..base+N-1; take union.
  3. one zip pass -> extract + glitch-clean (repo's own filter) the union.
  4. write one parquet per sample seed (that seed's 1% vessels).
  5. run all 6 ports per sample (replicate seeding, any_time breach rule), in
     parallel across cores.
  6. per (port, chokepoint): min / median / max / n-reached across samples, and
     whether Table II falls inside the sample spread.

Usage:
  python sample_sweep.py --zip /Volumes/AnnaSSD/ais_data.zip --out-dir results/sweep \
      --n-seeds 20 --base-seed 42 --rate 0.01 --workers 10
"""
import argparse, os, time, json, csv, logging
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np, pandas as pd, zipfile
import engine as E, glitch_filter as GF, prep_data as P
from compare_table2 import TABLE2, REGION_PORT, COL

PORT_REGION = {v: k for k, v in REGION_PORT.items()}
NAME2AB = {v: k for k, v in COL.items()}

def get_min_slot(zf, members, prefer, cache, log):
    if os.path.exists(cache):
        log.info("loading cached min_slot: %s", cache)
        t = pd.read_parquet(cache)
        return {str(m): int(s) for m, s in zip(t["mmsi"], t["min_slot_ns"])}
    ms, _ = P.pass1_min_slot(zf, members, log, prefer)
    ms = {str(k): int(v) for k, v in ms.items()}
    pd.DataFrame({"mmsi": list(ms), "min_slot_ns": list(ms.values())}).to_parquet(cache, index=False)
    log.info("cached min_slot (%d vessels) -> %s", len(ms), cache)
    return ms

def extract_clean_union(zf, members, union, prefer, speed, log):
    union_i = set(int(x) for x in union)
    mm, la, lo, tt = [], [], [], []
    for i, name in enumerate(members):
        df, _ = P.read_member(zf, name, "full", prefer)
        if df is None:
            continue
        df = df[df["mmsi"].isin(union_i)]
        if df.empty:
            continue
        mm.append(df["mmsi"].to_numpy(np.int64))
        la.append(df["latitude"].to_numpy(np.float32))
        lo.append(df["longitude"].to_numpy(np.float32))
        t = (pd.to_datetime(df["position_updated_at"], utc=True).dt.tz_localize(None)
             .to_numpy().astype("datetime64[ns]").view("int64"))
        tt.append(t)
        if (i + 1) % 100 == 0:
            log.info("union extract %d/%d members, raw rows %d", i + 1, len(members), sum(len(x) for x in mm))
    mm = np.concatenate(mm); la = np.concatenate(la); lo = np.concatenate(lo); tt = np.concatenate(tt)
    log.info("union raw rows %d; glitch-cleaning per vessel...", len(mm))
    order = np.lexsort((tt, mm)); mm, la, lo, tt = mm[order], la[order], lo[order], tt[order]
    bnd = np.flatnonzero(np.diff(mm)) + 1
    starts = np.concatenate(([0], bnd, [len(mm)]))
    cm, cla, clo, ct = [], [], [], []
    for s, e in zip(starts[:-1], starts[1:]):
        g = pd.DataFrame({"latitude": la[s:e], "longitude": lo[s:e],
                          "position_updated_at": pd.to_datetime(tt[s:e], utc=True)})
        cg = GF.remove_glitches(g, speed_threshold=speed)
        n = len(cg)
        if n:
            cm.append(np.full(n, mm[s], dtype=np.int64))
            cla.append(cg["latitude"].to_numpy(np.float32))
            clo.append(cg["longitude"].to_numpy(np.float32))
            ct.append(pd.to_datetime(cg["position_updated_at"], utc=True).dt.tz_localize(None)
                      .to_numpy().astype("datetime64[ns]").view("int64"))
    log.info("cleaning done")
    return (np.concatenate(cm), np.concatenate(cla), np.concatenate(clo), np.concatenate(ct))

def run_seed(args):
    seed, parquet = args
    ds = E.load_dataset(parquet)
    out = {}
    for region, port in REGION_PORT.items():
        plat, plon = E.SEEDING_PORTS[port]
        pool, si = E.candidate_set(ds, plat, plon, E.DIST_KM)
        if si is None or not pool:
            for ch in E.TARGET_LOCATIONS:
                out[f"{port}|{ch}"] = None
            continue
        ninf, metrics = E.run_core(ds, set(pool), si, E.DIST_KM, breach_mode="any_time")
        for ch in E.TARGET_LOCATIONS:
            mv = metrics[ch]
            out[f"{port}|{ch}"] = ((mv[0] - ds["sim_start_ns"]) / 1e9 / 3600 / 24.0) if mv else None
    return seed, out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", required=True)
    ap.add_argument("--out-dir", default="results/sweep")
    ap.add_argument("--data-dir", default="data/sweep")
    ap.add_argument("--n-seeds", type=int, default=20)
    ap.add_argument("--base-seed", type=int, default=42)
    ap.add_argument("--rate", type=float, default=0.01)
    ap.add_argument("--rates", nargs="+", type=float, default=P.DEFAULT_RATES)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--timestamp-col", default="position_updated_at")
    ap.add_argument("--speed-threshold", type=float, default=P.SPEED_THRESHOLD)
    ap.add_argument("--min-slot-cache", default="data/min_slot.parquet")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    log = logging.getLogger("sweep")
    os.makedirs(a.out_dir, exist_ok=True); os.makedirs(a.data_dir, exist_ok=True)
    os.makedirs(os.path.dirname(a.min_slot_cache), exist_ok=True)

    zf = zipfile.ZipFile(a.zip)
    members = [n for n in zf.namelist() if n.lower().endswith(".csv")
               and not os.path.basename(n).startswith("._") and not n.startswith("__MACOSX")]
    members.sort(key=P.sort_key)
    log.info("members: %d", len(members))

    t0 = time.time()
    min_slot = get_min_slot(zf, members, a.timestamp_col, a.min_slot_cache, log)
    log.info("min_slot ready (%d vessels) in %.0fs", len(min_slot), time.time() - t0)

    seeds = list(range(a.base_seed, a.base_seed + a.n_seeds))
    seed_sets = {}
    union = set()
    for s in seeds:
        sel = P.select_samples(min_slot, a.rates, s)[a.rate]
        seed_sets[s] = set(str(m) for m in sel)
        union |= seed_sets[s]
    log.info("%d samples, union = %d vessels (rate %.3g%%)", len(seeds), len(union), a.rate * 100)

    t1 = time.time()
    cleaned = extract_clean_union(zf, members, union, a.timestamp_col, a.speed_threshold, log)
    log.info("extract+clean done in %.0fs (%d cleaned rows)", time.time() - t1, len(cleaned[0]))

    cm = cleaned[0]
    seed_parquet = {}
    for s in seeds:
        sset = np.fromiter((int(x) for x in seed_sets[s]), dtype=np.int64)
        mask = np.isin(cm, sset)
        df = pd.DataFrame({"mmsi": cm[mask].astype(str),
                           "latitude": cleaned[1][mask].astype(float),
                           "longitude": cleaned[2][mask].astype(float),
                           "position_updated_at": pd.to_datetime(cleaned[3][mask], utc=True)})
        p = os.path.join(a.data_dir, f"sample_seed{s}_{a.rate}.parquet")
        df.to_parquet(p, index=False); seed_parquet[s] = p
    del cleaned, cm
    log.info("wrote %d per-sample parquets", len(seeds))

    results = []
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        futs = {ex.submit(run_seed, (s, seed_parquet[s])): s for s in seeds}
        for k, fut in enumerate(as_completed(futs), 1):
            s, out = fut.result(); results.append((s, out))
            log.info("sample %d/%d done (seed %d)", k, len(seeds), s)

    # aggregate
    agg = {}
    for s, out in results:
        for key, v in out.items():
            agg.setdefault(key, []).append(v)
    rows = []
    for key, vals in sorted(agg.items()):
        port, ch = key.split("|")
        reached = [x for x in vals if x is not None]
        region = PORT_REGION[port]; t2 = TABLE2[region][NAME2AB[ch]]
        if reached:
            lo, md, hi = min(reached), float(np.median(reached)), max(reached)
            q1, q3 = np.percentile(reached, [25, 75])
            inside = bool(lo <= t2 <= hi); inside_iqr = bool(q1 <= t2 <= q3)
        else:
            lo = md = hi = q1 = q3 = None; inside = inside_iqr = False
        rows.append({"region": region, "port": port, "chokepoint": ch,
                     "n_reached": len(reached), "n_samples": len(vals),
                     "min_d": round(lo, 2) if reached else "", "median_d": round(md, 2) if reached else "",
                     "max_d": round(hi, 2) if reached else "", "table2_d": t2,
                     "table2_in_range": inside, "table2_in_iqr": inside_iqr})
    out_csv = os.path.join(a.out_dir, "sample_sweep_vs_table2.csv")
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    inrange = sum(1 for r in rows if r["table2_in_range"])
    print(f"\nTable II falls inside the {len(seeds)}-sample spread for {inrange}/{len(rows)} cells")
    print(f"wrote {out_csv}")
    for r in rows:
        print(f"  {r['port']:15} {r['chokepoint']:18} n={r['n_reached']:>2}/{r['n_samples']:<2} "
              f"min={r['min_d']!s:>6} med={r['median_d']!s:>6} max={r['max_d']!s:>6} "
              f"table2={r['table2_d']:>6} in_range={r['table2_in_range']}")

if __name__ == "__main__":
    main()
