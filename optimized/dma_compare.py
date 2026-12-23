#!/usr/bin/env python3
"""
dma_compare.py -- open-data reproducibility check, Danish-waters variant.

Identical pipeline to noaa_compare.py (same glitch filter 200 km/h, RF range
engine.DIST_KM = 185.2 km, 10-min slots, Class A only, same patient-zero
definition and seeding), with three differences, ALL listed here:
  (1) Open feed = Danish Maritime Authority (aisdata.ais.dk) instead of NOAA.
  (2) Seed point = Port of Copenhagen (55.70, 12.60): the engine defines no
      seeding port in Danish waters, and Experiment C's patient-zero definition
      needs a reference point in the box. Copenhagen sits in the box (Oresund).
  (3) Position thinning: each feed is reduced to ONE position per vessel per
      10-minute slot (the earliest in the slot) before simulating. DMA logs
      ~77k positions/vessel vs ~3.6k for satellite Spire; without thinning the
      dense Danish box is intractable (267M rows), and the raw cadence gap would
      itself bias the comparison. The model already takes one hop per slot, so
      one position per vessel per slot is its natural representation. Applied
      identically to both feeds; raw per-vessel cadence is still reported.
No pipeline PARAMETER (range, slot length, speed threshold, seeding) is changed.

Region: Danish box lat 55.0-57.0, lon 10.0-12.8 (Kattegat / Great Belt /
Oresund), about 222 km (N-S) x 174 km (E-W). Same box for Spire and DMA.

Scope note: NO chokepoint we study lies in this area, so this is a regional
same-vessel early-propagation consistency check, not a chokepoint replication.
The box (~222 km) is comparable to the 185.2 km range, so near-saturation of the
common fleet is expected and the infected-set Jaccard is partly geometric; the
TIMING and FIRST-HOP agreement are the informative results.

DMA side reads the per-day box CSVs produced by download_dma.py
(Timestamp, MMSI, Latitude, Longitude; timestamp DD/MM/YYYY HH:MM:SS, parsed by
name). Spire side extracts the same box from ais_data.zip in one pass (licensed
data never copied/uploaded; a box-only cache stays local, like data/rates/*).

Outputs (results/dma_compare/): summary.json, common_vessels.csv.
"""
import argparse, os, json, time, logging, zipfile, glob
import numpy as np, pandas as pd
from sklearn.neighbors import BallTree

import engine as E
import glitch_filter as GF
import prep_data as P

DK_SEED = (55.70, 12.60)                 # Port of Copenhagen (seed point; see header)
BOX = dict(lat_min=55.0, lat_max=57.0, lon_min=10.0, lon_max=12.8)
WIN_START = pd.Timestamp("2024-12-01 00:00:00", tz="UTC")
WIN_END   = pd.Timestamp("2025-02-01 00:00:00", tz="UTC")
SPEED = 200.0

def in_box(lat, lon):
    return ((lat >= BOX["lat_min"]) & (lat <= BOX["lat_max"]) &
            (lon >= BOX["lon_min"]) & (lon <= BOX["lon_max"]))

def _ns(series_utc):
    return (series_utc.dt.tz_convert("UTC").dt.tz_localize(None)
            .to_numpy().astype("datetime64[ns]").view("int64"))

def glitch_clean(mmsi, lat, lon, t_ns, log, tag):
    df = pd.DataFrame({"mmsi": np.asarray(mmsi).astype(str), "latitude": lat,
                       "longitude": lon, "position_updated_at": pd.to_datetime(t_ns, utc=True)})
    before = len(df)
    out = [GF.remove_glitches(g, speed_threshold=SPEED) for _, g in df.groupby("mmsi")]
    c = pd.concat(out, ignore_index=True)
    log.info("%s glitch filter: %d -> %d rows", tag, before, len(c))
    t = _ns(pd.to_datetime(c["position_updated_at"], utc=True))
    return (c["mmsi"].astype(str).to_numpy(), c["latitude"].to_numpy(float),
            c["longitude"].to_numpy(float), t)

def _load_cache(cache, log, tag):
    df = pd.read_parquet(cache)
    log.info("loaded cached %s box (%d rows) from %s", tag, len(df), cache)
    t = _ns(pd.to_datetime(df["position_updated_at"], utc=True))
    return (df["mmsi"].astype(str).to_numpy(), df["latitude"].to_numpy(float),
            df["longitude"].to_numpy(float), t)

def _save_cache(cache, m, la, lo, t):
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    pd.DataFrame({"mmsi": m, "latitude": la, "longitude": lo,
                  "position_updated_at": pd.to_datetime(t, utc=True)}).to_parquet(cache, index=False)

def extract_spire_box(zip_path, prefer, cache, log):
    if os.path.exists(cache):
        return _load_cache(cache, log, "Spire")
    zf = zipfile.ZipFile(zip_path)
    members = [n for n in zf.namelist()
               if n.lower().endswith(".csv") and not os.path.basename(n).startswith("._")]
    members.sort(key=P.sort_key)
    log.info("Spire members: %d (single pass, Danish box only)", len(members))
    bm, bla, blo, bt = [], [], [], []
    for i, name in enumerate(members):
        d, _ = P.read_member(zf, name, "full", prefer)
        if d is None:
            continue
        lat = d["latitude"].to_numpy(float); lon = d["longitude"].to_numpy(float)
        t = _ns(d["position_updated_at"]); mm = d["mmsi"].astype(str).to_numpy()
        keep = (t >= WIN_START.value) & (t < WIN_END.value) & in_box(lat, lon)
        if keep.any():
            bm.append(mm[keep]); bla.append(lat[keep]); blo.append(lon[keep]); bt.append(t[keep])
        if (i + 1) % 50 == 0:
            log.info("Spire pass %d/%d members, box rows so far %d",
                     i + 1, len(members), sum(len(x) for x in bm))
    if not bm:
        raise SystemExit("no Spire rows in Danish box/window -- Spire coverage here is inadequate; "
                         "stopping (not adjusting the box/window).")
    m = np.concatenate(bm); la = np.concatenate(bla); lo = np.concatenate(blo); t = np.concatenate(bt)
    log.info("Spire box raw rows %d, vessels %d; glitch-cleaning", len(m), len(set(m.tolist())))
    m, la, lo, t = glitch_clean(m, la, lo, t, log, "Spire")
    _save_cache(cache, m, la, lo, t)
    return m, la, lo, t

def load_dma_box(dma_dir, log):
    """Read per-day DMA box CSVs and, PER DAY, filter to box+window and thin to one
    position per vessel per 10-min slot, so the full 267M rows are never held or
    cached at once (that was the hang). Accumulates raw positions + vessels for the
    cadence report, then glitch-cleans the thinned concat. Returns arrays + raw
    positions/vessel. No parquet cache (full data too large)."""
    SLOT_NS = 600 * 1_000_000_000
    files = sorted(glob.glob(os.path.join(dma_dir, "*.csv")))
    log.info("DMA day-files: %d", len(files))
    if not files:
        raise SystemExit(f"no DMA csv files in {dma_dir}")
    parts = []
    raw_rows = 0
    raw_ves = set()
    for i, f in enumerate(files):
        d = pd.read_csv(f)
        d.columns = [c.strip() for c in d.columns]      # parse by NAME
        d["mmsi"] = d["MMSI"].astype(str)
        d["latitude"] = pd.to_numeric(d["Latitude"], errors="coerce")
        d["longitude"] = pd.to_numeric(d["Longitude"], errors="coerce")
        tt = pd.to_datetime(d["Timestamp"], format="%d/%m/%Y %H:%M:%S", errors="coerce", utc=True)
        if tt.isna().any():                              # handle any mid-window format change
            miss = tt.isna()
            tt.loc[miss] = pd.to_datetime(d.loc[miss, "Timestamp"], dayfirst=True,
                                          errors="coerce", utc=True)
        ok = d["latitude"].notnull() & d["longitude"].notnull() & tt.notnull()
        d = d[ok].copy(); d["t"] = _ns(tt[ok])
        la = d["latitude"].to_numpy(float); lo = d["longitude"].to_numpy(float)
        box = in_box(la, lo) & (d["t"].to_numpy() >= WIN_START.value) & (d["t"].to_numpy() < WIN_END.value)
        d = d[box]
        raw_rows += len(d)
        raw_ves.update(d["mmsi"].unique().tolist())
        d = (d.assign(slot=d["t"] // SLOT_NS).sort_values("t", kind="stable")
               .drop_duplicates(["mmsi", "slot"], keep="first"))     # thin THIS day
        parts.append(d[["mmsi", "latitude", "longitude", "t"]])
        if (i + 1) % 10 == 0:
            log.info("DMA %d/%d files (box rows so far %d)", i + 1, len(files), raw_rows)
    df = pd.concat(parts, ignore_index=True)
    m = df["mmsi"].to_numpy(); lat = df["latitude"].to_numpy(float)
    lon = df["longitude"].to_numpy(float); t = df["t"].to_numpy()
    raw_density = round(raw_rows / max(1, len(raw_ves)), 1)
    log.info("DMA box: raw %d rows, %d vessels (%.0f pos/vessel); thinned to %d rows; glitch-cleaning",
             raw_rows, len(raw_ves), raw_density, len(m))
    m, lat, lon, t = glitch_clean(m, lat, lon, t, log, "DMA")
    m, lat, lon, t = thin_one_per_slot(m, lat, lon, t)       # final thin (day-boundary dupes)
    return m, lat, lon, t, raw_density

def run_trace(ds, pz_codes, start_si, dist_km):
    """Mirror of engine.run_core propagation; records infection time + infector.
    Verified against run_core (same final infected set) at runtime."""
    n = ds["n_vessels"]
    state = np.zeros(n, bool)
    infect_t = np.full(n, -1, np.int64)
    infector = np.full(n, E.UNKNOWN, np.int32)
    rad = dist_km / E.EARTH_KM
    for pz in pz_codes:
        state[pz] = True; infector[pz] = E.ADV; infect_t[pz] = ds["sim_start_ns"]
    for si in range(start_si, len(ds["uslot_ns"])):
        a, b = ds["starts"][si], ds["starts"][si + 1]
        codes = ds["codes"][a:b]; lat = ds["lat"][a:b]; lon = ds["lon"][a:b]; tns = ds["t_ns"][a:b]
        m = len(codes)
        if m == 0:
            continue
        coords = np.deg2rad(np.column_stack((lat, lon)))
        tree = BallTree(coords, metric="haversine")
        idx = tree.query_radius(coords, r=rad)
        infected_start = state.copy()
        newly = {}
        for i in range(m):
            ci = codes[i]
            if not infected_start[ci]:
                continue
            for j in idx[i]:
                cj = codes[j]
                if infected_start[cj] or cj in newly:
                    continue
                ct = max(int(tns[i]), int(tns[j]))
                newly[cj] = (ci, ct)
        for cj, (ci, ct) in newly.items():
            state[cj] = True; infector[cj] = ci; infect_t[cj] = ct
    return infect_t, infector

def thin_one_per_slot(m, la, lo, t):
    """Keep one position per vessel per 10-minute slot (earliest in the slot).
    Done in pandas (C-level), not a Python set, so 267M rows stay tractable."""
    SLOT_NS = 600 * 1_000_000_000
    df = pd.DataFrame({"mmsi": np.asarray(m).astype(str),
                       "latitude": np.asarray(la, float), "longitude": np.asarray(lo, float),
                       "t": np.asarray(t, dtype="int64")})
    df["slot"] = df["t"] // SLOT_NS
    df = df.sort_values("t", kind="stable").drop_duplicates(["mmsi", "slot"], keep="first")
    return (df["mmsi"].to_numpy(), df["latitude"].to_numpy(float),
            df["longitude"].to_numpy(float), df["t"].to_numpy())

def build_ds(m, la, lo, t, keep_mmsi):
    mask = np.isin(m, np.asarray(list(keep_mmsi)))
    return E.ds_from_arrays(m[mask], la[mask], lo[mask], t[mask])

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", required=True, help="path to ais_data.zip (Spire, licensed)")
    ap.add_argument("--dma-dir", required=True, help="folder of per-day DMA box CSVs (dma_box)")
    ap.add_argument("--out-dir", default="results/dma_compare")
    ap.add_argument("--cache-dir", default="data/dma_compare")
    ap.add_argument("--manifest", default=None, help="download_dma manifest.json (for missing-day report)")
    ap.add_argument("--timestamp-col", default="position_updated_at")
    ap.add_argument("--rebuild", action="store_true")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    log = logging.getLogger("dma")
    os.makedirs(a.out_dir, exist_ok=True); os.makedirs(a.cache_dir, exist_ok=True)
    scache = os.path.join(a.cache_dir, "spire_dk.parquet")
    if a.rebuild and os.path.exists(scache):
        os.remove(scache)
    t0 = time.time()

    sm, sla, slo, st = extract_spire_box(a.zip, a.timestamp_col, scache, log)
    dm, dla, dlo, dt, dma_raw_density = load_dma_box(a.dma_dir, log)   # already thinned per-day

    # raw per-vessel cadence (pre-thinning), for reporting
    spire_raw_density = round(len(sm) / max(1, len(np.unique(sm))), 1)
    raw_density = {"spire": spire_raw_density, "dma": dma_raw_density}
    log.info("raw positions/vessel: Spire %.0f, DMA %.0f", spire_raw_density, dma_raw_density)

    # deviation (3): thin Spire too (DMA was thinned per-day inside the loader)
    sm, sla, slo, st = thin_one_per_slot(sm, sla, slo, st)
    log.info("after thinning: Spire %d rows, DMA %d rows", len(sm), len(dm))

    sset = set(np.unique(sm).tolist()); dset = set(np.unique(dm).tolist())
    common = sset & dset
    log.info("fleet: Spire-box %d, DMA-box(ClassA) %d, COMMON %d", len(sset), len(dset), len(common))
    if len(common) < 5:
        raise SystemExit("too few common vessels -- Spire and/or DMA coverage in this box/window is "
                         "inadequate; stopping (not adjusting the box/window).")

    ds_s = build_ds(sm, sla, slo, st, common)
    ds_d = build_ds(dm, dla, dlo, dt, common)

    pool_s, si_s = E.candidate_set(ds_s, DK_SEED[0], DK_SEED[1], E.DIST_KM)
    pool_d, si_d = E.candidate_set(ds_d, DK_SEED[0], DK_SEED[1], E.DIST_KM)
    c2m_s = {c: str(u) for c, u in enumerate(ds_s["uniques"])}
    c2m_d = {c: str(u) for c, u in enumerate(ds_d["uniques"])}
    shared_pz = {c2m_s[c] for c in pool_s} & {c2m_d[c] for c in pool_d}
    log.info("candidate pool: Spire %d, DMA %d, shared %d", len(pool_s), len(pool_d), len(shared_pz))
    if not shared_pz:
        raise SystemExit("no shared patient-zero vessel near Copenhagen in both feeds; stopping.")

    m2c_s = {str(u): c for c, u in enumerate(ds_s["uniques"])}
    m2c_d = {str(u): c for c, u in enumerate(ds_d["uniques"])}
    pz_s = [m2c_s[x] for x in shared_pz]
    pz_d = [m2c_d[x] for x in shared_pz]

    it_s, inf_s = run_trace(ds_s, pz_s, si_s, E.DIST_KM)
    it_d, inf_d = run_trace(ds_d, pz_d, si_d, E.DIST_KM)
    for tag, ds, pz, si, it in (("Spire", ds_s, pz_s, si_s, it_s), ("DMA", ds_d, pz_d, si_d, it_d)):
        _, _, state = E.run_core(ds, set(pz), si, E.DIST_KM, return_state=True, breach_mode="any_time")
        if not np.array_equal(state, it >= 0):
            log.warning("PARITY WARNING (%s): run_trace != run_core -- investigate", tag)
        else:
            log.info("parity OK (%s): %d infected", tag, int(state.sum()))

    def inf_mmsi(ds, it):
        return {str(ds["uniques"][c]) for c in np.where(it >= 0)[0]}
    inf_s_set, inf_d_set = inf_mmsi(ds_s, it_s), inf_mmsi(ds_d, it_d)
    inter, union = inf_s_set & inf_d_set, inf_s_set | inf_d_set
    jacc = len(inter) / len(union) if union else float("nan")

    pzs_s, pzs_d = set(pz_s), set(pz_d)
    direct_s = {str(ds_s["uniques"][c]) for c in np.where(np.isin(inf_s, list(pzs_s)))[0]}
    direct_d = {str(ds_d["uniques"][c]) for c in np.where(np.isin(inf_d, list(pzs_d)))[0]}
    d_inter, d_union = direct_s & direct_d, direct_s | direct_d
    d_jacc = len(d_inter) / len(d_union) if d_union else float("nan")

    def day_map(ds, it):
        return {str(ds["uniques"][c]): (int(it[c]) - WIN_START.value) / 1e9 / 86400.0
                for c in np.where(it >= 0)[0]}
    dm_s, dm_d = day_map(ds_s, it_s), day_map(ds_d, it_d)
    diffs = [abs(dm_s[x] - dm_d[x]) for x in inter]
    bs = np.array([dm_s[x] for x in inter]); bd = np.array([dm_d[x] for x in inter])
    corr = float(np.corrcoef(bs, bd)[0, 1]) if len(inter) > 2 else float("nan")
    def cum_at(dm, day):
        return sum(1 for v in dm.values() if v <= day)

    # missing-day report
    dma_days = sorted({os.path.basename(f)[6:16] for f in glob.glob(os.path.join(a.dma_dir, "*.csv"))})
    missing = []
    if a.manifest and os.path.exists(a.manifest):
        try:
            missing = json.load(open(a.manifest)).get("missing_days", [])
        except Exception:
            pass

    summary = {
        "region": "Danish waters (Kattegat / Great Belt / Oresund)", "box": BOX,
        "box_size_km_approx": {"north_south": 222, "east_west": 174},
        "seed_point": {"name": "Port of Copenhagen", "lat": DK_SEED[0], "lon": DK_SEED[1],
                       "note": "deviation: engine has no Danish seeding port; Copenhagen used as the in-box reference point"},
        "window": "2024-12-01..2025-01-31",
        "dma_days_present": len(dma_days), "dma_days_missing": missing,
        "note": ("No chokepoint we study is in this area: regional same-vessel early-propagation "
                 "consistency check, not a chokepoint replication. Box (~222 km) is comparable to the "
                 "185.2 km range, so infected-set agreement is partly geometric; timing and first-hop "
                 "agreement are the informative results. DMA parsed by column name (timestamp DD/MM/YYYY)."),
        "fleet": {"spire_box": len(sset), "dma_box_classA": len(dset), "common": len(common),
                  "common_frac_of_spire": round(len(common) / len(sset), 3),
                  "common_frac_of_dma": round(len(common) / len(dset), 3)},
        "density_positions_per_vessel_raw": raw_density,
        "thinned_to": "one position per vessel per 10-min slot (both feeds; deviation 3)",
        "shared_patient_zeros": len(shared_pz),
        "infected_of_common_fleet": {"spire": len(inf_s_set), "dma": len(inf_d_set),
                                     "both": len(inter), "jaccard": round(jacc, 3)},
        "first_hop_direct_contacts": {"spire": len(direct_s), "dma": len(direct_d),
                                      "both": len(d_inter), "jaccard": round(d_jacc, 3)},
        "infection_day_agreement_both": {"n": len(inter),
            "mean_abs_diff_days": round(float(np.mean(diffs)), 3) if diffs else None,
            "median_abs_diff_days": round(float(np.median(diffs)), 3) if diffs else None,
            "correlation": round(corr, 4)},
        "cumulative_infected": {f"day_{dd}": {"spire": cum_at(dm_s, dd), "dma": cum_at(dm_d, dd)}
                                for dd in [1, 2, 3, 5, 7, 14]},
        "engine_hash": E.engine_hash(), "wall_s": round(time.time() - t0, 1),
    }
    with open(os.path.join(a.out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    with open(os.path.join(a.out_dir, "common_vessels.csv"), "w") as f:
        f.write("mmsi,infected_spire,infected_dma,day_spire,day_dma\n")
        for x in sorted(common):
            f.write(f"{x},{int(x in inf_s_set)},{int(x in inf_d_set)},"
                    f"{round(dm_s[x],3) if x in dm_s else ''},{round(dm_d[x],3) if x in dm_d else ''}\n")

    print("\n============ OPEN-DATA (DMA vs Spire) COMPARISON, Danish waters ============")
    if missing:
        print(f"WARNING: DMA missing {len(missing)} day(s): {missing}")
    print(f"Fleet: Spire-box {len(sset)}, DMA-box Class-A {len(dset)}, common {len(common)} "
          f"({summary['fleet']['common_frac_of_spire']*100:.0f}% of Spire, "
          f"{summary['fleet']['common_frac_of_dma']*100:.0f}% of DMA)")
    print(f"Seeded from {len(shared_pz)} shared patient-zero vessel(s) near Copenhagen.")
    print(f"Infected (common fleet): Spire {len(inf_s_set)}, DMA {len(inf_d_set)}, both {len(inter)} "
          f"-> Jaccard {jacc:.3f}")
    print(f"First-hop direct contacts: Spire {len(direct_s)}, DMA {len(direct_d)}, both {len(d_inter)} "
          f"-> Jaccard {d_jacc:.3f}")
    if diffs:
        print(f"Infection-day agreement on {len(inter)} shared-infected vessels: "
              f"median |diff| {np.median(diffs):.2f} d, mean {np.mean(diffs):.2f} d, corr {corr:.3f}")
    print(f"wrote {a.out_dir}/summary.json and common_vessels.csv  (wall {summary['wall_s']}s)")
    print("============================================================================")

if __name__ == "__main__":
    main()
