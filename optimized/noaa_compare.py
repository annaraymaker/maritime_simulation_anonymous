#!/usr/bin/env python3
"""
noaa_compare.py -- open-data reproducibility check (Section V appendix).

GOAL: show the ship-to-ship worm propagation mechanism is NOT an artifact of the
licensed Spire satellite feed, by reproducing it on independently collected,
publicly downloadable NOAA / MarineCadastre terrestrial AIS for the Los Angeles /
Long Beach region over the SAME window (2024-12-01 .. 2025-01-31).

WHY regional / early-hop only (state this plainly in the paper):
  NOAA AIS is terrestrial -- it only sees vessels within coastal range of shore
  receivers, so it CANNOT observe ocean-crossing chokepoint reach. This is not a
  Table II replication. Instead, in the LA box where both feeds have coverage, we
  check (a) the two feeds see the same vessels, and (b) seeding the SAME vessels
  produces the SAME early propagation (direct contacts and infection times).
  Agreement => the contact dynamics are a property of real vessel movement,
  reproducible on open data, not a Spire artifact.

FAITHFUL TO THE MAIN PIPELINE:
  * same glitch_filter (speed threshold 200 km/h), same RF range
    (engine.DIST_KM = 185.2 km), same 10-min slots, same one-hop-per-slot rule.
  * Spire side: ONE pass over ais_data.zip, filtered to the LA box + window using
    the repo's own read_member. The licensed data is never copied or uploaded; a
    LA-only derived cache stays local on this machine, exactly like data/rates/*.
  * NOAA side: the 62 filtered daily CSVs. NOTE/FLAG: NOAA changed format
    mid-window -- December files are MMSI,BaseDateTime,LAT,LON,... and January
    files are mmsi,base_date_time,longitude,latitude,... (lat/lon columns
    SWAPPED, lowercase names, space timestamps). We map by column NAME, never by
    position, so both halves parse correctly. Restricted to Class A (NOAA carries
    small Class B craft the satellite feed does not track).
  * Comparison restricted to the COMMON MMSI set (vessels BOTH feeds recorded in
    the box/window), so the only difference is which feed logged their positions.

run_trace() below mirrors engine.run_core()'s propagation exactly but records the
infection time and infector per vessel. It is verified AT RUNTIME against
engine.run_core (same final infected set) so the trace cannot silently diverge
from the validated engine.

Outputs (--out-dir, default results/noaa_compare/):
  summary.json         headline comparability + agreement numbers
  common_vessels.csv   per common vessel: infection day in each feed
"""
import argparse, os, json, time, logging, zipfile, glob
import numpy as np, pandas as pd
from sklearn.neighbors import BallTree

import engine as E
import glitch_filter as GF
import prep_data as P

LA_PORT = E.SEEDING_PORTS["Los_Angeles"]          # (33.741, -118.272)
BOX = dict(lat_min=32.5, lat_max=34.5, lon_min=-119.5, lon_max=-117.0)
WIN_START = pd.Timestamp("2024-12-01 00:00:00", tz="UTC")
WIN_END   = pd.Timestamp("2025-02-01 00:00:00", tz="UTC")
SPEED = 200.0

# NOAA column name -> canonical name (handles BOTH the Dec and Jan layouts)
NOAA_MAP = {
    "mmsi": "mmsi", "MMSI": "mmsi",
    "latitude": "latitude", "LAT": "latitude",
    "longitude": "longitude", "LON": "longitude",
    "base_date_time": "position_updated_at", "BaseDateTime": "position_updated_at",
    "transceiver": "klass", "TransceiverClass": "klass",
}


def in_box(lat, lon):
    return ((lat >= BOX["lat_min"]) & (lat <= BOX["lat_max"]) &
            (lon >= BOX["lon_min"]) & (lon <= BOX["lon_max"]))


def _ns(series_utc):
    return (series_utc.dt.tz_convert("UTC").dt.tz_localize(None)
            .to_numpy().astype("datetime64[ns]").view("int64"))


def glitch_clean(mmsi, lat, lon, t_ns, log, tag):
    """Apply the repo glitch filter per vessel to in-memory arrays."""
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
    log.info("loaded cached %s LA (%d rows) from %s", tag, len(df), cache)
    t = _ns(pd.to_datetime(df["position_updated_at"], utc=True))
    return (df["mmsi"].astype(str).to_numpy(), df["latitude"].to_numpy(float),
            df["longitude"].to_numpy(float), t)


def _save_cache(cache, m, la, lo, t):
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    pd.DataFrame({"mmsi": m, "latitude": la, "longitude": lo,
                  "position_updated_at": pd.to_datetime(t, utc=True)}).to_parquet(cache, index=False)


def extract_spire_la(zip_path, prefer, cache, log):
    if os.path.exists(cache):
        return _load_cache(cache, log, "Spire")
    zf = zipfile.ZipFile(zip_path)
    members = [n for n in zf.namelist()
               if n.lower().endswith(".csv") and not os.path.basename(n).startswith("._")]
    members.sort(key=P.sort_key)
    log.info("Spire members: %d (single pass, LA box only)", len(members))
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
            log.info("Spire pass %d/%d members, LA rows so far %d",
                     i + 1, len(members), sum(len(x) for x in bm))
    if not bm:
        raise SystemExit("no Spire rows in LA box/window -- check the zip path")
    m = np.concatenate(bm); la = np.concatenate(bla); lo = np.concatenate(blo); t = np.concatenate(bt)
    log.info("Spire LA raw rows %d, vessels %d; glitch-cleaning", len(m), len(set(m.tolist())))
    m, la, lo, t = glitch_clean(m, la, lo, t, log, "Spire")
    _save_cache(cache, m, la, lo, t)      # LA subset only; stays local, never shared
    return m, la, lo, t


def load_noaa_la(noaa_dir, cache, log):
    if os.path.exists(cache):
        return _load_cache(cache, log, "NOAA")
    files = sorted(glob.glob(os.path.join(noaa_dir, "*.csv")))
    log.info("NOAA files: %d", len(files))
    if not files:
        raise SystemExit(f"no NOAA csv files in {noaa_dir}")
    parts = []
    for i, f in enumerate(files):
        hdr = pd.read_csv(f, nrows=0)
        cols = {c: NOAA_MAP[c] for c in hdr.columns if c in NOAA_MAP}
        if "klass" not in cols.values():         # no transceiver-class column -> keep all, flag
            log.warning("%s has no transceiver-class column; keeping all rows", os.path.basename(f))
        d = pd.read_csv(f, usecols=list(cols.keys())).rename(columns=cols)
        if "klass" in d.columns:
            d = d[d["klass"].astype(str).str.upper() == "A"]
        d["mmsi"] = d["mmsi"].astype(str)
        d["latitude"] = pd.to_numeric(d["latitude"], errors="coerce")
        d["longitude"] = pd.to_numeric(d["longitude"], errors="coerce")
        tt = pd.to_datetime(d["position_updated_at"], errors="coerce", utc=True)
        ok = d["latitude"].notnull() & d["longitude"].notnull() & tt.notnull()
        d = d[ok]; d["position_updated_at"] = tt[ok]
        parts.append(d[["mmsi", "latitude", "longitude", "position_updated_at"]])
        if (i + 1) % 10 == 0:
            log.info("NOAA %d/%d files", i + 1, len(files))
    df = pd.concat(parts, ignore_index=True)
    lat = df["latitude"].to_numpy(float); lon = df["longitude"].to_numpy(float)
    t = _ns(df["position_updated_at"])
    keep = in_box(lat, lon) & (t >= WIN_START.value) & (t < WIN_END.value)
    m = df["mmsi"].to_numpy()[keep]; lat = lat[keep]; lon = lon[keep]; t = t[keep]
    log.info("NOAA LA Class-A raw rows %d, vessels %d; glitch-cleaning", len(m), len(set(m.tolist())))
    m, lat, lon, t = glitch_clean(m, lat, lon, t, log, "NOAA")
    _save_cache(cache, m, lat, lon, t)
    return m, lat, lon, t


def run_trace(ds, pz_codes, start_si, dist_km):
    """Mirror of engine.run_core propagation; records infection time + infector
    per vessel. Mechanics identical to run_core (same BallTree haversine query,
    same one-hop-per-slot, same 185.2 km range). Verified against run_core below."""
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


def build_ds(m, la, lo, t, keep_mmsi):
    mask = np.isin(m, np.asarray(list(keep_mmsi)))
    return E.ds_from_arrays(m[mask], la[mask], lo[mask], t[mask])


def mmsi_to_code(ds):
    return {str(u): c for c, u in enumerate(ds["uniques"])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", required=True, help="path to ais_data.zip (Spire, licensed)")
    ap.add_argument("--noaa-dir", required=True, help="folder of filtered NOAA daily CSVs (noaa_la)")
    ap.add_argument("--out-dir", default="results/noaa_compare")
    ap.add_argument("--cache-dir", default="data/noaa_compare")
    ap.add_argument("--timestamp-col", default="position_updated_at")
    ap.add_argument("--rebuild", action="store_true", help="ignore caches and rebuild both LA datasets")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    log = logging.getLogger("cmp")
    os.makedirs(a.out_dir, exist_ok=True); os.makedirs(a.cache_dir, exist_ok=True)
    scache = os.path.join(a.cache_dir, "spire_la.parquet")
    ncache = os.path.join(a.cache_dir, "noaa_la_classA.parquet")
    if a.rebuild:
        for c in (scache, ncache):
            if os.path.exists(c):
                os.remove(c)
    t0 = time.time()

    sm, sla, slo, st = extract_spire_la(a.zip, a.timestamp_col, scache, log)
    nm, nla, nlo, nt = load_noaa_la(a.noaa_dir, ncache, log)

    sset, nset = set(sm.tolist()), set(nm.tolist())
    common = sset & nset
    log.info("fleet: Spire-LA %d, NOAA-LA(ClassA) %d, COMMON %d", len(sset), len(nset), len(common))
    if len(common) < 5:
        raise SystemExit("too few common vessels to compare")

    ds_s = build_ds(sm, sla, slo, st, common)
    ds_n = build_ds(nm, nla, nlo, nt, common)

    # patient zeros = LA candidate vessels eligible in BOTH feeds (shared seed set)
    pool_s, si_s = E.candidate_set(ds_s, LA_PORT[0], LA_PORT[1], E.DIST_KM)
    pool_n, si_n = E.candidate_set(ds_n, LA_PORT[0], LA_PORT[1], E.DIST_KM)
    code2mmsi_s = {c: str(u) for c, u in enumerate(ds_s["uniques"])}
    code2mmsi_n = {c: str(u) for c, u in enumerate(ds_n["uniques"])}
    pool_s_mmsi = {code2mmsi_s[c] for c in pool_s}
    pool_n_mmsi = {code2mmsi_n[c] for c in pool_n}
    shared_pz = pool_s_mmsi & pool_n_mmsi
    log.info("LA candidate pool: Spire %d, NOAA %d, shared %d",
             len(pool_s_mmsi), len(pool_n_mmsi), len(shared_pz))
    if not shared_pz:
        raise SystemExit("no shared patient-zero vessel near LA in both feeds")

    m2c_s, m2c_n = mmsi_to_code(ds_s), mmsi_to_code(ds_n)
    pz_s = [m2c_s[x] for x in shared_pz]
    pz_n = [m2c_n[x] for x in shared_pz]

    # trace, and VERIFY the trace matches the validated engine's infected set
    it_s, inf_s = run_trace(ds_s, pz_s, si_s, E.DIST_KM)
    it_n, inf_n = run_trace(ds_n, pz_n, si_n, E.DIST_KM)
    for tag, ds, pz, si, it in (("Spire", ds_s, pz_s, si_s, it_s), ("NOAA", ds_n, pz_n, si_n, it_n)):
        _, _, state = E.run_core(ds, set(pz), si, E.DIST_KM, return_state=True, breach_mode="any_time")
        if not np.array_equal(state, it >= 0):
            log.warning("PARITY WARNING (%s): run_trace infected set != run_core -- investigate", tag)
        else:
            log.info("parity OK (%s): run_trace matches engine.run_core (%d infected)", tag, int(state.sum()))

    def inf_mmsi(ds, it):
        return {str(ds["uniques"][c]) for c in np.where(it >= 0)[0]}

    inf_s_set = inf_mmsi(ds_s, it_s)
    inf_n_set = inf_mmsi(ds_n, it_n)
    inter = inf_s_set & inf_n_set
    union = inf_s_set | inf_n_set
    jacc = len(inter) / len(union) if union else float("nan")

    # direct first-hop contacts (infector is a patient zero)
    pzs_s, pzs_n = set(pz_s), set(pz_n)
    direct_s = {str(ds_s["uniques"][c]) for c in np.where(np.isin(inf_s, list(pzs_s)))[0]}
    direct_n = {str(ds_n["uniques"][c]) for c in np.where(np.isin(inf_n, list(pzs_n)))[0]}
    d_inter = direct_s & direct_n
    d_union = direct_s | direct_n
    d_jacc = len(d_inter) / len(d_union) if d_union else float("nan")

    # per-vessel infection day (days since fixed WIN_START, comparable across feeds)
    def day_map(ds, it):
        out = {}
        for c in np.where(it >= 0)[0]:
            out[str(ds["uniques"][c])] = (int(it[c]) - WIN_START.value) / 1e9 / 86400.0
        return out
    dm_s, dm_n = day_map(ds_s, it_s), day_map(ds_n, it_n)

    # timing agreement on vessels infected in BOTH
    diffs = [abs(dm_s[x] - dm_n[x]) for x in inter]
    both_days_s = np.array([dm_s[x] for x in inter]); both_days_n = np.array([dm_n[x] for x in inter])
    corr = float(np.corrcoef(both_days_s, both_days_n)[0, 1]) if len(inter) > 2 else float("nan")

    def cum_at(dm, day):
        return sum(1 for v in dm.values() if v <= day)
    marks = [1, 2, 3, 5, 7, 14]

    summary = {
        "region": "Los Angeles / Long Beach", "box": BOX,
        "window": "2024-12-01..2025-01-31",
        "note": ("NOAA terrestrial AIS cannot observe ocean-crossing chokepoint reach; "
                 "this is a regional same-vessel early-propagation consistency check, "
                 "not a Table II replication. December and January NOAA files use "
                 "different column layouts (lat/lon swapped); parsed by name."),
        "fleet": {"spire_la": len(sset), "noaa_la_classA": len(nset), "common": len(common),
                  "common_frac_of_spire": round(len(common) / len(sset), 3),
                  "common_frac_of_noaa": round(len(common) / len(nset), 3)},
        "density_positions_per_vessel": {
            "spire": round(len(sm) / max(1, len(sset)), 1),
            "noaa": round(len(nm) / max(1, len(nset)), 1)},
        "shared_patient_zeros": len(shared_pz),
        "infected_of_common_fleet": {"spire": len(inf_s_set), "noaa": len(inf_n_set),
                                     "both": len(inter), "jaccard": round(jacc, 3)},
        "first_hop_direct_contacts": {"spire": len(direct_s), "noaa": len(direct_n),
                                      "both": len(d_inter), "jaccard": round(d_jacc, 3)},
        "infection_day_agreement_both": {
            "n": len(inter),
            "mean_abs_diff_days": round(float(np.mean(diffs)), 3) if diffs else None,
            "median_abs_diff_days": round(float(np.median(diffs)), 3) if diffs else None,
            "correlation": round(corr, 4)},
        "cumulative_infected": {f"day_{d}": {"spire": cum_at(dm_s, d), "noaa": cum_at(dm_n, d)}
                                for d in marks},
        "engine_hash": E.engine_hash(), "wall_s": round(time.time() - t0, 1),
    }
    with open(os.path.join(a.out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    # per common vessel table
    with open(os.path.join(a.out_dir, "common_vessels.csv"), "w") as f:
        f.write("mmsi,infected_spire,infected_noaa,day_spire,day_noaa\n")
        for x in sorted(common):
            f.write(f"{x},{int(x in inf_s_set)},{int(x in inf_n_set)},"
                    f"{round(dm_s[x],3) if x in dm_s else ''},{round(dm_n[x],3) if x in dm_n else ''}\n")

    print("\n================ OPEN-DATA (NOAA vs Spire) COMPARISON, Los Angeles ================")
    print(f"Fleet: Spire-LA {len(sset)}, NOAA-LA Class-A {len(nset)}, common {len(common)} "
          f"({summary['fleet']['common_frac_of_spire']*100:.0f}% of Spire, "
          f"{summary['fleet']['common_frac_of_noaa']*100:.0f}% of NOAA)")
    print(f"Seeded from {len(shared_pz)} shared LA patient-zero vessel(s).")
    print(f"Infected (common fleet): Spire {len(inf_s_set)}, NOAA {len(inf_n_set)}, "
          f"both {len(inter)}  -> Jaccard {jacc:.3f}")
    print(f"First-hop direct contacts: Spire {len(direct_s)}, NOAA {len(direct_n)}, "
          f"both {len(d_inter)} -> Jaccard {d_jacc:.3f}")
    if diffs:
        print(f"Infection-day agreement on {len(inter)} shared-infected vessels: "
              f"median |diff| {np.median(diffs):.2f} d, mean {np.mean(diffs):.2f} d, corr {corr:.3f}")
    print(f"wrote {a.out_dir}/summary.json and common_vessels.csv  (wall {summary['wall_s']}s)")
    print("===================================================================================")


if __name__ == "__main__":
    main()
