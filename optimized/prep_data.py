#!/usr/bin/env python3
"""
prep_data.py -- build the cleaned, sampled dataset(s) ONCE from the raw
ais_data.zip, for reuse across all reruns. Runs natively on the Mac.

Faithful to the repo pipeline:
  * sampling reproduces preprocess.py: global np.random.seed(SEED), then for each
    time slot (ascending) the newly-introduced vessels are selected at nested
    fractions (1% subset of 2.5% subset of 5% ...). We compute each vessel's
    FIRST (min) time-slot in one streaming pass, which is exactly when
    preprocess marks it "new"; within each introduction-slot batch the vessels
    are ordered deterministically (sorted by MMSI) before the seeded shuffle, so
    the sample is fully reproducible and FIXED across reruns.
      NOTE/flag: the original selected_boats files were not retained on disk, so
      this regenerates the sample by the same METHOD and seed; it is not
      guaranteed bit-identical to the paper's original draw (which depended on
      in-memory row/stream order). Documented in the manifest.
  * cleaning reuses the repo's own glitch_filter.remove_glitches (speed
    threshold, default 200 km/h -- the data_loader/glitch_filter CLI default).
  * per-file timestamp column: 'historical' in the member name -> position_timestamp,
    else position_updated_at (matches data_loader.py); recorded per file.

Outputs (in --out-dir):
  <r>pct_selected_boats.txt   one MMSI per line, for every rate (nested)
  rate_<r>pct.parquet         cleaned rows for that rate's vessels (built rates)
  prep_manifest.json          seed, rates, counts, speed threshold, timestamp
                              policy, sha256 of each output, method notes
"""
import argparse, io, json, hashlib, logging, os, time, zipfile
import numpy as np, pandas as pd
import glitch_filter as GF

FIXED_START = pd.Timestamp("2024-12-01 00:00:00", tz="UTC")
FIXED_END   = pd.Timestamp("2025-02-01 00:00:00", tz="UTC")
SLOT_NS = 600 * 1_000_000_000
DEFAULT_RATES = [0.01, 0.025, 0.05, 0.075, 0.10]
SPEED_THRESHOLD = 200.0

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return "sha256:" + h.hexdigest()

def sort_key(name):
    base = os.path.basename(name)
    group = 1 if "historical" in base.lower() else 0
    tok = base.rsplit("_", 1)
    num = float("inf")
    if len(tok) == 2:
        try: num = int(tok[1].split(".")[0])
        except ValueError: pass
    return (group, num)

def read_member(zf, name, cols_needed, prefer="position_updated_at"):
    """Read one zip member into a DataFrame with mmsi, position_updated_at(+ coords
    if requested). Sniffs the header first: uses `prefer` as the timestamp column
    when present (preprocess.py default), else position_timestamp, else
    position_updated_at. Returns (df, column_used), or (None, None) for a member
    that is not a usable data CSV (e.g. a macOS '._' sidecar, or month2 files
    without coordinates when full columns are needed)."""
    with zf.open(name) as fh0:
        header = [h.strip() for h in io.TextIOWrapper(fh0, encoding="latin1").readline().strip().split(",")]
    hset = set(header)
    if "mmsi" not in hset:
        return None, None
    if prefer in hset:
        tscol = prefer
    elif "position_timestamp" in hset:
        tscol = "position_timestamp"
    elif "position_updated_at" in hset:
        tscol = "position_updated_at"
    else:
        return None, None
    if cols_needed == "full" and not {"latitude", "longitude"} <= hset:
        return None, None
    usecols = ["mmsi", tscol] + (["latitude", "longitude"] if cols_needed == "full" else [])
    with zf.open(name) as fh:
        df = pd.read_csv(io.TextIOWrapper(fh, encoding="latin1"), usecols=usecols)
    if tscol != "position_updated_at":
        df = df.rename(columns={tscol: "position_updated_at"})
    if cols_needed == "full":
        df = df[df["latitude"].notnull() & df["longitude"].notnull()]
    df["position_updated_at"] = pd.to_datetime(df["position_updated_at"], errors="coerce", utc=True)
    df = df[df["position_updated_at"].notnull()]
    return df, tscol

def pass1_min_slot(zf, members, log, prefer):
    """Return {mmsi: earliest time_slot ns within the window}."""
    min_slot = {}
    policy = {}
    for i, name in enumerate(members):
        df, used = read_member(zf, name, "min", prefer)
        if df is None:
            policy[os.path.basename(name)] = "skipped(no usable columns)"
            continue
        policy[os.path.basename(name)] = used
        t_ns = df["position_updated_at"].dt.tz_convert("UTC").dt.tz_localize(None).to_numpy().astype("datetime64[ns]").view("int64")
        slot = (t_ns // SLOT_NS) * SLOT_NS
        in_win = (slot >= FIXED_START.value) & (slot < FIXED_END.value)
        mm = df["mmsi"].to_numpy()[in_win]; slot = slot[in_win]
        for m, s in zip(mm, slot):
            s = int(s)
            if m not in min_slot or s < min_slot[m]:
                min_slot[m] = s
        if (i + 1) % 50 == 0:
            log.info("pass1 %d/%d members, %d vessels so far", i + 1, len(members), len(min_slot))
    return min_slot, policy

def select_samples(min_slot, rates, seed):
    """Reproduce preprocess nested seeded sampling using per-vessel intro slot."""
    np.random.seed(seed)
    by_slot = {}
    for m, s in min_slot.items():
        by_slot.setdefault(s, []).append(m)
    selected = {r: [] for r in rates}
    for s in sorted(by_slot):
        new = sorted(by_slot[s])                 # deterministic batch order
        np.random.shuffle(new)                   # seeded (legacy RNG, as in repo)
        for r in sorted(rates):
            n = round(r * len(new))
            selected[r].extend(new[:n])          # nested prefixes
    # enforce nesting explicitly (defensive) and uniqueness preserving order
    return {r: list(dict.fromkeys(selected[r])) for r in rates}

def pass2_extract_clean(zf, top_set, members, speed_threshold, log, prefer):
    """Collect rows for vessels in top_set, glitch-filter per vessel."""
    buckets = {}
    for i, name in enumerate(members):
        df, _ = read_member(zf, name, "full", prefer)
        if df is None:
            continue
        df = df[df["mmsi"].isin(top_set)]
        if not df.empty:
            for m, g in df.groupby("mmsi"):
                buckets.setdefault(m, []).append(g[["mmsi", "latitude", "longitude", "position_updated_at"]])
        if (i + 1) % 50 == 0:
            log.info("pass2 %d/%d members, %d vessels buffered", i + 1, len(members), len(buckets))
    cleaned = []
    for m, parts in buckets.items():
        g = pd.concat(parts, ignore_index=True)
        g["position_updated_at"] = pd.to_datetime(g["position_updated_at"], utc=True)
        cg = GF.remove_glitches(g, speed_threshold=speed_threshold)   # repo's own cleaner
        cleaned.append(cg)
    out = pd.concat(cleaned, ignore_index=True) if cleaned else pd.DataFrame(
        columns=["mmsi", "latitude", "longitude", "position_updated_at"])
    out["mmsi"] = out["mmsi"].astype(str)
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", required=True, help="path to ais_data.zip")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--rates", nargs="+", type=float, default=DEFAULT_RATES,
                    help="all rates to SELECT (nested); default 1/2.5/5/7.5/10%%")
    ap.add_argument("--build-rates", nargs="+", type=float, default=[0.01],
                    help="which rates to MATERIALIZE as parquet now (default 1%%)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--timestamp-col", default="position_updated_at",
                    help="timestamp column used for ALL files (preprocess.py default); "
                         "falls back to the other name per file if absent")
    ap.add_argument("--speed-threshold", type=float, default=SPEED_THRESHOLD)
    ap.add_argument("--limit-files", type=int, default=0, help="debug: cap members read")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    log = logging.getLogger("prep")
    os.makedirs(a.out_dir, exist_ok=True)

    zf = zipfile.ZipFile(a.zip)
    members = [n for n in zf.namelist()
               if n.lower().endswith(".csv")
               and not os.path.basename(n).startswith("._")   # macOS AppleDouble sidecars
               and not n.startswith("__MACOSX")]
    members.sort(key=sort_key)
    if a.limit_files:
        members = members[:a.limit_files]
    log.info("members: %d", len(members))

    t0 = time.time()
    min_slot, policy = pass1_min_slot(zf, members, log, a.timestamp_col)
    log.info("pass1 done: %d vessels in %.0fs", len(min_slot), time.time() - t0)

    samples = select_samples(min_slot, a.rates, a.seed)
    rate_label = lambda r: f"{round(r*100):.4g}"
    for r in a.rates:
        p = os.path.join(a.out_dir, f"{rate_label(r)}pct_selected_boats.txt")
        with open(p, "w") as f:
            f.write("\n".join(str(m) for m in samples[r]) + "\n")
        log.info("rate %.4g%%: %d vessels -> %s", r*100, len(samples[r]), p)

    build = sorted(a.build_rates)
    top_rate = max(build)
    top_set = set(str(m) for m in samples[top_rate])
    # also keep int forms for isin robustness
    top_set |= set(samples[top_rate])
    t1 = time.time()
    cleaned_top = pass2_extract_clean(zf, top_set, members, a.speed_threshold, log, a.timestamp_col)
    log.info("pass2 done: %d cleaned rows in %.0fs", len(cleaned_top), time.time() - t1)

    manifest = {"seed": a.seed, "rates": a.rates, "build_rates": build,
                "speed_threshold_kmh": a.speed_threshold, "window": [str(FIXED_START), str(FIXED_END)],
                "n_members": len(members), "vessels_total": len(min_slot),
                "sample_method": "min-slot nested seeded (reproduces preprocess.py method; "
                                 "batch order sorted-by-mmsi then np.random.shuffle; not bit-identical "
                                 "to unavailable original selected_boats)",
                "timestamp_policy_sample": policy, "outputs": {}}
    for r in build:
        rs = set(str(m) for m in samples[r])
        sub = cleaned_top[cleaned_top["mmsi"].astype(str).isin(rs)].reset_index(drop=True)
        outp = os.path.join(a.out_dir, f"rate_{rate_label(r)}pct.parquet")
        sub.to_parquet(outp, index=False)
        manifest["outputs"][f"{rate_label(r)}pct"] = {
            "parquet": os.path.basename(outp), "rows": int(len(sub)),
            "vessels": int(sub["mmsi"].nunique()), "sha256": sha256(outp)}
        log.info("built %s: %d rows, %d vessels", outp, len(sub), sub["mmsi"].nunique())
    with open(os.path.join(a.out_dir, "prep_manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    print(json.dumps(manifest, indent=2))

if __name__ == "__main__":
    main()
