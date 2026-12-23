#!/usr/bin/env python3
"""
download_dma.py -- fetch Danish Maritime Authority open historical AIS for the
reproducibility check (Danish analogue of the NOAA pull).

Source : http://web.ais.dk/aisdata/  -> daily files aisdk-YYYY-MM-DD.zip (one CSV
         inside). Open data, (c) Danish Maritime Authority, free to use with
         attribution under the DMA "Conditions for the use of data".
Runs    : NATIVELY on the Mac (needs ordinary internet; the sandbox proxy blocks
          web.ais.dk).

For each day in 2024-12-01 .. 2025-01-31:
  * download the zip, record its SHA-256 and byte size,
  * parse the CSV by COLUMN NAME (DMA header: Timestamp, Type of mobile, MMSI,
    Latitude, Longitude, ... ; timestamp format DD/MM/YYYY HH:MM:SS),
  * keep only "Class A" rows inside the Danish box, write one small CSV per day
    (Timestamp, MMSI, Latitude, Longitude),
  * delete the big zip to save disk (hash already recorded).
Writes manifest.json (file list, raw + kept row counts, SHA-256) and reports any
MISSING days. Never shortens the window silently.

Only columns 0-4 of each row are read (Timestamp..Longitude); these precede any
free-text field (Name, Destination), so unquoted commas later in a row cannot
corrupt them.
"""
import os, io, csv, json, hashlib, zipfile, subprocess, datetime

BASE = "http://aisdata.ais.dk/"
OUT  = os.path.expanduser("~/Documents/DMA Data")
BOXDIR = os.path.join(OUT, "dma_box")
# Danish box: Kattegat / Great Belt / Oresund
LATMIN, LATMAX, LONMIN, LONMAX = 55.0, 57.0, 10.0, 12.8
START = datetime.date(2024, 12, 1)
END   = datetime.date(2025, 1, 31)
KEEP_ZIP = False          # set True to retain the downloaded zips (needs ~100+ GB)

def daterange(a, b):
    d = a
    while d <= b:
        yield d
        d += datetime.timedelta(days=1)

def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()

def fetch(url, dest):
    """Download with curl: force IPv4, follow redirects, retry, per-file cap.
    Returns curl's exit code (0 = success)."""
    if os.path.exists(dest):
        os.remove(dest)
    cmd = ["curl", "-4", "-fL", "-sS", "--connect-timeout", "30", "--max-time", "5400",
           "--retry", "5", "--retry-delay", "5", "--retry-connrefused", "-o", dest, url]
    return subprocess.run(cmd).returncode

def main():
    os.makedirs(BOXDIR, exist_ok=True)
    manifest = {"source": BASE, "box_latmin_latmax_lonmin_lonmax": [LATMIN, LATMAX, LONMIN, LONMAX],
                "window": [str(START), str(END)], "class_filter": "Class A",
                "files": [], "missing_days": []}
    for d in daterange(START, END):
        tag = d.strftime("%Y-%m-%d")
        fn  = f"aisdk-{tag}.zip"
        url = f"{BASE}{d.year}/{fn}"          # S3 keys live under a year prefix
        zpath = os.path.join(OUT, fn)
        print(f"[{tag}] downloading {url}", flush=True)
        rc = fetch(url, zpath)
        if rc != 0 or not os.path.exists(zpath):
            print(f"[{tag}] MISSING/ERROR: curl exit {rc}", flush=True)
            manifest["missing_days"].append(tag)
            if os.path.exists(zpath):
                os.remove(zpath)
            continue
        sha = sha256_file(zpath)
        zbytes = os.path.getsize(zpath)
        raw = kept = 0
        outp = os.path.join(BOXDIR, f"aisdk-{tag}.csv")
        try:
            with zipfile.ZipFile(zpath) as zf:
                member = [n for n in zf.namelist() if n.lower().endswith(".csv")][0]
                with zf.open(member) as fh, open(outp, "w", newline="") as of:
                    r = csv.reader(io.TextIOWrapper(fh, encoding="latin1"))
                    header = [h.strip().lstrip("#").strip() for h in next(r)]   # DMA uses "# Timestamp"
                    idx = {h: i for i, h in enumerate(header)}
                    def gi(*names):
                        for n in names:
                            if n in idx:
                                return idx[n]
                        return None
                    iTS, iTYPE = gi("Timestamp"), gi("Type of mobile")
                    iMM, iLAT, iLON = gi("MMSI"), gi("Latitude"), gi("Longitude")
                    if None in (iTS, iTYPE, iMM, iLAT, iLON):
                        print(f"[{tag}] UNEXPECTED HEADER, skipping: {header}", flush=True)
                        manifest["files"].append({"date": tag, "zip": fn, "sha256": sha,
                                                  "error": "unexpected header", "header": header})
                        if not KEEP_ZIP:
                            os.remove(zpath)
                        continue
                    w = csv.writer(of)
                    w.writerow(["Timestamp", "MMSI", "Latitude", "Longitude"])
                    for row in r:
                        raw += 1
                        try:
                            if row[iTYPE].strip() != "Class A":
                                continue
                            la = float(row[iLAT]); lo = float(row[iLON])
                        except (ValueError, IndexError):
                            continue
                        if LATMIN <= la <= LATMAX and LONMIN <= lo <= LONMAX:
                            w.writerow([row[iTS], row[iMM], row[iLAT], row[iLON]])
                            kept += 1
        except zipfile.BadZipFile as e:
            print(f"[{tag}] BAD ZIP: {e}", flush=True)
            manifest["missing_days"].append(tag)
            if os.path.exists(zpath):
                os.remove(zpath)
            continue
        manifest["files"].append({"date": tag, "zip": fn, "sha256": sha, "zip_bytes": zbytes,
                                  "raw_rows": raw, "kept_rows_classA_inbox": kept})
        print(f"[{tag}] raw {raw:,} -> kept(ClassA,in-box) {kept:,}", flush=True)
        if not KEEP_ZIP:
            os.remove(zpath)
    with open(os.path.join(OUT, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"\nDONE. days kept: {len(manifest['files'])}, missing: {manifest['missing_days'] or 'none'}")
    if manifest["missing_days"]:
        print("NOTE: window has missing days above; reported, not shortened.")

if __name__ == "__main__":
    main()
