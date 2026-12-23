#!/usr/bin/env python3
"""
run_reruns.py -- run N reruns for one (port, rate), one OS process per run via
multiprocessing (no Dask, no joblib). The cleaned dataset is loaded ONCE and
shared read-only across workers through shared memory, so RAM is ~one dataset
copy regardless of worker count. Resumable; appends one CSV row per finished run.

Usage:
  python run_reruns.py --data rate_1pct.parquet --port Jebel_Ali --rate 1 \
      --runs 20 --base-seed 1000 --out-csv results/reruns.csv [--workers N]

CSV columns:
  port, rate, run_index, seed, first_victim_id, pool_size, n_patient_zeros,
  n_infected, wall_s, engine_hash, finished_utc,
  and for each chokepoint T:  T__time_h (float or NOT_REACHED), T__hops, T__collateral
"""
import argparse, csv, json, os, time, subprocess
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import shared_memory
import numpy as np
import engine as E

TARGETS = list(E.TARGET_LOCATIONS)
_G = {}   # worker globals

def detect_resources():
    cores = os.cpu_count() or 1
    pcores = cores
    mem_gb = None
    try:  # macOS performance-core count
        pcores = int(subprocess.check_output(["sysctl", "-n", "hw.perflevel0.logicalcpu"]).strip())
    except Exception:
        pass
    try:
        mem_gb = int(subprocess.check_output(["sysctl", "-n", "hw.memsize"]).strip()) / 1e9
    except Exception:
        try:
            import psutil; mem_gb = psutil.virtual_memory().total / 1e9
        except Exception:
            mem_gb = None
    return cores, pcores, mem_gb

def choose_workers(pcores, mem_gb, dataset_bytes, requested):
    if requested and requested > 0:
        return requested
    w = pcores
    # shared dataset is not multiplied; per-run extra state is tiny. Keep headroom:
    if mem_gb:
        budget = int((mem_gb * 0.75 - dataset_bytes / 1e9) / 0.3)  # ~0.3 GB slack per worker
        w = max(1, min(pcores, budget if budget > 0 else 1))
    return max(1, w)

# ---- shared-memory worker plumbing ----
def _init_worker(specs, meta, pool_codes, start_si, dist_km):
    shms, arrs = {}, {}
    for k, (name, dtype, shape) in specs.items():
        shm = shared_memory.SharedMemory(name=name)
        shms[k] = shm
        arrs[k] = np.ndarray(shape, dtype=np.dtype(dtype), buffer=shm.buf)
    _G["ds"] = {"codes": arrs["codes"], "lat": arrs["lat"], "lon": arrs["lon"],
                "t_ns": arrs["t_ns"], "uslot_ns": arrs["uslot_ns"], "starts": arrs["starts"],
                "n_vessels": meta["n_vessels"], "sim_start_ns": meta["sim_start_ns"]}
    _G["pool"] = np.sort(np.asarray(pool_codes, dtype=np.int64))
    _G["start_si"] = start_si
    _G["dist_km"] = dist_km
    _G["_shms"] = shms

def _run_one(args):
    run_index, base_seed = args
    seed = base_seed + run_index
    ds = _G["ds"]
    rng = np.random.default_rng(seed)
    victim = int(rng.choice(_G["pool"]))
    t0 = time.time()
    n_infected, metrics = E.run_core(ds, {victim}, _G["start_si"], _G["dist_km"])
    wall = time.time() - t0
    row = {"run_index": run_index, "seed": seed, "first_victim_code": victim,
           "pool_size": int(len(_G["pool"])), "n_patient_zeros": 1,
           "n_infected": n_infected, "wall_s": round(wall, 3)}
    for t in TARGETS:
        mv = metrics[t]
        if mv is None:
            row[f"{t}__time_h"] = "NOT_REACHED"; row[f"{t}__hops"] = ""; row[f"{t}__collateral"] = ""
        else:
            btime, hops, coll = mv
            row[f"{t}__time_h"] = round((btime - ds["sim_start_ns"]) / 1e9 / 3600.0, 2)
            row[f"{t}__hops"] = hops; row[f"{t}__collateral"] = coll
    return row

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--port", required=True, choices=list(E.SEEDING_PORTS))
    ap.add_argument("--rate", required=True, help="rate label for CSV, e.g. 1")
    ap.add_argument("--runs", type=int, default=20)
    ap.add_argument("--base-seed", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--distance", type=float, default=E.DIST_KM)
    ap.add_argument("--out-csv", required=True)
    a = ap.parse_args()

    cores, pcores, mem_gb = detect_resources()
    ds = E.load_dataset(a.data)
    plat, plon = E.SEEDING_PORTS[a.port]
    pool, start_si = E.candidate_set(ds, plat, plon, a.distance)
    if start_si is None or not pool:
        raise SystemExit(f"No candidate vessel near {a.port} in window; cannot seed.")
    dataset_bytes = sum(ds[k].nbytes for k in ["codes", "lat", "lon", "t_ns"])
    workers = choose_workers(pcores, mem_gb, dataset_bytes, a.workers)
    print(f"[resources] logical_cores={cores} perf_cores={pcores} mem_gb={mem_gb} "
          f"dataset={dataset_bytes/1e9:.2f}GB (shared) -> workers={workers}")
    print(f"[seeding] port={a.port} pool(candidate vessels near port, first slot)={len(pool)} "
          f"start_slot_index={start_si} engine={E.engine_hash()} range={a.distance}km")

    # shared memory for the big arrays
    specs, shms = {}, []
    for k in ["codes", "lat", "lon", "t_ns", "uslot_ns", "starts"]:
        arr = np.ascontiguousarray(ds[k])
        shm = shared_memory.SharedMemory(create=True, size=max(arr.nbytes, 1))
        shms.append(shm)
        np.ndarray(arr.shape, dtype=arr.dtype, buffer=shm.buf)[:] = arr
        specs[k] = (shm.name, arr.dtype.str, arr.shape)
    meta = {"n_vessels": ds["n_vessels"], "sim_start_ns": ds["sim_start_ns"]}
    pool_codes = list(pool)

    # resumability
    os.makedirs(os.path.dirname(os.path.abspath(a.out_csv)), exist_ok=True)
    fields = (["port", "rate", "run_index", "seed", "first_victim_id", "pool_size",
               "n_patient_zeros", "n_infected", "wall_s", "engine_hash", "finished_utc"]
              + [f"{t}__{s}" for t in TARGETS for s in ("time_h", "hops", "collateral")])
    done = set()
    if os.path.exists(a.out_csv):
        with open(a.out_csv) as f:
            for r in csv.DictReader(f):
                if r.get("port") == a.port and str(r.get("rate")) == str(a.rate):
                    done.add(int(r["run_index"]))
    new = os.path.exists(a.out_csv) is False or os.path.getsize(a.out_csv) == 0
    fh = open(a.out_csv, "a", newline="")
    w = csv.DictWriter(fh, fieldnames=fields)
    if new:
        w.writeheader(); fh.flush()
    todo = [i for i in range(a.runs) if i not in done]
    print(f"[plan] {len(todo)} runs to do (skipping {len(done)} already logged)")
    ehash = E.engine_hash()

    try:
        with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker,
                                 initargs=(specs, meta, pool_codes, start_si, a.distance)) as ex:
            futs = {ex.submit(_run_one, (i, a.base_seed)): i for i in todo}
            for k, fut in enumerate(as_completed(futs), 1):
                row = fut.result()
                row["first_victim_id"] = str(ds["uniques"][row.pop("first_victim_code")])
                row["port"] = a.port; row["rate"] = a.rate
                row["engine_hash"] = ehash; row["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
                w.writerow({f: row.get(f, "") for f in fields}); fh.flush()
                print(f"[done {k}/{len(todo)}] run={row['run_index']} victim={row['first_victim_id']} "
                      f"infected={row['n_infected']} wall={row['wall_s']}s")
    finally:
        fh.close()
        for shm in shms:
            shm.close(); shm.unlink()
    print("[complete] CSV:", a.out_csv)

if __name__ == "__main__":
    main()
