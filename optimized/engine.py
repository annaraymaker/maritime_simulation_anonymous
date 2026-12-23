#!/usr/bin/env python3
"""
engine.py -- streaming, array-based reimplementation of the maritime worm SIR
simulation (replacement for simulation_utils.build_contact_network).

WHY a rewrite (semantics unchanged, mechanics changed):
  * original re-filters the entire persisted Dask dataframe once per 10-min slot
    (~8,900 passes over 62 days) -> dominant runtime;
  * original ships a growing NetworkX graph to one joblib worker per core each
    slot -> RAM scales with cores (the reason 768 GB was needed);
  * here the data is sorted by time-slot ONCE and walked as numpy slices; state
    is plain arrays. No Dask, no joblib. One run = one process.

SEMANTICS PRESERVED (validated against the original code, see validate.py):
  * 10-minute slots; one infection hop per slot (infectors = infected as of the
    start of the slot);
  * a susceptible vessel within the RF range of an infected vessel is infected;
  * RF range threshold = 185.2 km (100 nmi), applied in run_core() at the
    BallTree query:  idx = tree.query_radius(coords, r = DIST_KM / EARTH_KM)
    (see the line tagged  # RANGE-THRESHOLD  below);
  * a chokepoint is breached when a vessel is within 200 km of it IN THE SLOT in
    which that vessel becomes infected (matches the original's breach check,
    which only tests newly-infected vessels at their position that slot);
  * metrics: time_to_infection_hours, degrees_of_separation_hops, collateral.

DIFFERENCE FROM THE REPO (intentional, see report):
  * degrees_of_separation_hops is computed correctly here. The original repo
    loses per-vessel infector links (joblib loky workers mutate throwaway graph
    copies), so it reports hops == 1 with "broken path" warnings. Paper Table
    II/III hop numbers should be re-checked against this.

Patient-zero / first-victim definition (candidate set):
  CANDIDATE SET = the set of vessels whose first recorded position within the
  FIRST time slot (scanning slots chronologically from 2024-12-01 UTC) that
  contains any vessel within DIST_KM of the seed port, lies within DIST_KM of
  the port. This is exactly the set the original's select_initial_infected
  would seed.
    * replicate mode : all vessels in the candidate set are patient zeros
                       (matches the original code).
    * firstvictim mode: ONE vessel chosen uniformly at random from the
                       candidate set, using numpy default_rng(seed). The harness
                       passes seed = base_seed + run_index.
"""
import argparse, json, hashlib, time, os
import numpy as np
import pandas as pd
from sklearn.neighbors import BallTree

# ---- fixed configuration (identical to simulate.py / simulation_utils.py) ----
TARGET_LOCATIONS = {
    "Panama_Canal": {"lat": 9.12, "lon": -79.73}, "Cape_of_Good_Hope": {"lat": -34.35, "lon": 18.42},
    "Gibraltar": {"lat": 35.96, "lon": -5.55}, "Bosporus": {"lat": 41.03, "lon": 29.00},
    "Suez_Canal": {"lat": 30.56, "lon": 32.34}, "Strait_of_Hormuz": {"lat": 26.65, "lon": 56.52},
    "Bab_el_Mandeb": {"lat": 12.75, "lon": 43.31}, "Strait_of_Malacca": {"lat": 2.27, "lon": 101.76},
}
SEEDING_PORTS = {
    "Jebel_Ali": (25.000, 55.080), "Los_Angeles": (33.741, -118.272), "Rotterdam": (51.924, 4.478),
    "Shanghai": (31.230, 121.474), "Singapore": (1.352, 103.820), "Mundra": (22.970, 69.667),
    "Port_of_Durban": (-29.859, 31.022),
}
EARTH_KM = 6371.0
TARGET_RADIUS_KM = 200.0          # chokepoint breach radius (simulation_utils TARGET_PROXIMITY_RADIUS_KM)
DIST_KM = 185.2                   # RF infection range, 100 nmi (simulate.py DEFAULT_INFECTION_DISTANCE_KM)
SLOT = "10min"
FIXED_START = pd.Timestamp("2024-12-01 00:00:00", tz="UTC")
ADV = -2                          # sentinel infector = external adversary
UNKNOWN = -1


def engine_hash():
    with open(os.path.abspath(__file__), "rb") as f:
        return "sha256:" + hashlib.sha256(f.read()).hexdigest()[:16]


def haversine_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, [np.asarray(lat1, float), np.asarray(lon1, float),
                                              np.asarray(lat2, float), np.asarray(lon2, float)])
    dlat, dlon = lat2 - lat1, lon2 - lon1
    a = np.sin(dlat/2)**2 + np.cos(lat1)*np.cos(lat2)*np.sin(dlon/2)**2
    return EARTH_KM * 2 * np.arcsin(np.sqrt(a))


def load_dataset(path):
    """Load cleaned per-rate data (parquet or pickle) and return numpy arrays
    pre-sorted by time slot, plus slot boundaries. Memory-light vs the original."""
    if path.endswith(".parquet"):
        df = pd.read_parquet(path, columns=["mmsi", "latitude", "longitude", "position_updated_at"])
    else:
        df = pd.read_pickle(path)[["mmsi", "latitude", "longitude", "position_updated_at"]]
    df["mmsi"] = df["mmsi"].astype(str)
    t = pd.to_datetime(df["position_updated_at"], utc=True)
    codes, uniques = pd.factorize(df["mmsi"], sort=False)      # vessel -> int code
    # numpy-level ns conversion (robust across pandas 2.x/3.x)
    t_ns_all = t.dt.tz_convert("UTC").dt.tz_localize(None).to_numpy().astype("datetime64[ns]").view("int64")
    SLOT_NS = 600 * 1_000_000_000
    slot_ns = (t_ns_all // SLOT_NS) * SLOT_NS
    order = np.argsort(slot_ns, kind="stable")                  # sort ONCE by slot
    codes = codes[order].astype(np.int32)
    lat = df["latitude"].to_numpy(float)[order]
    lon = df["longitude"].to_numpy(float)[order]
    t_ns = t_ns_all[order]
    slot_ns = slot_ns[order]
    uslot, starts = np.unique(slot_ns, return_index=True)       # slot boundaries
    starts = np.append(starts, len(slot_ns))
    return {"codes": codes, "lat": lat, "lon": lon, "t_ns": t_ns,
            "uniques": np.asarray(uniques), "n_vessels": len(uniques),
            "uslot_ns": uslot, "starts": starts, "sim_start_ns": int(t_ns.min())}


def ds_from_arrays(mmsi, lat, lon, t_ns):
    """Build the engine dataset dict directly from in-memory arrays (same shape
    load_dataset returns), avoiding a parquet round-trip."""
    mmsi = np.asarray(mmsi).astype(str)
    codes, uniques = pd.factorize(mmsi, sort=False)
    SLOT_NS = 600 * 1_000_000_000
    t_ns = np.asarray(t_ns, dtype="int64")
    slot_ns = (t_ns // SLOT_NS) * SLOT_NS
    order = np.argsort(slot_ns, kind="stable")
    codes = codes[order].astype(np.int32)
    lat = np.asarray(lat, float)[order]; lon = np.asarray(lon, float)[order]
    t_ns = t_ns[order]; slot_ns = slot_ns[order]
    uslot, starts = np.unique(slot_ns, return_index=True)
    starts = np.append(starts, len(slot_ns))
    return {"codes": codes, "lat": lat, "lon": lon, "t_ns": t_ns,
            "uniques": np.asarray(uniques), "n_vessels": len(uniques),
            "uslot_ns": uslot, "starts": starts, "sim_start_ns": int(t_ns.min()) if len(t_ns) else 0}


def candidate_set(ds, port_lat, port_lon, dist_km):
    """Vessels within dist_km of the port in the first qualifying slot."""
    start_ns = FIXED_START.value
    for si in range(len(ds["uslot_ns"])):
        if ds["uslot_ns"][si] < start_ns:
            continue
        a, b = ds["starts"][si], ds["starts"][si + 1]
        c = ds["codes"][a:b]
        # first lat/lon per vessel within this slot (arrays are time-ordered within slot)
        seen = {}
        for k in range(a, b):
            code = ds["codes"][k]
            if code not in seen:
                seen[code] = (ds["lat"][k], ds["lon"][k])
        codes_u = np.fromiter(seen.keys(), dtype=np.int32)
        lats = np.fromiter((v[0] for v in seen.values()), dtype=float)
        lons = np.fromiter((v[1] for v in seen.values()), dtype=float)
        d = haversine_km(lats, lons, port_lat, port_lon)
        near = codes_u[d <= dist_km]
        if len(near) > 0:
            return set(near.tolist()), si
    return set(), None


def run_core(ds, patient_zero_codes, start_si, dist_km, return_state=False,
             breach_mode="infection_slot"):
    """One simulation run. Returns (n_infected, metrics) where metrics[target] =
    (breach_t_ns, hops, collateral) or None. With return_state=True also returns
    the final infected boolean mask (per vessel code) as a third element.

    breach_mode:
      "infection_slot" (repo's shipped rule): a chokepoint is reached only if a
          vessel is within 200 km in the SLOT it becomes infected.
      "any_time" (corrected rule, matches the paper's prose and likely Table II):
          reached the first slot ANY infected vessel is within 200 km."""
    n = ds["n_vessels"]
    state = np.zeros(n, dtype=bool)          # infected?
    infector = np.full(n, UNKNOWN, dtype=np.int32)
    infection_rad = dist_km / EARTH_KM
    for pz in patient_zero_codes:
        state[pz] = True
        infector[pz] = ADV
    remaining = dict(TARGET_LOCATIONS)
    metrics = {k: None for k in TARGET_LOCATIONS}
    tgt_lat = {k: v["lat"] for k, v in TARGET_LOCATIONS.items()}
    tgt_lon = {k: v["lon"] for k, v in TARGET_LOCATIONS.items()}
    n_infected = int(state.sum())

    for si in range(start_si, len(ds["uslot_ns"])):
        if not remaining:
            break
        a, b = ds["starts"][si], ds["starts"][si + 1]
        codes = ds["codes"][a:b]
        lat = ds["lat"][a:b]; lon = ds["lon"][a:b]; tns = ds["t_ns"][a:b]
        m = len(codes)
        if m == 0:
            continue
        coords = np.deg2rad(np.column_stack((lat, lon)))
        tree = BallTree(coords, metric="haversine")
        idx = tree.query_radius(coords, r=infection_rad)        # RANGE-THRESHOLD (185.2 km)

        infected_start = state.copy()        # snapshot: one hop per slot
        newly = {}                           # code -> (infector_code, infect_t_ns)
        breaches = []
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
                if breach_mode == "infection_slot":
                    for tname in list(remaining):
                        if haversine_km(tgt_lat[tname], tgt_lon[tname], lat[j], lon[j]) < TARGET_RADIUS_KM:
                            breaches.append((cj, tname, int(tns[j])))
        for cj, (ci, ct) in newly.items():
            state[cj] = True
            infector[cj] = ci
        n_infected += len(newly)

        def _hops(b):
            path = [b]; cur = b
            while True:
                nxt = int(infector[cur])
                if nxt == ADV:
                    path.append(ADV); break
                if nxt == UNKNOWN:
                    break
                path.append(nxt); cur = nxt
            return len(path)

        if breach_mode == "any_time":
            # any infected vessel present in this slot within 200 km of a target
            inf_here = state[codes]
            if inf_here.any():
                ilat, ilon, itns, icode = lat[inf_here], lon[inf_here], tns[inf_here], codes[inf_here]
                for tname in list(remaining):
                    d = haversine_km(tgt_lat[tname], tgt_lon[tname], ilat, ilon)
                    k = int(np.argmin(d))
                    if d[k] < TARGET_RADIUS_KM:
                        metrics[tname] = (int(itns[k]), _hops(int(icode[k])), n_infected)
                        del remaining[tname]
        else:
            for cj, tname, btime in breaches:
                if tname not in remaining:
                    continue
                metrics[tname] = (btime, _hops(cj), n_infected)
                del remaining[tname]
    if return_state:
        return n_infected, metrics, state
    return n_infected, metrics


def run(data_path, port, mode, seed, dist_km=DIST_KM, breach_mode="infection_slot"):
    plat, plon = SEEDING_PORTS[port]
    ds = load_dataset(data_path)
    pool, start_si = candidate_set(ds, plat, plon, dist_km)
    victim = None
    if start_si is None:
        return {"error": "no candidate vessel near port in window", "pool_size": 0}
    if mode == "replicate":
        pz = set(pool)
    else:  # firstvictim
        rng = np.random.default_rng(seed)
        chosen = int(rng.choice(np.sort(np.fromiter(pool, dtype=np.int64))))
        pz = {chosen}
        victim = str(ds["uniques"][chosen])
    n_infected, metrics = run_core(ds, pz, start_si, dist_km, breach_mode=breach_mode)
    out = {"mode": mode, "seed": seed, "first_victim": victim, "pool_size": len(pool),
           "breach_mode": breach_mode,
           "n_patient_zeros": len(pz), "n_infected": n_infected,
           "dist_km": dist_km, "sim_start_ns": ds["sim_start_ns"], "targets": {}}
    for t, mv in metrics.items():
        if mv is None:
            out["targets"][t] = {"reached": False}
        else:
            btime, hops, coll = mv
            hrs = (btime - ds["sim_start_ns"]) / 1e9 / 3600.0
            out["targets"][t] = {"reached": True, "time_to_infection_hours": round(hrs, 2),
                                 "degrees_of_separation_hops": hops, "collateral_damage": coll,
                                 "first_victim": victim}
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--port", default="Jebel_Ali", choices=list(SEEDING_PORTS))
    ap.add_argument("--mode", default="replicate", choices=["replicate", "firstvictim"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--distance", type=float, default=DIST_KM)
    ap.add_argument("--breach-mode", default="infection_slot",
                    choices=["infection_slot", "any_time"])
    a = ap.parse_args()
    t0 = time.time()
    res = run(a.data, a.port, a.mode, a.seed, a.distance, a.breach_mode)
    res["_engine_hash"] = engine_hash()
    res["_wall_s"] = round(time.time() - t0, 3)
    print(json.dumps(res, indent=2, default=str))
