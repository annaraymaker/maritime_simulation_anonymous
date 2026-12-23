# Optimized Rerun (Major Revision)

This folder contains the optimized reimplementation of the worm-propagation
simulation and the expanded evaluation added for the major revision. The
original pipeline in the repository root is unchanged; everything here is
additive.

The modeling assumptions are identical to the original: a time-slotted SIR
model over a ship-to-ship contact network, 10-minute slots, one infection hop
per slot, an RF infection range of 185.2 km (100 nmi), a 200 km chokepoint
breach radius, the same eight chokepoints, and the same six seeding ports. What
changed is the implementation (streaming and array-based rather than a
per-slot Dask reload with a per-core worker graph), which lets a single
starting-port simulation finish in about a minute on a laptop instead of hours
on a large server.

## Data is not included

The primary AIS feed used in the paper is licensed and cannot be
redistributed, so neither it nor any dataset derived from it is in this
repository. The scripts rebuild every intermediate dataset from the raw
inputs. The two open feeds used for the reproducibility check are public:

- NOAA / MarineCadastre daily AIS, https://marinecadastre.gov
- Danish Maritime Authority open AIS archive, https://aisdata.ais.dk

`download_dma.py` fetches the Danish feed for the study window. NOAA daily
files are downloaded the same way from MarineCadastre.

## Install

```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```

Python 3.10+ is required. The engine is single-process and uses no cluster.

## Scripts

Core engine and data preparation:

- `engine.py` — the optimized SIR contact-network engine. Loads a cleaned
  per-rate dataset, seeds patient zeros near a port, and records per-chokepoint
  time-to-infection, the degrees-of-separation path length, and collateral
  count. Supports a replicate seeding mode (all candidate vessels) and a
  single-first-victim mode.
- `prep_data.py` — builds the cleaned, sampled per-rate datasets from the raw
  AIS archive, reproducing the original sampling method and seed.
- `glitch_filter.py` — the repository's GPS-teleport filter (200 km/h
  threshold), used unchanged.

Experiments and analysis:

- `final_rates.py` — one realization per infection rate (1, 2.5, 5, 7.5, 10%)
  across all six ports.
- `full_sweep.py` — vulnerable-sample-variation experiment: 20 independent
  vulnerable-vessel samples per rate, all ports, all rates.
- `firstvictim_sweep.py` — first-victim-variation experiment: 20 random first
  infected vessels per port per rate, holding the sample fixed.
- `run_reruns.py` — the single-rate first-victim harness used during
  development.
- `sample_sweep.py` — helper for the sample-variation sweep.
- `aggregate.py` — medians, interquartile ranges, and fraction reaching, with a
  box plot.
- `compare_table2.py` — compares results against the paper's published table.
- `replicate_check.py`, `closest_approach.py` — validation checks.
- `noaa_compare.py`, `dma_compare.py` — open-data reproducibility against the
  NOAA and Danish feeds. `download_dma.py` downloads the Danish data.

## Experiments

Two separate experiments, each repeated 20 times per starting port, support the
revised statistics. One randomizes the first infected vessel; the other
randomizes the sample of vulnerable vessels. Both report medians, interquartile
ranges, and the fraction of runs reaching each chokepoint, at the five infection
rates.

The open-data reproducibility check runs the same pipeline on an independently
collected public feed, restricted to a region where both feeds have coverage
and to the vessels both feeds recorded, and compares which vessels are infected,
when, and via which first hop. It is a regional consistency check, not a
chokepoint replication: terrestrial AIS does not observe ocean-crossing reach.

Two notes specific to the Danish run, both recorded in `dma_compare.py`:

1. The engine defines no seeding port in Danish waters, so the Port of
   Copenhagen (inside the box) is used as the patient-zero reference point.
2. The Danish feed logs far more positions per vessel than the satellite feed,
   so both feeds are thinned to one position per vessel per 10-minute slot
   before simulating. The model already advances one hop per slot, so this is
   its natural input, and it removes the sampling-cadence difference between the
   feeds as a confound. No modeling parameter is changed.

## Result files

In `results/`:

- `full_sweep/full_sweep_distribution.csv` — per (rate, port, chokepoint):
  number of runs reaching, min, median, and max time, and the published value.
- `full_sweep/raw_by_seed.csv` — one row per simulation run (per sample seed),
  with time, hops, collateral, and reached flag; the source for interquartile
  ranges.
- `appendix_firstvictim_by_rate.csv` — first-victim robustness: distinct victims
  drawn, and the min, median, max, and spread of reach time across them.
- `FINAL_results_by_rate.csv`, `FINAL_results_1pct.csv` — single-realization
  summaries per rate.
- `agg/` — aggregate comparisons against the published table, a closest-approach
  analysis, and a box plot.
- `sweep/sample_sweep_vs_table2.csv` — an earlier single-rate sweep comparison.
- `noaa_compare/summary.json`, `dma_compare/summary.json` — open-data
  comparison: fleet overlap, infected-set agreement, infection-time agreement
  (median, mean, correlation), first-hop overlap, cumulative infected, and raw
  per-vessel sampling cadence for each feed.

`tables/` holds the LaTeX source for the revised result tables, and
`figures/infection_rates.pdf` is the time-to-infection figure.

## Reproducing

With the cleaned per-rate datasets built by `prep_data.py` from the raw archive:

```bash
# one simulation
python engine.py --data <rate>pct.parquet --port Jebel_Ali --breach-mode any_time

# all five rates, one realization each, all ports
python final_rates.py --zip <path-to-raw-archive> --out-dir results

# the two 20-repeat experiments
python full_sweep.py --zip <path-to-raw-archive> --out-dir results/full_sweep --n-seeds 20
python firstvictim_sweep.py --data-dir data/rates --out-dir results --runs 20

# aggregate into tables
python aggregate.py
python compare_table2.py --in-csv results/reruns.csv

# open-data reproducibility
python download_dma.py
python dma_compare.py --zip <path-to-raw-archive> --dma-dir "<DMA box dir>"
python noaa_compare.py --zip <path-to-raw-archive> --noaa-dir "<NOAA box dir>"
```
