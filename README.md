# Trackman Analysis

Turns Trackman CSV exports into pitching, hitting and spray chart views for player development.
The design is in [docs/FRAMEWORK.md](docs/FRAMEWORK.md).

## Setup

Python 3.11 or newer.

```
pip install -e .[dev]
```

## Build the pitch table

Put Trackman CSVs anywhere under `data/raw/`, then run:

```
python -m trackman.ingest
```

This writes `data/pitches.parquet` (one row per pitch, with derived columns) and prints the direction checks.
If a check fails, nothing is written: the export probably counts a left/right column the other way, so look at `conventions` in `config.yaml`.

Thresholds such as the strike zone, hard-hit speed and pull angle are in `config.yaml`.

## Tests

```
python -m pytest
```

Tests that use real data need the Mendeley sample (doi:10.17632/xfnz6mkdzm.3, CC BY 4.0) unzipped into `data/raw/mendeley_scrimmages/`. Without it they are skipped.
