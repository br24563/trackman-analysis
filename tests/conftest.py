from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from trackman.config import ROOT, load_config

SAMPLE_CSV = ROOT / "data" / "raw" / "mendeley_scrimmages" / "Track_Combo.csv"

# One ordinary pitch: a right-hander's called strike to a right-handed hitter.
DEFAULT_PITCH = {
    "PitchNo": 1, "Date": "2/9/2023", "PitcherId": 1, "PitcherThrows": "Right",
    "PitcherTeam": "T_A", "BatterId": 2, "BatterSide": "Right", "BatterTeam": "T_B",
    "Balls": 0, "Strikes": 0, "PitchCall": "StrikeCalled",
    "TaggedPitchType": "Fastball", "AutoPitchType": "Four-Seam",
    "TaggedHitType": np.nan, "AutoHitType": np.nan,
    "RelSpeed": 88.0, "RelSide": 1.5, "RelHeight": 5.8,
    "HorzBreak": 10.0, "InducedVertBreak": 15.0,
    "PlateLocSide": 0.0, "PlateLocHeight": 2.5,
    "ExitSpeed": np.nan, "Angle": np.nan, "Direction": np.nan,
    "Bearing": np.nan, "Distance": np.nan,
}


@pytest.fixture
def config():
    return load_config()


@pytest.fixture
def make_pitches():
    """Build a pitch table from a list of overrides of DEFAULT_PITCH."""
    def make(*overrides: dict) -> pd.DataFrame:
        rows = [{**DEFAULT_PITCH, "PitchNo": i + 1, **o} for i, o in enumerate(overrides)]
        return pd.DataFrame(rows)
    return make


@pytest.fixture
def write_csv(tmp_path):
    """Write a pitch table to tmp_path/raw/<name> and return the raw folder."""
    raw = tmp_path / "raw"
    raw.mkdir(exist_ok=True)

    def write(df: pd.DataFrame, name: str = "game.csv") -> Path:
        df.to_csv(raw / name, index=False)
        return raw
    return write


@pytest.fixture(scope="session")
def sample_table():
    """The Mendeley sample, fully derived. Skipped if the file isn't downloaded."""
    if not SAMPLE_CSV.exists():
        pytest.skip("Mendeley sample not in data/raw/mendeley_scrimmages/")
    from trackman import derive, ingest
    config = load_config()
    df, report = ingest.load_raw(SAMPLE_CSV.parent, config)
    return derive.add_all(df, config), report
