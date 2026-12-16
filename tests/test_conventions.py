"""The direction checks pass on real data and catch a mirrored export.

Uses the Mendeley sample; skipped if it isn't downloaded.
"""
import pytest

from trackman import checks, derive
from trackman.config import load_config


def results_by_name(df):
    return {r.name: r.status for r in checks.run_all(df)}


def test_all_checks_pass_on_sample(sample_table):
    df, _ = sample_table
    results = checks.run_all(df)
    assert [r.status for r in results] == ["pass"] * len(results), checks.format_report(results)


def test_sample_loads_as_expected(sample_table):
    df, report = sample_table
    assert report.rows_read == 3344
    assert report.bad_dates_dropped == 5      # rows dated 1/4/1900
    assert len(df) == 3339
    assert df["game_id"].nunique() == 21      # the dataset description says 21 games
    assert df["pitch_key"].is_unique


@pytest.mark.parametrize("column, should_fail", [
    ("PlateLocSide", ["Hit-by-pitch side matches the batter's side",
                      "Plate location matches the pitch trajectory"]),
    ("RelSide", ["Release side matches pitcher hand"]),
    ("HorzBreak", ["Fastballs break to the arm side"]),
    ("Direction", ["Ground balls are mostly pulled",
                   "Landing direction agrees with launch direction"]),
    ("Bearing", ["Landing direction agrees with launch direction"]),
])
def test_a_flipped_setting_is_caught(sample_table, column, should_fail):
    """Simulate an export that counts `column` the other way from config.yaml."""
    df, _ = sample_table
    config = load_config()
    flipped = "first_base" if config["conventions"][column] == "third_base" else "third_base"
    config["conventions"][column] = flipped
    status = results_by_name(derive.add_all(df, config))
    for name in should_fail:
        assert status[name] == "fail", f"{name} did not catch a flipped {column}"
    others = [n for n in status if n not in should_fail]
    assert all(status[n] == "pass" for n in others)


def test_checks_skip_when_data_is_thin(make_pitches, config):
    df = derive.add_all(make_pitches({}, {}), config)
    assert {r.status for r in checks.run_all(df)} == {"skip"}
