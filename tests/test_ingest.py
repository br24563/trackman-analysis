import pandas as pd
import pytest

from trackman import ingest


def test_doubleheader_gets_two_game_ids(make_pitches, write_csv, config):
    game1 = make_pitches({}, {}, {})
    game2 = make_pitches({}, {})  # PitchNo restarts at 1 on the same date
    raw = write_csv(pd.concat([game1, game2]))
    df, _ = ingest.load_raw(raw, config)
    assert df["game_id"].nunique() == 2
    assert df["pitch_key"].is_unique


def test_game_id_uses_date_and_teams(make_pitches, write_csv, config):
    df, _ = ingest.load_raw(write_csv(make_pitches({})), config)
    assert df.loc[0, "game_id"] == "2023-02-09_T_A-T_B_g1"


def test_same_file_twice_is_deduplicated(make_pitches, write_csv, config):
    game = make_pitches({}, {}, {})
    write_csv(game, "a.csv")
    raw = write_csv(game, "b.csv")
    df, report = ingest.load_raw(raw, config)
    assert len(df) == 3
    assert report.duplicates_dropped == 3


def test_pitch_uid_used_when_present(make_pitches, write_csv, config):
    game = make_pitches({"PitchUID": "abc"}, {"PitchUID": "def"})
    df, _ = ingest.load_raw(write_csv(game), config)
    assert set(df["pitch_key"]) == {"abc", "def"}


def test_bad_dates_dropped_and_counted(make_pitches, write_csv, config):
    raw = write_csv(make_pitches({}, {"Date": "1/4/1900"}, {"Date": "not a date"}))
    df, report = ingest.load_raw(raw, config)
    assert len(df) == 1
    assert report.bad_dates_dropped == 2


def test_undefined_becomes_blank(make_pitches, write_csv, config):
    raw = write_csv(make_pitches({"BatterSide": "Undefined"}))
    df, _ = ingest.load_raw(raw, config)
    assert pd.isna(df.loc[0, "BatterSide"])


def test_row_number_column_dropped_and_aliases_applied(make_pitches, write_csv, config):
    game = make_pitches({}).rename(columns={"PitchCall": "Pitch Call"})
    game.insert(0, "", [1])  # R-style row number column
    raw = write_csv(game)
    config["column_aliases"] = {"Pitch Call": "PitchCall"}
    df, _ = ingest.load_raw(raw, config)
    assert "PitchCall" in df.columns
    assert not any(c.startswith("Unnamed") for c in df.columns)


def test_missing_required_column_is_an_error(make_pitches, write_csv, config):
    raw = write_csv(make_pitches({}).drop(columns=["PitchCall"]))
    with pytest.raises(ValueError, match="PitchCall"):
        ingest.load_raw(raw, config)


def test_names_from_roster_then_id(make_pitches, tmp_path):
    df = make_pitches({"PitcherId": 1, "BatterId": 2})
    roster = tmp_path / "roster.csv"
    pd.DataFrame({"Id": [1], "Name": ["Smith, Sam"]}).to_csv(roster, index=False)
    out = ingest.add_names(df, roster)
    assert out.loc[0, "pitcher_name"] == "Smith, Sam"
    assert out.loc[0, "batter_name"] == "2"  # not in roster: falls back to the ID


def test_build_table_refuses_to_write_when_checks_fail(make_pitches, write_csv, tmp_path, config):
    # Five right-handed hitters hit by pitches on the first-base side: impossible.
    raw = write_csv(make_pitches(*[{"PitchCall": "HitByPitch", "PlateLocSide": -2.0}] * 5))
    out = tmp_path / "pitches.parquet"
    with pytest.raises(ingest.ChecksFailed):
        ingest.build_table(config, raw, out)
    assert not out.exists()
