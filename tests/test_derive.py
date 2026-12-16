import numpy as np
import pandas as pd
import pytest

from trackman import derive


@pytest.fixture
def run(config):
    return lambda df: derive.add_all(df, config)


@pytest.mark.parametrize("call, swing, whiff, contact, csw", [
    ("StrikeSwinging", True, True, False, True),
    ("StrikeCalled", False, False, False, True),
    ("FoulBall", True, False, True, False),
    ("FoulBallNotFieldable", True, False, True, False),
    ("InPlay", True, False, True, False),
    ("BallCalled", False, False, False, False),
    ("BallinDirt", False, False, False, False),
    ("HitByPitch", False, False, False, False),
])
def test_pitch_outcome_flags(run, make_pitches, call, swing, whiff, contact, csw):
    row = run(make_pitches({"PitchCall": call})).iloc[0]
    assert (row.is_swing, row.is_whiff, row.is_contact, row.is_csw) == (swing, whiff, contact, csw)


def test_zone_and_chase(run, make_pitches):
    df = run(make_pitches(
        {"PlateLocSide": 0.5, "PlateLocHeight": 2.5, "PitchCall": "StrikeSwinging"},  # in zone
        {"PlateLocSide": 1.2, "PlateLocHeight": 2.5, "PitchCall": "StrikeSwinging"},  # chase
        {"PlateLocSide": 0.0, "PlateLocHeight": 0.8, "PitchCall": "BallCalled"},      # low take
        {"PlateLocSide": np.nan, "PlateLocHeight": np.nan},                           # untracked
    ))
    assert df["in_zone"].tolist()[:3] == [True, False, False]
    assert df["is_chase"].tolist()[:3] == [False, True, False]
    assert pd.isna(df.loc[3, "in_zone"]) and pd.isna(df.loc[3, "is_chase"])


def test_plate_x_is_catchers_view(run, make_pitches):
    # Config: PlateLocSide positive = third-base side, so +1 ft becomes -1 ft (catcher's left).
    assert run(make_pitches({"PlateLocSide": 1.0})).loc[0, "plate_x"] == -1.0


@pytest.mark.parametrize("balls, strikes, state", [(0, 0, "even"), (0, 2, "ahead"), (3, 1, "behind"), (3, 2, "behind")])
def test_count_state(run, make_pitches, balls, strikes, state):
    row = run(make_pitches({"Balls": balls, "Strikes": strikes})).iloc[0]
    assert row["count"] == f"{balls}-{strikes}"
    assert row.count_state == state


def test_pitch_type_tag_then_auto(run, make_pitches):
    df = run(make_pitches(
        {"TaggedPitchType": "ChangeUp", "AutoPitchType": "Changeup"},
        {"TaggedPitchType": np.nan, "AutoPitchType": "Slider"},
        {"TaggedPitchType": "Fastball", "AutoPitchType": "Sinker"},
        {"TaggedPitchType": "Other", "AutoPitchType": "Curveball"},
    ))
    assert df["pitch_type"].tolist() == ["Changeup", "Slider", "Fastball", "Curveball"]
    assert df["pitch_type_detail"].tolist() == ["Changeup", "Slider", "Sinker", "Curveball"]
    assert df["pitch_group"].tolist() == ["Offspeed", "Breaking", "Fastball", "Breaking"]


def test_arm_side_break_for_both_hands(run, make_pitches):
    # Config: HorzBreak positive = third-base side = a right-hander's arm side.
    df = run(make_pitches(
        {"PitcherThrows": "Right", "HorzBreak": 10.0},
        {"PitcherThrows": "Left", "HorzBreak": -10.0},
        {"PitcherThrows": "Right", "HorzBreak": -6.0},  # right-hander's slider
    ))
    assert df["hb_armside"].tolist() == [10.0, 10.0, -6.0]


def test_velo_band(run, make_pitches):
    df = run(make_pitches({"RelSpeed": 79.9}, {"RelSpeed": 80.0}, {"RelSpeed": 92.0}))
    assert df["velo_band"].astype(str).tolist() == ["<80", "80-85", "90+"]


def test_batted_ball_stats_ignore_fouls_and_bunts(run, make_pitches):
    df = run(make_pitches(
        {"PitchCall": "InPlay", "TaggedHitType": "LineDrive", "ExitSpeed": 98.0, "Angle": 15.0},
        {"PitchCall": "FoulBall", "ExitSpeed": 101.0, "Angle": 40.0},
        {"PitchCall": "InPlay", "TaggedHitType": "Bunt", "ExitSpeed": 40.0, "Angle": -20.0},
    ))
    assert df["is_batted_ball"].tolist() == [True, False, False]
    assert df.loc[0, "is_hard_hit"] and df.loc[0, "is_sweet_spot"]
    assert df["exit_velo"].isna().tolist() == [False, True, True]
    assert pd.isna(df.loc[1, "is_hard_hit"])


def test_low_confidence_pitch_excluded_but_low_confidence_hit_kept(run, make_pitches):
    df = run(make_pitches(
        {"PitchLocationConfidence": "Low", "PitchCall": "InPlay", "TaggedHitType": "GroundBall",
         "ExitSpeed": 70.0, "Angle": -20.0, "HitLaunchConfidence": "Low"},
    ))
    assert not df.loc[0, "pitch_tracked_ok"]
    assert df.loc[0, "hit_tracked_ok"] and df.loc[0, "is_batted_ball"]


def test_spray_coordinates_and_direction(run, make_pitches):
    hit = {"PitchCall": "InPlay", "TaggedHitType": "FlyBall", "ExitSpeed": 95.0, "Angle": 30.0}
    df = run(make_pitches(
        {**hit, "BatterSide": "Right", "Direction": -30.0, "Bearing": -30.0, "Distance": 300.0},
        {**hit, "BatterSide": "Left", "Direction": -30.0, "Bearing": np.nan, "Distance": 300.0},
        {**hit, "BatterSide": "Right", "Direction": 5.0, "Bearing": 5.0, "Distance": 400.0},
        {"PitchCall": "FoulBall", "Direction": -50.0, "Distance": 200.0},
    ))
    # Right-hander to left field: pulled, lands left of center.
    assert df.loc[0, "spray_dir"] == "pull"
    assert df.loc[0, "spray_x"] == pytest.approx(-150.0)
    assert df.loc[0, "spray_y"] == pytest.approx(300 * np.cos(np.deg2rad(30)))
    # Left-hander to left field is opposite field; no Bearing, so falls back to Direction.
    assert df.loc[1, "spray_dir"] == "oppo"
    assert df.loc[1, "spray_x"] == pytest.approx(-150.0)
    assert df.loc[2, "spray_dir"] == "center"
    # Fouls are not on the spray chart.
    assert pd.isna(df.loc[3, "spray_x"]) and pd.isna(df.loc[3, "spray_dir"])


def test_bad_convention_value_is_an_error(make_pitches, config):
    config["conventions"]["PlateLocSide"] = "left"
    with pytest.raises(ValueError, match="PlateLocSide"):
        derive.add_all(make_pitches({}), config)
