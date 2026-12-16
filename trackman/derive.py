"""Derived columns shared by the pitching, hitting and spray modules.

Every function takes the pitch table and returns it with new columns added.
Thresholds come from config.yaml.

Standard directions used by every derived column (whatever the export's own convention):
    plate_x, rel_x, hb_catcher            positive = first-base side (catcher's view)
    spray_x, launch_dir, landing_dir      positive = right field
    hb_armside                            positive = the pitcher's arm side
"""
from __future__ import annotations

import numpy as np
import pandas as pd

SWINGS = {"StrikeSwinging", "InPlay"}          # plus anything starting with "Foul"
BALLS = {"BallCalled", "BallinDirt", "BallIntentional"}
CONFIDENCE_LEVELS = {"Estimated": 0, "Low": 1, "Medium": 2, "High": 3}
PITCH_CONFIDENCE_COLS = ["PitchReleaseConfidence", "PitchLocationConfidence", "PitchMovementConfidence"]
HIT_CONFIDENCE_COLS = ["HitLaunchConfidence"]
FASTBALL_DETAIL = {"Four-Seam", "Sinker"}


def with_columns(df: pd.DataFrame, new: dict) -> pd.DataFrame:
    """Add or replace several columns at once (avoids a slow, fragmented frame)."""
    if not new:
        return df
    new_df = pd.DataFrame(new, index=df.index)
    return pd.concat([df.drop(columns=new_df.columns, errors="ignore"), new_df], axis=1)


def _col(df: pd.DataFrame, name: str) -> pd.Series:
    """A column, or all-blank if the export doesn't have it."""
    return df[name] if name in df.columns else pd.Series(np.nan, index=df.index)


def first_base_sign(config: dict, column: str) -> int:
    """+1 if the column counts toward first base as positive, -1 if toward third base."""
    direction = config["conventions"][column]
    if direction not in ("first_base", "third_base"):
        raise ValueError(f"conventions.{column} must be first_base or third_base, not {direction!r}")
    return 1 if direction == "first_base" else -1


def add_pitch_types(df: pd.DataFrame, config: dict) -> pd.DataFrame:
    """pitch_type (operator tag, else automatic type), pitch_type_detail, pitch_group."""
    pt = config["pitch_types"]
    rename = pt.get("rename") or {}
    tagged = _col(df, "TaggedPitchType").replace(rename)
    tagged = tagged.where(~tagged.isin(pt.get("ignore_tags") or []))
    auto = _col(df, "AutoPitchType").replace(rename)

    pitch_type = tagged.fillna(auto)
    detail = pitch_type.where(
        ~((pitch_type == pt["generic_fastball"]) & auto.isin(FASTBALL_DETAIL)), auto
    )
    group_of = {name: group for group, names in pt["groups"].items() for name in names}
    return with_columns(df, {
        "pitch_type": pitch_type,
        "pitch_type_detail": detail,
        "pitch_group": pitch_type.map(group_of),
    })


def add_count(df: pd.DataFrame) -> pd.DataFrame:
    """count ("1-2") and count_state from the pitcher's view: ahead, even or behind."""
    balls, strikes = df["Balls"], df["Strikes"]
    state = np.select([strikes > balls, balls > strikes], ["ahead", "behind"], "even")
    return with_columns(df, {
        "count": balls.astype("Int64").astype(str) + "-" + strikes.astype("Int64").astype(str),
        "count_state": state,
    })


def add_pitch_outcomes(df: pd.DataFrame) -> pd.DataFrame:
    """Yes/no flags for what happened on the pitch."""
    call = df["PitchCall"].astype("string").fillna("")
    is_foul = call.str.startswith("Foul")
    is_swing = call.isin(SWINGS) | is_foul
    is_whiff = call == "StrikeSwinging"
    is_called_strike = call == "StrikeCalled"
    return with_columns(df, {
        "is_swing": is_swing.astype(bool),
        "is_whiff": is_whiff.astype(bool),
        "is_contact": (is_swing & ~is_whiff).astype(bool),
        "is_foul": is_foul.astype(bool),
        "is_called_strike": is_called_strike.astype(bool),
        "is_csw": (is_called_strike | is_whiff).astype(bool),
        "is_ball": call.isin(BALLS).astype(bool),
        "is_hbp": (call == "HitByPitch").astype(bool),
        "is_bip": (call == "InPlay").astype(bool),
    })


def _confidence_ok(df: pd.DataFrame, cols: list[str], min_level: str) -> pd.Series:
    """True where every confidence rating present is at least min_level.

    Exports without confidence columns are treated as fine.
    """
    threshold = CONFIDENCE_LEVELS[min_level]
    ok = pd.Series(True, index=df.index)
    for c in cols:
        if c in df.columns:
            ok &= df[c].map(CONFIDENCE_LEVELS).fillna(-1) >= threshold
    return ok


def add_tracking_quality(df: pd.DataFrame, config: dict) -> pd.DataFrame:
    """pitch_tracked_ok / hit_tracked_ok: whether Trackman's readings are trusted."""
    levels = config["min_tracking_confidence"]
    return with_columns(df, {
        "pitch_tracked_ok": _confidence_ok(df, PITCH_CONFIDENCE_COLS, levels["pitch"]),
        "hit_tracked_ok": _confidence_ok(df, HIT_CONFIDENCE_COLS, levels["hit"]),
    })


def add_location(df: pd.DataFrame, config: dict) -> pd.DataFrame:
    """plate_x / rel_x in the catcher's view, in_zone, is_chase."""
    z = config["zone"]
    plate_x = first_base_sign(config, "PlateLocSide") * df["PlateLocSide"]
    plate_z = df["PlateLocHeight"]
    known = plate_x.notna() & plate_z.notna()
    in_zone_raw = (plate_x.abs() <= z["half_width_ft"]) & plate_z.between(z["bottom_ft"], z["top_ft"])
    in_zone = in_zone_raw.astype("boolean").where(known)  # blank when location is unknown
    is_chase = (df["is_swing"] & ~in_zone_raw).astype("boolean").where(known)
    return with_columns(df, {
        "plate_x": plate_x,
        "plate_z": plate_z,
        "rel_x": first_base_sign(config, "RelSide") * _col(df, "RelSide"),
        "rel_z": _col(df, "RelHeight"),
        "in_zone": in_zone,
        "is_chase": is_chase,
    })


def add_movement(df: pd.DataFrame, config: dict) -> pd.DataFrame:
    """hb_catcher (positive = first base) and hb_armside (positive = pitcher's arm side)."""
    hb_catcher = first_base_sign(config, "HorzBreak") * _col(df, "HorzBreak")
    # A right-hander's arm side is the third-base side, which is negative in the catcher's view.
    arm = df["PitcherThrows"].map({"Right": -1.0, "Left": 1.0})
    return with_columns(df, {
        "hb_catcher": hb_catcher,
        "hb_armside": hb_catcher * arm,
        "ivb": _col(df, "InducedVertBreak"),
    })


def add_velo_band(df: pd.DataFrame, config: dict) -> pd.DataFrame:
    """velo_band for hitter splits, e.g. "<80", "80-85", "90+"."""
    edges = list(config["velo_bands"])
    labels = [f"<{edges[0]}"] + [f"{a}-{b}" for a, b in zip(edges, edges[1:])] + [f"{edges[-1]}+"]
    band = pd.cut(_col(df, "RelSpeed"), [-np.inf, *edges, np.inf], labels=labels, right=False)
    return with_columns(df, {"velo_band": band})


def add_batted_ball(df: pd.DataFrame, config: dict) -> pd.DataFrame:
    """Batted-ball flags. Exit velocity stats use only rows where is_batted_ball is true.

    Trackman also records exit speed on fouls, so those must be excluded, and
    bunts would drag averages down, so they are excluded too.
    """
    t = config["thresholds"]
    hit_type = _col(df, "TaggedHitType").fillna(_col(df, "AutoHitType"))
    is_batted_ball = df["is_bip"] & (hit_type != "Bunt") & df["hit_tracked_ok"]
    ev = _col(df, "ExitSpeed").where(is_batted_ball)
    la = _col(df, "Angle").where(is_batted_ball)
    return with_columns(df, {
        "hit_type": hit_type,
        "is_batted_ball": is_batted_ball.astype(bool),
        "exit_velo": ev,
        "launch_angle": la,
        "is_hard_hit": (ev >= t["hard_hit_mph"]).astype("boolean").where(ev.notna()),
        "is_sweet_spot": la.between(t["sweet_spot_min_deg"], t["sweet_spot_max_deg"])
                           .astype("boolean").where(la.notna()),
    })


def add_spray(df: pd.DataFrame, config: dict) -> pd.DataFrame:
    """spray_x / spray_y (feet, from home plate; +x = right field) and spray_dir.

    Where the ball landed uses Bearing when present, else launch Direction.
    Pull/center/oppo uses launch Direction and the batter's side.
    """
    in_play = df["is_bip"] & df["hit_tracked_ok"]
    launch = (first_base_sign(config, "Direction") * _col(df, "Direction")).where(in_play)
    landing = (first_base_sign(config, "Bearing") * _col(df, "Bearing")).where(in_play)
    angle = landing.fillna(launch)
    dist = _col(df, "Distance").where(in_play)
    rad = np.deg2rad(angle)

    pull = config["thresholds"]["pull_deg"]
    # Toward the batter's pull field: left field (negative) for right-handed hitters.
    pull_sign = df["BatterSide"].map({"Right": -1.0, "Left": 1.0})
    toward_pull = launch * pull_sign
    spray_dir = pd.Series(
        np.select([toward_pull > pull, toward_pull < -pull], ["pull", "oppo"], "center"),
        index=df.index,
    ).where(toward_pull.notna())
    return with_columns(df, {
        "launch_dir": launch,
        "landing_dir": landing,
        "spray_angle": angle,
        "spray_x": dist * np.sin(rad),
        "spray_y": dist * np.cos(rad),
        "spray_dir": spray_dir,
    })


def add_all(df: pd.DataFrame, config: dict) -> pd.DataFrame:
    """Every derived column, in dependency order."""
    df = add_pitch_types(df, config)
    df = add_count(df)
    df = add_pitch_outcomes(df)
    df = add_tracking_quality(df, config)
    df = add_location(df, config)
    df = add_movement(df, config)
    df = add_velo_band(df, config)
    df = add_batted_ball(df, config)
    df = add_spray(df, config)
    return df
