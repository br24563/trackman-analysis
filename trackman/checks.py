"""Direction checks: things that must be true on a real field.

If an export counts a left/right column the opposite way from config.yaml's
`conventions`, one of these fails, and ingest stops instead of writing a
table whose charts would come out mirrored.

All checks read the standardized derived columns (catcher's view, positive =
first-base side), so they test the derived data the charts will use.
A check is skipped, not failed, when there isn't enough data to judge.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

MIN_HBP = 3
MIN_PITCHES_PER_HAND = 20
MIN_GROUNDERS_PER_SIDE = 15
MIN_PITCHES_FOR_TRAJECTORY = 50


@dataclass
class CheckResult:
    name: str
    status: str  # "pass", "fail" or "skip"
    detail: str


def _result(name: str, ok: bool, detail: str) -> CheckResult:
    return CheckResult(name, "pass" if ok else "fail", detail)


def check_hit_by_pitch_side(df: pd.DataFrame) -> CheckResult:
    """A right-handed hitter stands on the third-base side, so pitches that hit
    him must be on that side (plate_x < 0). Left-handed hitters: the reverse."""
    name = "Hit-by-pitch side matches the batter's side"
    hbp = df[df["is_hbp"] & df["plate_x"].notna() & df["BatterSide"].isin(["Right", "Left"])]
    if len(hbp) < MIN_HBP:
        return CheckResult(name, "skip", f"only {len(hbp)} hit-by-pitch(es) with a location")
    expected = np.where(hbp["BatterSide"] == "Right", -1, 1)
    share = float((np.sign(hbp["plate_x"]) == expected).mean())
    return _result(name, share >= 0.8, f"{share:.0%} of {len(hbp)} on the batter's side")


def check_release_side(df: pd.DataFrame) -> CheckResult:
    """Right-handers release on the third-base side (rel_x < 0); left-handers on the first-base side."""
    name = "Release side matches pitcher hand"
    details, ok, judged = [], True, 0
    for hand, sign in (("Right", -1), ("Left", 1)):
        rel = df.loc[(df["PitcherThrows"] == hand) & df["pitch_tracked_ok"], "rel_x"].dropna()
        if len(rel) < MIN_PITCHES_PER_HAND:
            continue
        judged += 1
        med = float(rel.median())
        ok &= np.sign(med) == sign
        details.append(f"{hand}: median {med:+.2f} ft")
    if not judged:
        return CheckResult(name, "skip", "not enough pitches with release data")
    return _result(name, ok, "; ".join(details))


def check_fastball_arm_side(df: pd.DataFrame) -> CheckResult:
    """Four-seamers and sinkers run toward the pitcher's arm side (hb_armside > 0)."""
    name = "Fastballs break to the arm side"
    fastballs = df["pitch_type_detail"].isin(["Fastball", "Four-Seam", "Sinker"]) & df["pitch_tracked_ok"]
    details, ok, judged = [], True, 0
    for hand in ("Right", "Left"):
        hb = df.loc[fastballs & (df["PitcherThrows"] == hand), "hb_armside"].dropna()
        if len(hb) < MIN_PITCHES_PER_HAND:
            continue
        judged += 1
        med = float(hb.median())
        ok &= med > 0
        details.append(f"{hand}: median arm-side break {med:+.1f} in")
    if not judged:
        return CheckResult(name, "skip", "not enough fastballs with movement data")
    return _result(name, ok, "; ".join(details))


def check_ground_ball_pull(df: pd.DataFrame) -> CheckResult:
    """Most ground balls are pulled: right-handed hitters to left field (launch_dir < 0)."""
    name = "Ground balls are mostly pulled"
    gb = df[df["is_bip"] & (df["hit_type"] == "GroundBall")]
    details, ok, judged = [], True, 0
    for side, sign in (("Right", -1), ("Left", 1)):
        angle = gb.loc[gb["BatterSide"] == side, "launch_dir"].dropna()
        if len(angle) < MIN_GROUNDERS_PER_SIDE:
            continue
        judged += 1
        share = float((np.sign(angle) == sign).mean())
        ok &= share >= 0.55
        details.append(f"{side}-handed hitters: {share:.0%} of {len(angle)} to the pull side")
    if not judged:
        return CheckResult(name, "skip", "not enough ground balls")
    return _result(name, ok, "; ".join(details))


def check_landing_matches_launch(df: pd.DataFrame) -> CheckResult:
    """Ground balls and line drives land roughly where they were hit, so the
    landing direction (Bearing) and launch direction (Direction) should agree."""
    name = "Landing direction agrees with launch direction"
    low = df["hit_type"].isin(["GroundBall", "LineDrive"])
    d = df.loc[low, ["launch_dir", "landing_dir"]].dropna()
    d = d[d["launch_dir"].abs() > 10]  # clearly to one side of second base
    if len(d) < MIN_GROUNDERS_PER_SIDE:
        return CheckResult(name, "skip", f"only {len(d)} ground balls/line drives hit clearly to one side")
    share = float((np.sign(d["launch_dir"]) == np.sign(d["landing_dir"])).mean())
    return _result(name, share >= 0.8, f"{share:.0%} of {len(d)} land on the side they were hit to")


def check_plate_side_vs_trajectory(df: pd.DataFrame) -> CheckResult:
    """plate_x should match the plate position computed from x0/vx0/ax0, which
    Trackman writes in the MLB (PITCHf/x) convention: catcher's view, + = first base."""
    name = "Plate location matches the pitch trajectory"
    needed = ["x0", "y0", "vx0", "vy0", "ax0", "ay0"]
    if any(c not in df.columns for c in needed):
        return CheckResult(name, "skip", "export has no trajectory columns")
    d = df.loc[df["pitch_tracked_ok"], needed + ["plate_x"]].dropna()
    if len(d) < MIN_PITCHES_FOR_TRAJECTORY:
        return CheckResult(name, "skip", f"only {len(d)} pitches with trajectory data")
    # Time for the ball to reach the front of the plate (y = 17 in), then its x there.
    a, b, c = 0.5 * d["ay0"], d["vy0"], d["y0"] - 17 / 12
    t = (-b - np.sqrt(b * b - 4 * a * c)) / (2 * a)
    px = d["x0"] + d["vx0"] * t + 0.5 * d["ax0"] * t * t
    corr = float(np.corrcoef(d["plate_x"], px)[0, 1])
    return _result(name, corr >= 0.9, f"correlation {corr:+.3f} over {len(d)} pitches")


ALL_CHECKS = [
    check_hit_by_pitch_side,
    check_release_side,
    check_fastball_arm_side,
    check_ground_ball_pull,
    check_landing_matches_launch,
    check_plate_side_vs_trajectory,
]


def run_all(df: pd.DataFrame, config: dict | None = None) -> list[CheckResult]:
    return [check(df) for check in ALL_CHECKS]


def format_report(results: list[CheckResult]) -> str:
    mark = {"pass": "PASS", "fail": "FAIL", "skip": "skip"}
    lines = ["Direction checks:"]
    lines += [f"  [{mark[r.status]}] {r.name}: {r.detail}" for r in results]
    return "\n".join(lines)
