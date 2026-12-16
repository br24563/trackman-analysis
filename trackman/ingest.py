"""Load Trackman CSV exports into one clean table with one row per pitch.

Run from the repository root:

    python -m trackman.ingest

It reads every CSV under data/raw/, adds the derived columns, runs the
direction checks, and writes data/pitches.parquet.
"""
from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from . import checks, derive
from .config import load_config, resolve

# Without these the rest of the pipeline can't work.
REQUIRED_COLUMNS = [
    "PitchNo", "Date", "PitcherId", "PitcherThrows", "BatterId", "BatterSide",
    "Balls", "Strikes", "PitchCall", "PlateLocSide", "PlateLocHeight",
]

# Rows dated before this are bad data (the Mendeley sample has a few dated 1900).
EARLIEST_VALID_DATE = pd.Timestamp("2000-01-01")


class ChecksFailed(RuntimeError):
    """A direction check failed, so the table was not written."""


@dataclass
class LoadReport:
    files: list[str] = field(default_factory=list)
    rows_read: int = 0
    duplicates_dropped: int = 0
    bad_dates_dropped: int = 0

    def summary(self) -> str:
        return (
            f"Read {self.rows_read} rows from {len(self.files)} file(s). "
            f"Dropped {self.duplicates_dropped} duplicate pitch(es) and "
            f"{self.bad_dates_dropped} row(s) with a missing or impossible date."
        )


def read_export(path: Path, config: dict) -> pd.DataFrame:
    """Read one Trackman CSV and give it standard column names and blanks."""
    df = pd.read_csv(path, low_memory=False)
    df.columns = df.columns.str.strip()
    # Row-number columns added by R or pandas when someone re-saved the file.
    df = df.loc[:, ~df.columns.str.startswith("Unnamed:")]
    df = df.rename(columns=config.get("column_aliases") or {})

    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"{path.name} is missing required columns: {missing}")

    df = df.replace(list(config.get("missing_values") or []), np.nan)
    df["source_file"] = path.name
    df["source_row"] = np.arange(len(df))
    return df.copy()


def assign_game_ids(df: pd.DataFrame) -> pd.DataFrame:
    """Add game_date, game_id and pitch_key to the rows of one file.

    Uses GameID and PitchUID when the export has them. Otherwise a new game
    starts whenever PitchNo goes back down within a date (doubleheaders), and
    the game is labelled by date, the teams in it and its order that day.
    """
    df = df.copy()
    df["game_date"] = pd.to_datetime(df["Date"], format="mixed", errors="coerce").dt.normalize()

    if "GameID" in df.columns and df["GameID"].notna().all():
        game_id = df["GameID"].astype(str)
    else:
        order = df.groupby("Date", sort=False)["PitchNo"].transform(
            lambda s: (s.diff() < 0).cumsum() + 1
        )
        segment = df["Date"].astype(str) + "#" + order.astype(str)
        team_cols = [c for c in ("PitcherTeam", "BatterTeam") if c in df.columns]
        if team_cols:
            teams_by_segment = {}
            for seg, rows in df.groupby(segment, sort=False):
                names = pd.unique(rows[team_cols].to_numpy().ravel())
                teams_by_segment[seg] = "-".join(sorted(str(t) for t in names if pd.notna(t)))
            teams = segment.map(teams_by_segment)
        else:
            teams = pd.Series("", index=df.index)
        date_label = df["game_date"].dt.strftime("%Y-%m-%d").fillna(df["Date"].astype(str))
        game_id = date_label + "_" + teams + "_g" + order.astype(str)
    df["game_id"] = game_id.values

    pitch_key = df["game_id"] + "_" + df["PitchNo"].astype("Int64").astype(str)
    if "PitchUID" in df.columns:
        pitch_key = df["PitchUID"].astype(str).where(df["PitchUID"].notna(), pitch_key)
    df["pitch_key"] = pitch_key.values
    return df


def load_raw(raw_dir: Path, config: dict) -> tuple[pd.DataFrame, LoadReport]:
    """Read every CSV under raw_dir into one table, without derived columns."""
    report = LoadReport()
    files = sorted(Path(raw_dir).rglob("*.csv"))
    if not files:
        raise FileNotFoundError(f"No CSV files found under {raw_dir}")

    frames = []
    for path in files:
        frame = assign_game_ids(read_export(path, config))
        report.files.append(str(path.relative_to(raw_dir)))
        report.rows_read += len(frame)
        frames.append(frame)
    df = pd.concat(frames, ignore_index=True)

    bad_date = df["game_date"].isna() | (df["game_date"] < EARLIEST_VALID_DATE)
    report.bad_dates_dropped = int(bad_date.sum())
    df = df.loc[~bad_date]

    # Files are read in name order, so a later re-export of a game replaces the earlier one.
    before = len(df)
    df = df.drop_duplicates("pitch_key", keep="last")
    report.duplicates_dropped = before - len(df)

    df = df.sort_values(["game_date", "game_id", "PitchNo"], kind="stable").reset_index(drop=True)
    return df, report


def add_names(df: pd.DataFrame, roster_path: Path) -> pd.DataFrame:
    """Add pitcher_name, batter_name and catcher_name.

    Uses the export's own name columns when present, then the roster file,
    then falls back to the ID.
    """
    roster = None
    if roster_path.exists():
        r = pd.read_csv(roster_path)
        roster = dict(zip(r["Id"].astype(str), r["Name"].astype(str)))

    new = {}
    for role in ("Pitcher", "Batter", "Catcher"):
        id_col = f"{role}Id"
        if id_col not in df.columns:
            continue
        ids = df[id_col].astype("Int64").astype(str)
        name = df[role] if role in df.columns else pd.Series(np.nan, index=df.index, dtype=object)
        if roster is not None:
            name = name.fillna(ids.map(roster))
        new[f"{role.lower()}_name"] = name.fillna(ids).astype(str)
    return derive.with_columns(df, new)


def build_table(
    config: dict,
    raw_dir: Path | None = None,
    out_path: Path | None = None,
    strict: bool = True,
) -> tuple[pd.DataFrame, LoadReport, list[checks.CheckResult]]:
    """Load, derive, check and save. Raises ChecksFailed (and writes nothing) if a check fails."""
    raw_dir = Path(raw_dir) if raw_dir else resolve(config["paths"]["raw_dir"])
    out_path = Path(out_path) if out_path else resolve(config["paths"]["table"])

    df, report = load_raw(raw_dir, config)
    df = add_names(df, resolve(config["paths"]["roster"]))
    df = derive.add_all(df, config)

    results = checks.run_all(df, config)
    if strict and any(r.status == "fail" for r in results):
        raise ChecksFailed(
            "Direction checks failed, so the table was not written. "
            "Check `conventions` in config.yaml.\n" + checks.format_report(results)
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path, index=False)
    return df, report, results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build data/pitches.parquet from Trackman CSVs.")
    parser.add_argument("--config", help="Path to config.yaml (default: repo root)")
    parser.add_argument("--raw-dir", help="Folder of Trackman CSVs (default: from config)")
    parser.add_argument("--out", help="Output parquet path (default: from config)")
    parser.add_argument(
        "--allow-failed-checks", action="store_true",
        help="Write the table even if a direction check fails (not recommended)",
    )
    args = parser.parse_args(argv)

    config = load_config(args.config)
    try:
        df, report, results = build_table(
            config, args.raw_dir, args.out, strict=not args.allow_failed_checks
        )
    except ChecksFailed as e:
        print(e, file=sys.stderr)
        return 1

    print(report.summary())
    print(
        f"Table: {len(df)} pitches, {df['game_id'].nunique()} games, "
        f"{df['PitcherId'].nunique()} pitchers, {df['BatterId'].nunique()} batters."
    )
    print(checks.format_report(results))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
