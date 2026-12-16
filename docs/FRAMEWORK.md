# Trackman Analysis: Framework (Phase 1)

This phase covers **Trackman data only**: pitching, hitting and spray charts. Video and computer vision come later.

---

## 1. How the data moves

```
Trackman CSV exports
      │
      ▼
 [ingest]      read CSVs, map columns, drop duplicate pitches, check types
      │
      ▼
 [derive]      add flags: swing, whiff, in-zone, chase, hard-hit, spray x/y, ...
      │
      ▼
 pitches.parquet    one row per pitch, the only table everything reads from
      │
      ├──► [pitching]   arsenal, results, movement, release, location, fatigue
      ├──► [hitting]    batted-ball quality, plate discipline, zone grid
      └──► [spray]      spray chart, pull/center/oppo split
                │
                ▼
         [app / reports]   Streamlit app with 3 tabs, plus one-page PNG/PDF exports
```

**Stack:** Python, pandas, Parquet, Plotly and Streamlit. The whole thing is a single developer's project, so it stays simple. If the data outgrows Parquet, DuckDB can query the same files without a rewrite.

---

## 2. Ingest

- Drop raw exports into `data/raw/`. Running `ingest` rebuilds `data/pitches.parquet`.
- **Column mapping:** Trackman column names change between versions and export types. A single `COLUMN_MAP` maps raw names to internal names, and the rest of the code uses only the internal names.
- **Duplicates:** use `PitchUID` as the key, so loading the same file twice does nothing. Some exports have no `PitchUID` or `GameID` (the Mendeley sample has neither). In that case, start a new `game_id` whenever `PitchNo` resets to 1 within a date, and use (`game_id`, `PitchNo`) as the key.
- **"Undefined":** Trackman writes the string `Undefined` for missing handedness, hit type, play result and `KorBB`. Convert it to a true missing value on load.
- **Pitch type:** use `TaggedPitchType` when it has a value, otherwise fall back to `AutoPitchType`. Flag rows that have neither, so a coach can fix the tags. Tags can be coarser than the automatic type: in the sample, every fastball is tagged just `Fastball`, while `AutoPitchType` splits them into `Four-Seam` and `Sinker`. Keep both, so a fastball's subtype can come from the automatic type.
- **Tracking confidence:** V3 exports include `PitchReleaseConfidence`, `PitchLocationConfidence`, `PitchMovementConfidence`, `HitLaunchConfidence` and `HitLandingConfidence` (Estimated, Low, Medium or High).
  - **Pitches:** readings below High are left out of movement and location stats (7 pitches in the sample).
  - **Batted balls:** every batted ball with a reading is kept. Trackman rates most ground balls Low or Estimated (159 of 261 in the sample), and those are the weak, chopped ones (median 75 mph, −16°). Dropping them would make hitters look better than they are.
- **Bad dates:** rows with a missing or impossible date (before 2000) are dropped and counted. The sample has 5, dated 1/4/1900.
- **Names:** anonymized data has only IDs. Keep a `roster.csv` (ID → name, position, class year) and join it on load.
- **Session type:** tag each row as game, scrimmage or bullpen so they can be filtered apart. Bullpens have no batter and no results.

### Columns we rely on

Checked against the Mendeley sample (Trackman V3, 141 columns). It has all of these except `PitchUID`, `GameID` and the `Pitcher`/`Batter`/`Catcher` name columns, which were removed for anonymity (IDs remain). It also adds a `Count` column.

| Area | Trackman columns |
|---|---|
| Context | `Date`, `GameID`, `PitchUID`, `Inning`, `Balls`, `Strikes`, `Outs`, `PAofInning`, `PitchofPA` |
| People | `Pitcher`, `PitcherId`, `PitcherThrows`, `Batter`, `BatterId`, `BatterSide`, `Catcher` |
| Pitch | `TaggedPitchType`, `AutoPitchType`, `RelSpeed`, `SpinRate`, `SpinAxis`, `Tilt`, `InducedVertBreak`, `HorzBreak`, `RelHeight`, `RelSide`, `Extension`, `VertApprAngle`, `HorzApprAngle`, `PlateLocHeight`, `PlateLocSide` |
| Outcome | `PitchCall`, `KorBB`, `TaggedHitType`, `PlayResult`, `RunsScored` |
| Batted ball | `ExitSpeed`, `Angle` (launch angle), `Direction`, `Distance`, `HangTime`, `HitSpinRate` |

---

## 3. Derived fields (shared by all three modules)

Computed once in `derive.py`. Every threshold lives in `config.yaml`, so coaches can change them without touching code.

| Field | Definition |
|---|---|
| `is_swing` | `PitchCall` is StrikeSwinging, any Foul, or InPlay (`BallinDirt` and `HitByPitch` are not swings) |
| `is_whiff` | `PitchCall` is StrikeSwinging |
| `is_contact` | is a swing and not a whiff |
| `is_called_strike` | `PitchCall` is StrikeCalled |
| `is_csw` | called strike or whiff |
| `in_zone` | \|PlateLocSide\| ≤ 0.83 ft and 1.5 ≤ PlateLocHeight ≤ 3.5 ft (plate half-width plus ball radius; height is a fixed approximation that can be tuned). In the sample, this zone agrees with the umpire on 82% of called pitches. |
| `is_chase` | a swing at a pitch with `in_zone` false |
| `is_bip` | `PitchCall` is InPlay |
| `is_hard_hit` | ExitSpeed ≥ `hard_hit_mph` (start at 95 and recalibrate for BBCOR using the team's own distribution). In the sample, balls in play have a median of 86 mph, a 75th percentile of 95 and a 90th of 101. |
| `is_batted_ball` | `PitchCall` is InPlay. **All exit velocity and launch angle stats use only these rows**: Trackman also records `ExitSpeed` on fouls (293 of them in the sample) and on a few balls and called strikes. |
| `is_sweet_spot` | 8° ≤ Angle ≤ 32° |
| `count` | for example `"1-2"`; also `count_state`: ahead, even or behind (from the pitcher's view) |
| `velo_band` | for example <80, 80–85, 85–90, 90+ (for hitter splits) |
| `hb_armside` | `HorzBreak` flipped for left-handers, so arm-side movement is positive for every pitcher |
| `spray_x`, `spray_y` | see the spray chart section |
| `spray_dir` | pull, center or oppo, adjusted for which side the batter hits from |

### Sign conventions (checked against the sample data)

Trackman's glossary couldn't be fetched, so these were worked out from things that have to be true on the field:

| Column | Positive means | Evidence from the sample |
|---|---|---|
| `PlateLocSide` | **3B side** (catcher's left, where a right-handed hitter stands) | Right-handed hitters were hit by pitches at +0.5 to +3.1 ft and left-handed hitters at −1.7 to −2.7 ft. It is also exactly the negative of the plate position computed from `x0`/`vx0`/`ax0`. |
| `RelSide` | **3B side** | Right-handers' median is +1.4 ft and left-handers' is −2.3 ft. |
| `HorzBreak` | **3B side** (arm side for right-handers) | Right-handers: fastballs +9.3 in, sliders −7.3 in. Left-handers: the reverse. |
| `x0`, `pfxx` | **1B side** (catcher's view, the same convention as MLB Statcast) | The opposite sign of the Trackman-native columns above |
| `Direction` (launch direction) | **1B / right field**; negative is 3B / left field | Ground balls from right-handed hitters: median −21°, 72% negative (pull). From left-handed hitters: median +10°. |
| `Bearing` | Same convention as `Direction`, but measured at landing rather than launch | Use it for where fly balls land. |

So:
- To draw a **catcher's-view** strike zone, plot `-PlateLocSide`.
- `hb_armside` = `HorzBreak` for right-handers and `-HorzBreak` for left-handers.

These checks run as tests (`tests/test_conventions.py`) on every new export: hit-by-pitch side vs. batter side, release side vs. pitcher hand, and ground-ball pull direction vs. batter side. If the team's Trackman version uses a different convention, a test fails instead of a chart quietly coming out mirrored.

---

## 4. Pitching module

### Tables
**Arsenal (one row per pitch type):** count, usage %, average and max velocity, spin rate, IVB, arm-side HB, spin axis (as clock tilt), VAA, release height and side, extension.

**Results (one row per pitch type):** zone %, swing %, whiff % (whiffs per swing), chase %, CSW %, balls in play, average exit velocity against, hard-hit % against. Each can be split by batter handedness.

### Charts
| Chart | What it answers |
|---|---|
| **Movement plot** (HB on x, IVB on y, one color per pitch type) | Shape of each pitch, and how far apart the pitches are |
| **Release point plot** (RelSide on x, RelHeight on y) | Consistency, and whether pitch types give themselves away |
| **Location heatmap** per pitch type, split by batter handedness | Where each pitch actually ends up |
| **Velocity by pitch number** (within an outing) | Fatigue |
| **Usage by count** (stacked bar) | Predictability |
| **Trend lines across outings** (velocity, IVB, spin) | Development over time |

### Outputs
- **Postgame card:** a one-page summary for one pitcher and one outing.
- **Season view:** the same layout over a date range, plus trend lines.

---

## 5. Hitting module

### Tables
**Batted-ball quality:** balls in play, average exit velocity, 90th-percentile exit velocity, max exit velocity, hard-hit %, average launch angle, launch angle standard deviation, sweet-spot %, and GB/LD/FB/PU %.

**Plate discipline:** pitches seen, swing %, in-zone swing %, chase %, in-zone contact %, whiff %.

**Splits** for both tables: pitch type, velocity band, pitcher handedness, count state.

### Charts
| Chart | What it answers |
|---|---|
| **Exit velocity vs. launch angle scatter** (color by result) | Quality of contact overall |
| **Zone grid** (3×3 strike zone plus an outer chase ring), switchable between swing %, whiff % and average exit velocity | Where the hitter does damage and where they chase |
| **Launch angle by pitch height** | Whether the swing plane matches pitch height |
| **Trend lines across games** (90th-percentile exit velocity, chase %) | Development over time |

### Outputs
- **Hitter card:** a one-page summary over a date range.

---

## 6. Spray charts

### From Trackman values to field coordinates
```
angle = Bearing if present, else Direction      # landing direction, falling back to launch direction
x = Distance * sin(angle)     # feet; positive = right field, negative = left field
y = Distance * cos(angle)     # feet; depth toward center field
```
- Home plate is at (0, 0) and the foul lines are at ±45°. With the signs above, left field ends up on the left, as on a normal field diagram.
- **Fly balls:** where they land (`Bearing`) can differ noticeably from their launch direction because of slice and hook, so prefer `Bearing` for air balls.
- **Missing distance:** `Distance` is missing on most bunts and popups and on about 10% of grounders and fly balls. Leave those out of the chart and show how many were left out.
- **Pull, center, oppo:** based on `Direction` (launch). For right-handed hitters, pull is Direction < −15°; for left-handed hitters, pull is Direction > +15°.

### Chart
- A field outline drawn from the home park's actual fence distances, stored in `config.yaml`.
- One dot per batted ball. Color by hit type or by an exit-velocity scale (toggle). Marker shape shows the result (hit or out).
- Filters: batter, **or** pitcher (spray allowed), date range, pitch type, pitcher handedness.
- A summary box with pull, center and oppo percentages, split into ground balls and air balls.

### Uses
- **Hitters:** see their own approach (for example, "everything in the air goes to the pull side").
- **Pitchers:** see where hitters put their pitches in play.
- **Coaches:** infield positioning from ground-ball spray.

---

## 7. Shared filters (on every view)

Date range · session type (game, scrimmage, bullpen) · opponent · pitcher or batter handedness · count state · pitch type

---

## 8. Proposed layout

```
trackman-analysis/
├── config.yaml              # thresholds, zone bounds, park dimensions, column map
├── data/
│   ├── raw/                 # Trackman CSVs (gitignored)
│   └── pitches.parquet      # built by ingest (gitignored)
├── trackman/
│   ├── ingest.py            # load_raw(), normalize_columns(), dedupe(), build_table()
│   ├── derive.py            # add_flags(), add_zone(), add_spray_coords(), ...
│   ├── filters.py           # apply_filters(df, **criteria)
│   ├── pitching.py          # arsenal_table(), results_table(), movement_plot(), ...
│   ├── hitting.py           # contact_quality_table(), discipline_table(), zone_grid(), ...
│   ├── spray.py             # spray_chart(), spray_split()
│   └── plots/field.py       # draws the field outline from park dimensions
├── app/
│   └── streamlit_app.py     # tabs: Pitching | Hitting | Spray
├── reports/                 # one-page PNG/PDF exports
└── tests/                   # small fixture CSV plus tests for derive.py
```

**Rule:** every module function takes an already-filtered DataFrame and returns either a table (DataFrame) or a figure. Then the app, the PDF reports and any later notebook all reuse the same functions.

---

## 9. Build order

1. Ingest, built against the Mendeley sample (see §11), including the "no `PitchUID`" fallback and the convention tests.
2. Write `derive.py` with tests (zone, swing and whiff logic, spray coordinates). Most later bugs would start here.
3. Pitching tables and movement plot, and get them in front of a pitching coach for feedback.
4. Hitting tables and zone grid.
5. Spray chart.
6. Streamlit app wrapping all three, then one-page exports.

## 10. Open questions

- When the team's own export is available: does it match the sample's columns and pass the convention tests?
- Which Trackman unit and software version does the team use? (The sample is V3 optical.)
- What are the home park's fence distances?
- Are practices and bullpens tracked too, or games only?
- What benchmarks should numbers be compared against: team averages to start, or conference and D1 data if available?

## 11. Sample data

`data/raw/mendeley_scrimmages/Track_Combo.csv` contains 3,344 pitches from anonymized college scrimmages, recorded with Trackman V3 (2023).
Source: N. D. Pifer, "Optical Tracking Data from College Baseball Scrimmages", Mendeley Data, V3, 2024, doi:10.17632/xfnz6mkdzm.3. License: CC BY 4.0 (free to use with credit).
The zip also contains a UTF-16 copy of the same data (`Track_Combo.txt`) and the author's R plotting scripts with their images. We don't use those.
