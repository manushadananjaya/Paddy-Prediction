"""
Sri Lankan Paddy Cultivation Statistics - Data Merging Pipeline
================================================================
Reads all individual Yala / Maha season CSV files from the Dataset/ folder,
cleans them, standardises column names, extracts Year & Season metadata from
filenames, and merges everything into a single master CSV ready for ML.

Column mapping (already present in source files → canonical names):
  District                -> District
  Major_Schemes_Sown      -> Sown_Major
  Minor_Schemes_Sown      -> Sown_Minor
  Rainfed_Sown            -> Sown_Rainfed
  All_Schemes_Sown        -> Sown_Total
  Major_Schemes_Harvested -> Harvest_Major
  Minor_Schemes_Harvested -> Harvest_Minor
  Rainfed_Harvested       -> Harvest_Rainfed
  All_Schemes_Harvested   -> Harvest_Total
  Major_Schemes_Yield     -> Yield_Major
  Minor_Schemes_Yield     -> Yield_Minor
  Rainfed_Yield           -> Yield_Rainfed
  Average_Yield           -> Yield_Avg
  Nett_Extent_Harvested   -> Nett_Extent
  Total_Production        -> Total_Production (target)

Output files:
  paddy_master_all_districts.csv  – every district row (incl. SRI_LANKA summary)
  paddy_master_districts_only.csv – district rows only (excludes SRI_LANKA summary)
"""

import os
import re
import pandas as pd

# ─────────────────────────────────────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────────────────────────────────────
DATASET_DIR = os.path.join(os.path.dirname(__file__), "Dataset")
OUTPUT_ALL   = os.path.join(os.path.dirname(__file__), "paddy_master_all_districts.csv")
OUTPUT_DIST  = os.path.join(os.path.dirname(__file__), "paddy_master_districts_only.csv")

# Mapping from original column names → canonical names
COLUMN_RENAME = {
    "District":                "District",
    "Major_Schemes_Sown":      "Sown_Major",
    "Minor_Schemes_Sown":      "Sown_Minor",
    "Rainfed_Sown":            "Sown_Rainfed",
    "All_Schemes_Sown":        "Sown_Total",
    "Major_Schemes_Harvested": "Harvest_Major",
    "Minor_Schemes_Harvested": "Harvest_Minor",
    "Rainfed_Harvested":       "Harvest_Rainfed",
    "All_Schemes_Harvested":   "Harvest_Total",
    "Major_Schemes_Yield":     "Yield_Major",
    "Minor_Schemes_Yield":     "Yield_Minor",
    "Rainfed_Yield":           "Yield_Rainfed",
    "Average_Yield":           "Yield_Avg",
    "Nett_Extent_Harvested":   "Nett_Extent",
    "Total_Production":        "Total_Production",
}

# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def parse_filename(filename: str):
    """
    Extract (year, season) from a filename.

    Supported formats:
      2005 Yala.csv          → year=2005, season='Yala'
      2004 - 2005 Maha.csv   → year=2005, season='Maha'   (calendar end year)
      2006-2007  Maha.csv    → year=2007, season='Maha'
      2021_2022 Maha.csv     → year=2022, season='Maha'
    """
    stem = os.path.splitext(filename)[0]

    # Detect season
    if re.search(r"\bYala\b", stem, re.IGNORECASE):
        season = "Yala"
    elif re.search(r"\bMaha\b", stem, re.IGNORECASE):
        season = "Maha"
    else:
        raise ValueError(f"Cannot determine season from filename: {filename!r}")

    # Find all 4-digit year tokens.
    # Use lookahead/lookbehind for non-digit chars so years glued with '_'
    # (e.g. "2021_2022") are still found correctly.
    years = re.findall(r"(?<!\d)(\d{4})(?!\d)", stem)
    if not years:
        raise ValueError(f"Cannot find a year in filename: {filename!r}")

    # For Maha (cross-year), take the later year; for Yala take the single year
    year = int(max(years, key=lambda y: int(y)))
    return year, season


def clean_dataframe(df: pd.DataFrame, year: int, season: str) -> pd.DataFrame:
    """
    Clean a single season/year DataFrame:
      - Rename columns to canonical names
      - Replace '-' with NaN
      - Convert numeric columns to float
      - Drop rows that are not real district rows
        (empty District, junk text rows like 'final,estimate,...')
      - Add Year and Season metadata columns
    """
    # ── 1. Rename columns ──────────────────────────────────────────────────
    df = df.rename(columns=COLUMN_RENAME)

    # Keep only the expected canonical columns (drop any extras silently)
    expected_cols = list(COLUMN_RENAME.values())
    existing_cols = [c for c in expected_cols if c in df.columns]
    df = df[existing_cols].copy()

    # ── 2. Replace dash placeholders with NaN ──────────────────────────────
    df.replace("-", pd.NA, inplace=True)

    # ── 3. Strip whitespace from District names ────────────────────────────
    df["District"] = df["District"].astype(str).str.strip()

    # ── 4. Drop junk / empty rows ──────────────────────────────────────────
    # A valid District value is an all-caps word (may contain _ or spaces).
    # Rows like 'final', 'estimate', empty strings etc. are dropped.
    valid_district = df["District"].str.match(r"^[A-Z][A-Z0-9_ ]+$", na=False)
    df = df[valid_district].copy()

    # ── 5. Convert numeric columns to float ───────────────────────────────
    numeric_cols = [c for c in existing_cols if c != "District"]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # ── 6. Add metadata ───────────────────────────────────────────────────
    df.insert(0, "Year",   year)
    df.insert(1, "Season", season)

    return df


# ─────────────────────────────────────────────────────────────────────────────
# Main pipeline
# ─────────────────────────────────────────────────────────────────────────────

def main():
    csv_files = sorted(
        [f for f in os.listdir(DATASET_DIR) if f.lower().endswith(".csv")]
    )

    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in {DATASET_DIR!r}")

    all_frames = []
    errors     = []

    print(f"Found {len(csv_files)} CSV files in {DATASET_DIR}\n")
    print(f"{'Filename':<35} {'Year':>6}  {'Season':<6}  {'Rows':>5}")
    print("-" * 60)

    for fname in csv_files:
        fpath = os.path.join(DATASET_DIR, fname)
        try:
            # Parse filename metadata
            year, season = parse_filename(fname)

            # Read CSV – skip completely empty lines
            raw = pd.read_csv(fpath, skip_blank_lines=True)

            # Clean
            cleaned = clean_dataframe(raw, year, season)

            all_frames.append(cleaned)
            print(f"{fname:<35} {year:>6}  {season:<6}  {len(cleaned):>5}")

        except Exception as exc:
            errors.append((fname, str(exc)))
            print(f"  ⚠  SKIPPED {fname}: {exc}")

    if errors:
        print(f"\n⚠  {len(errors)} file(s) skipped due to errors:")
        for fname, msg in errors:
            print(f"   {fname}: {msg}")

    if not all_frames:
        raise RuntimeError("No data was successfully loaded. Aborting.")

    # ── Concatenate all frames ────────────────────────────────────────────
    master = pd.concat(all_frames, ignore_index=True)

    # Sort for readability
    master.sort_values(["Year", "Season", "District"], inplace=True)
    master.reset_index(drop=True, inplace=True)

    # ── Save "all districts" version (includes SRI_LANKA summary row) ─────
    master.to_csv(OUTPUT_ALL, index=False)
    print(f"\n✅ Saved full master dataset ({len(master)} rows) → {OUTPUT_ALL}")

    # ── Save "districts only" version (excludes SRI_LANKA country totals) ─
    districts_only = master[master["District"] != "SRI_LANKA"].copy()
    districts_only.to_csv(OUTPUT_DIST, index=False)
    print(f"✅ Saved district-only dataset ({len(districts_only)} rows) → {OUTPUT_DIST}")

    # ── Quick summary ────────────────────────────────────────────────────
    print("\n── Dataset Info ──────────────────────────────────────────────")
    print(f"  Shape (all):         {master.shape}")
    print(f"  Shape (dist only):   {districts_only.shape}")
    print(f"  Years covered:       {sorted(master['Year'].unique())}")
    print(f"  Seasons:             {sorted(master['Season'].unique())}")
    print(f"  Districts:           {sorted(d for d in master['District'].unique() if d != 'SRI_LANKA')}")
    print(f"\n── Missing Values (district-only) ────────────────────────────")
    print(districts_only.isnull().sum().to_string())

    print("\n── Sample rows (district-only, head 5) ──────────────────────")
    print(districts_only.head(5).to_string(index=False))

    return master, districts_only


if __name__ == "__main__":
    master_df, districts_df = main()
