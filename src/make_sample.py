"""Create the small public sample (500 rows) from the full dataset in data/raw/.

Usage:
    python -m src.make_sample                 # uses the only CSV in data/raw/
    python -m src.make_sample --file data/raw/yourfile.csv --rows 500

The sample keeps the churn proportion (stratified on churn_90d). The full CSV stays out of git.
"""
import argparse
import sys

import pandas as pd

from src.config import DATA_RAW, RANDOM_STATE, SAMPLE_CSV, TARGET


def find_raw_csv(explicit=None):
    """Use the given CSV path, or the only CSV in data/raw."""
    if explicit:
        return explicit
    files = sorted(DATA_RAW.glob("*.csv"))
    if len(files) != 1:
        sys.exit(f"Expected exactly one CSV in {DATA_RAW}, found {len(files)}. Use --file.")
    return files[0]


def main():
    """Write a small stratified sample of the raw data."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--file", default=None, help="path to the full CSV")
    parser.add_argument("--rows", type=int, default=500)
    args = parser.parse_args()

    path = find_raw_csv(args.file)
    df = pd.read_csv(path)
    if TARGET not in df.columns:
        sys.exit(f"Column '{TARGET}' not found in {path}")

    frac = min(1.0, args.rows / len(df))
    sample = (
        df.groupby(TARGET, group_keys=False)
        .sample(frac=frac, random_state=RANDOM_STATE)
        .sample(frac=1, random_state=RANDOM_STATE)
    )
    SAMPLE_CSV.parent.mkdir(parents=True, exist_ok=True)
    sample.to_csv(SAMPLE_CSV, index=False)
    print(f"Wrote {len(sample)} rows to {SAMPLE_CSV} (from {len(df)} rows in {path.name})")
    print(sample[TARGET].value_counts(normalize=True).round(3).to_dict())


if __name__ == "__main__":
    main()
