#!/usr/bin/env python3
"""
Periodic Table Data Processing Script for CAIVAS

Processes raw PubChem periodic table CSV into a structured Parquet file suitable for ML or data analysis.

Usage:
  python scripts/process_period_table_elements.py                # Process all elements
  python scripts/process_period_table_elements.py --max-rows 10  # Limit rows (for testing)
  python scripts/process_period_table_elements.py --download     # Download raw data first

Output structure:
  data/periodic_table/processed/
    elements.parquet    # All elements in Parquet format
"""

import argparse
import sys
from pathlib import Path
import pandas as pd
import subprocess

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "periodic_table" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "periodic_table" / "processed"
CSV_PATH = RAW_DIR / "pubchem_periodic_table.csv"
PARQUET_PATH = PROCESSED_DIR / "elements.parquet"


def download_raw():
    subprocess.run([sys.executable, str(PROJECT_ROOT / "scripts" / "download_period_table_elements.py")], check=True)


def process_csv(max_rows=None):
    print(f"Reading {CSV_PATH} ...")
    df = pd.read_csv(CSV_PATH)
    if max_rows:
        df = df.head(max_rows)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Writing {PARQUET_PATH} ...")
    df.to_parquet(PARQUET_PATH, index=False)
    print(f"Done. {len(df)} rows written.")


def main():
    parser = argparse.ArgumentParser(description="Process PubChem periodic table CSV.")
    parser.add_argument("--max-rows", type=int, default=None, help="Limit number of rows processed")
    parser.add_argument("--download", action="store_true", help="Download raw data first")
    args = parser.parse_args()

    if args.download:
        download_raw()
    if not CSV_PATH.exists():
        print(f"Raw CSV not found at {CSV_PATH}. Run with --download to fetch.")
        sys.exit(1)
    process_csv(args.max_rows)

if __name__ == "__main__":
    main()
