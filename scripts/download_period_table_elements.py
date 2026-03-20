#!/usr/bin/env python3
"""
Periodic Table Data Download Script for CAIVAS

Downloads periodic table element data from PubChem in CSV format.

Usage:
  python scripts/download_period_table_elements.py           # Download periodic table data
  python scripts/download_period_table_elements.py --status  # Check download status

After downloading, process the raw data with:
  python scripts/process_period_table_elements.py
"""

import argparse
import sys
from pathlib import Path
import requests

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "periodic_table" / "raw"
RAW_DIR.mkdir(parents=True, exist_ok=True)
CSV_FILENAME = "pubchem_periodic_table.csv"
CSV_PATH = RAW_DIR / CSV_FILENAME

PUBCHEM_CSV_URL = "https://pubchem.ncbi.nlm.nih.gov/rest/pug/periodictable/CSV"


def download_csv():
    print(f"Downloading periodic table data from {PUBCHEM_CSV_URL} ...")
    response = requests.get(PUBCHEM_CSV_URL)
    response.raise_for_status()
    with open(CSV_PATH, "wb") as f:
        f.write(response.content)
    print(f"Saved to {CSV_PATH}")


def check_status():
    if CSV_PATH.exists():
        print(f"CSV file exists: {CSV_PATH} ({CSV_PATH.stat().st_size} bytes)")
    else:
        print("CSV file not found. Run the script without arguments to download.")


def main():
    parser = argparse.ArgumentParser(description="Download PubChem periodic table data.")
    parser.add_argument("--status", action="store_true", help="Check download status only")
    args = parser.parse_args()

    if args.status:
        check_status()
    else:
        download_csv()

if __name__ == "__main__":
    main()
