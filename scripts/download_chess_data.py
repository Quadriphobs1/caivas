#!/usr/bin/env python3
"""
Chess Data Download Script for CAIVAS

Downloads chess datasets from public sources for AI training.

Datasets available:
  evaluations  - Lichess Position Evaluations (342M positions, ~7GB compressed)
                 FEN positions with Stockfish evaluations, best moves, and PV lines
                 Source: https://database.lichess.org/#evals

  puzzles      - Lichess Tactical Puzzles (5.68M puzzles, ~274MB compressed)
                 FEN positions with solutions, ratings, and tactical themes
                 Source: https://database.lichess.org/#puzzles

Usage:
  python scripts/download_chess_data.py                # Download all datasets
  python scripts/download_chess_data.py --evaluations  # Download evaluations only
  python scripts/download_chess_data.py --puzzles      # Download puzzles only
  python scripts/download_chess_data.py --list         # List available datasets
  python scripts/download_chess_data.py --status       # Check download status

After downloading, process the raw data with:
  python scripts/process_chess_data.py
"""

import argparse
import hashlib
import shutil
import subprocess
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "chess" / "raw"

DATASETS = {
    "evaluations": {
        "filename": "lichess_db_eval.jsonl.zst",
        "url": "https://database.lichess.org/lichess_db_eval.jsonl.zst",
        "description": "Lichess Position Evaluations (342M positions with Stockfish evals)",
        "size_hint": "~7 GB compressed",
        "source": "https://database.lichess.org/#evals",
        "license": "CC0 Public Domain",
    },
    "puzzles": {
        "filename": "lichess_db_puzzle.csv.zst",
        "url": "https://database.lichess.org/lichess_db_puzzle.csv.zst",
        "description": "Lichess Tactical Puzzles (5.68M puzzles with solutions & themes)",
        "size_hint": "~274 MB compressed",
        "source": "https://database.lichess.org/#puzzles",
        "license": "CC0 Public Domain",
    },
}


def format_size(size_bytes: int) -> str:
    """Format bytes into human-readable size."""
    for unit in ["B", "KB", "MB", "GB", "TB"]:
        if size_bytes < 1024:
            return f"{size_bytes:.1f} {unit}"
        size_bytes /= 1024
    return f"{size_bytes:.1f} PB"


def check_curl():
    """Verify curl is available."""
    try:
        subprocess.run(["curl", "--version"], capture_output=True, check=True)
        return True
    except (FileNotFoundError, subprocess.CalledProcessError):
        return False


def download_dataset(name: str, info: dict, force: bool = False) -> bool:
    """Download a single dataset. Returns True on success."""
    dest = RAW_DIR / info["filename"]

    if dest.exists() and not force:
        size = format_size(dest.stat().st_size)
        print(f"  Already downloaded: {info['filename']} ({size})")
        print(f"  Use --force to re-download")
        return True

    print(f"  Downloading {info['filename']}...")
    print(f"  Source: {info['url']}")
    print(f"  Expected size: {info['size_hint']}")
    print()

    dest.parent.mkdir(parents=True, exist_ok=True)
    temp_dest = dest.with_suffix(dest.suffix + ".tmp")

    start_time = time.time()

    result = subprocess.run(
        [
            "curl",
            "-L",
            "-o", str(temp_dest),
            "--progress-bar",
            "--fail",
            "--retry", "3",
            "--retry-delay", "5",
            info["url"],
        ],
    )

    if result.returncode != 0:
        print(f"\n  ERROR: Download failed for {info['filename']}")
        if temp_dest.exists():
            temp_dest.unlink()
        return False

    # Move temp file to final destination
    temp_dest.rename(dest)

    elapsed = time.time() - start_time
    size = format_size(dest.stat().st_size)
    speed = format_size(int(dest.stat().st_size / elapsed)) if elapsed > 0 else "N/A"

    print(f"\n  Downloaded: {info['filename']} ({size}) in {elapsed:.0f}s ({speed}/s)")
    return True


def list_datasets():
    """List all available datasets and their download status."""
    print("\nAvailable Chess Datasets:")
    print("=" * 70)

    for name, info in DATASETS.items():
        dest = RAW_DIR / info["filename"]
        status = ""
        if dest.exists():
            size = format_size(dest.stat().st_size)
            status = f" [DOWNLOADED - {size}]"
        else:
            status = " [NOT DOWNLOADED]"

        print(f"\n  {name}{status}")
        print(f"    {info['description']}")
        print(f"    Size: {info['size_hint']}")
        print(f"    License: {info['license']}")
        print(f"    Source: {info['source']}")

    print()


def check_status():
    """Check download status and integrity of all datasets."""
    print("\nDownload Status:")
    print("-" * 60)

    total_size = 0
    for name, info in DATASETS.items():
        dest = RAW_DIR / info["filename"]
        if dest.exists():
            size = dest.stat().st_size
            total_size += size
            print(f"  {name:15s} : {format_size(size):>10s}  {info['filename']}")
        else:
            print(f"  {name:15s} : {'MISSING':>10s}  {info['filename']}")

    print("-" * 60)
    print(f"  {'Total':15s} : {format_size(total_size):>10s}")

    # Check processed files
    processed_dir = PROJECT_ROOT / "data" / "chess" / "processed"
    parquet_files = list(processed_dir.rglob("*.parquet"))
    if parquet_files:
        print(f"\nProcessed files ({len(parquet_files)}):")
        for f in sorted(parquet_files):
            rel = f.relative_to(PROJECT_ROOT)
            size = format_size(f.stat().st_size)
            print(f"  {rel}: {size}")
    else:
        print("\nNo processed files yet. Run:")
        print("  python scripts/process_chess_data.py")

    print()


def main():
    parser = argparse.ArgumentParser(
        description="Download chess datasets for AI training",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s                    # Download all datasets
  %(prog)s --puzzles          # Download puzzles only
  %(prog)s --evaluations      # Download evaluations only (large ~7GB)
  %(prog)s --list             # List available datasets
  %(prog)s --status           # Check what's downloaded
  %(prog)s --force            # Re-download even if files exist
        """,
    )
    parser.add_argument(
        "--evaluations", action="store_true", help="Download evaluations dataset only"
    )
    parser.add_argument(
        "--puzzles", action="store_true", help="Download puzzles dataset only"
    )
    parser.add_argument(
        "--list", action="store_true", help="List all available datasets"
    )
    parser.add_argument(
        "--status", action="store_true", help="Check download status"
    )
    parser.add_argument(
        "--force", action="store_true", help="Re-download even if files exist"
    )
    args = parser.parse_args()

    if args.list:
        list_datasets()
        return

    if args.status:
        check_status()
        return

    if not check_curl():
        print("ERROR: curl not found. Install curl or enter the nix dev shell:")
        print("  nix develop")
        sys.exit(1)

    # Determine which datasets to download
    download_both = not args.evaluations and not args.puzzles
    to_download = {}

    if download_both or args.evaluations:
        to_download["evaluations"] = DATASETS["evaluations"]
    if download_both or args.puzzles:
        to_download["puzzles"] = DATASETS["puzzles"]

    print("=" * 60)
    print("CAIVAS Chess Data Downloader")
    print("=" * 60)
    print(f"\nDownload directory: {RAW_DIR}")
    print(f"Datasets to download: {', '.join(to_download.keys())}")
    print()

    success_count = 0
    for name, info in to_download.items():
        print(f"[{name}]")
        if download_dataset(name, info, force=args.force):
            success_count += 1
        print()

    print(f"Downloads complete: {success_count}/{len(to_download)} succeeded")

    if success_count > 0:
        print("\nNext step - process the raw data:")
        print("  python scripts/process_chess_data.py")


if __name__ == "__main__":
    main()
