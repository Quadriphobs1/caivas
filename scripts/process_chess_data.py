#!/usr/bin/env python3
"""
Chess Data Processing Script for CAIVAS

Processes raw Lichess datasets into structured Parquet files suitable for
training chess AI models (both transformer and CNN/ResNet architectures).

Datasets processed:
  1. Lichess Position Evaluations (342M positions with Stockfish evals)
  2. Lichess Puzzles (5.68M tactical puzzles with solutions)

Usage:
  python scripts/process_chess_data.py                    # Process all datasets
  python scripts/process_chess_data.py --evaluations      # Process evaluations only
  python scripts/process_chess_data.py --puzzles          # Process puzzles only
  python scripts/process_chess_data.py --max-rows 100000  # Limit rows (for testing)
  python scripts/process_chess_data.py --download         # Download raw data first

Output structure:
  data/chess/processed/
    evaluations/
      train.parquet    # 90% split - FEN, eval, best_move, depth, pv
      val.parquet      # 10% split
    puzzles/
      train.parquet    # 90% split - FEN, moves, rating, themes
      val.parquet      # 10% split
"""

import argparse
import csv
import io
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "chess" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "chess" / "processed"
EVAL_RAW = RAW_DIR / "lichess_db_eval.jsonl.zst"
PUZZLE_RAW = RAW_DIR / "lichess_db_puzzle.csv.zst"

# Download URLs
EVAL_URL = "https://database.lichess.org/lichess_db_eval.jsonl.zst"
PUZZLE_URL = "https://database.lichess.org/lichess_db_puzzle.csv.zst"

# Processing config
BATCH_SIZE = 100_000
TRAIN_RATIO = 0.9
RANDOM_SEED = 42


def check_zstd():
    """Verify zstd CLI is available."""
    try:
        subprocess.run(["zstd", "--version"], capture_output=True, check=True)
        return True
    except (FileNotFoundError, subprocess.CalledProcessError):
        return False


def download_file(url: str, dest: Path):
    """Download a file with progress using curl."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        size_mb = dest.stat().st_size / (1024 * 1024)
        print(f"  Already exists: {dest.name} ({size_mb:.1f} MB)")
        return

    print(f"  Downloading {dest.name}...")
    result = subprocess.run(
        ["curl", "-L", "-o", str(dest), url, "--progress-bar"],
        capture_output=False,
    )
    if result.returncode != 0:
        print(f"  ERROR: Failed to download {url}")
        sys.exit(1)

    size_mb = dest.stat().st_size / (1024 * 1024)
    print(f"  Downloaded: {size_mb:.1f} MB")


def stream_zst_lines(filepath: Path):
    """Stream lines from a zstd-compressed file using zstd CLI."""
    proc = subprocess.Popen(
        ["zstd", "-d", "--stdout", str(filepath)],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    )
    for line in io.TextIOWrapper(proc.stdout, encoding="utf-8"):
        yield line.rstrip("\n")
    proc.wait()


def process_evaluations(max_rows: int | None = None):
    """
    Process Lichess position evaluations into structured Parquet.

    Input format (JSONL):
      {"fen": "...", "evals": [{"pvs": [{"cp": -28, "line": "d7d5 c2c4 ..."}],
       "knodes": 13683, "depth": 36}]}

    Output columns:
      - fen: Board position in FEN notation
      - eval_cp: Centipawn evaluation (positive = white advantage)
      - eval_mate: Mate-in-N (null if not a forced mate)
      - best_move: Best move in UCI notation
      - depth: Search depth
      - pv_line: Principal variation (best move sequence)
      - knodes: Thousands of nodes searched
    """
    if not EVAL_RAW.exists():
        print(f"ERROR: {EVAL_RAW} not found. Run with --download first.")
        return

    out_dir = PROCESSED_DIR / "evaluations"
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Processing evaluations from {EVAL_RAW.name}...")

    rows = []
    total = 0
    start_time = time.time()

    for line in stream_zst_lines(EVAL_RAW):
        if not line:
            continue

        try:
            entry = json.loads(line)
        except json.JSONDecodeError:
            continue

        fen = entry.get("fen", "")
        evals = entry.get("evals", [])

        if not evals:
            continue

        # Take the deepest evaluation available
        best_eval = max(evals, key=lambda e: e.get("depth", 0))
        pvs = best_eval.get("pvs", [])

        if not pvs:
            continue

        # Primary variation (engine's top choice)
        pv = pvs[0]
        pv_line = pv.get("line", "")
        best_move = pv_line.split()[0] if pv_line else ""

        eval_cp = pv.get("cp")
        eval_mate = pv.get("mate")

        rows.append({
            "fen": fen,
            "eval_cp": eval_cp,
            "eval_mate": eval_mate,
            "best_move": best_move,
            "depth": best_eval.get("depth", 0),
            "pv_line": pv_line,
            "knodes": best_eval.get("knodes", 0),
        })

        total += 1

        if total % BATCH_SIZE == 0:
            elapsed = time.time() - start_time
            rate = total / elapsed
            print(f"  Processed {total:,} positions ({rate:,.0f} pos/s)")

        if max_rows and total >= max_rows:
            break

    if not rows:
        print("  No evaluation data found!")
        return

    elapsed = time.time() - start_time
    print(f"  Total: {total:,} positions in {elapsed:.1f}s")

    # Convert to DataFrame and split
    df = pd.DataFrame(rows)

    # Cast types for efficiency
    df["eval_cp"] = df["eval_cp"].astype("Int32")  # nullable int
    df["eval_mate"] = df["eval_mate"].astype("Int16")
    df["depth"] = df["depth"].astype("int16")
    df["knodes"] = df["knodes"].astype("int32")

    _write_train_val_split(df, out_dir, "evaluations")


def process_puzzles(max_rows: int | None = None):
    """
    Process Lichess puzzles into structured Parquet.

    Input format (CSV):
      PuzzleId,FEN,Moves,Rating,RatingDeviation,Popularity,NbPlays,Themes,GameUrl,OpeningTags

    Output columns:
      - puzzle_id: Unique puzzle identifier
      - fen: Starting position in FEN notation
      - moves: Solution moves in UCI notation (space-separated)
      - first_move: The opponent's last move (setup move)
      - solution: The correct response moves (after the setup move)
      - rating: Puzzle difficulty rating (Glicko-2)
      - rating_deviation: Rating uncertainty
      - popularity: Puzzle popularity score (-100 to 100)
      - nb_plays: Number of times played
      - themes: Space-separated tactical themes
      - opening_tags: Opening classification
    """
    if not PUZZLE_RAW.exists():
        print(f"ERROR: {PUZZLE_RAW} not found. Run with --download first.")
        return

    out_dir = PROCESSED_DIR / "puzzles"
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Processing puzzles from {PUZZLE_RAW.name}...")

    rows = []
    total = 0
    start_time = time.time()

    lines_iter = stream_zst_lines(PUZZLE_RAW)

    # First line is the header
    header_line = next(lines_iter, None)
    if header_line is None:
        print("  ERROR: Empty puzzle file")
        return

    for line in lines_iter:
        if not line:
            continue

        # Parse CSV line
        reader = csv.reader(io.StringIO(line))
        try:
            fields = next(reader)
        except StopIteration:
            continue

        if len(fields) < 9:
            continue

        puzzle_id = fields[0]
        fen = fields[1]
        moves = fields[2]
        rating = int(fields[3]) if fields[3] else 0
        rating_dev = int(fields[4]) if fields[4] else 0
        popularity = int(fields[5]) if fields[5] else 0
        nb_plays = int(fields[6]) if fields[6] else 0
        themes = fields[7]
        opening_tags = fields[9] if len(fields) > 9 else ""

        # Split moves: first move is the setup, rest is the solution
        move_list = moves.split()
        first_move = move_list[0] if move_list else ""
        solution = " ".join(move_list[1:]) if len(move_list) > 1 else ""

        rows.append({
            "puzzle_id": puzzle_id,
            "fen": fen,
            "moves": moves,
            "first_move": first_move,
            "solution": solution,
            "rating": rating,
            "rating_deviation": rating_dev,
            "popularity": popularity,
            "nb_plays": nb_plays,
            "themes": themes,
            "opening_tags": opening_tags,
        })

        total += 1

        if total % 500_000 == 0:
            elapsed = time.time() - start_time
            rate = total / elapsed
            print(f"  Processed {total:,} puzzles ({rate:,.0f} puz/s)")

        if max_rows and total >= max_rows:
            break

    if not rows:
        print("  No puzzle data found!")
        return

    elapsed = time.time() - start_time
    print(f"  Total: {total:,} puzzles in {elapsed:.1f}s")

    df = pd.DataFrame(rows)
    df["rating"] = df["rating"].astype("int16")
    df["rating_deviation"] = df["rating_deviation"].astype("int16")
    df["popularity"] = df["popularity"].astype("int8")
    df["nb_plays"] = df["nb_plays"].astype("int32")

    _write_train_val_split(df, out_dir, "puzzles")


def _write_train_val_split(df: pd.DataFrame, out_dir: Path, name: str):
    """Shuffle and split a DataFrame into train/val Parquet files."""
    rng = np.random.default_rng(RANDOM_SEED)
    indices = rng.permutation(len(df))
    split_idx = int(len(df) * TRAIN_RATIO)

    train_df = df.iloc[indices[:split_idx]].reset_index(drop=True)
    val_df = df.iloc[indices[split_idx:]].reset_index(drop=True)

    train_path = out_dir / "train.parquet"
    val_path = out_dir / "val.parquet"

    train_df.to_parquet(train_path, engine="pyarrow", compression="zstd")
    val_df.to_parquet(val_path, engine="pyarrow", compression="zstd")

    train_mb = train_path.stat().st_size / (1024 * 1024)
    val_mb = val_path.stat().st_size / (1024 * 1024)

    print(f"  Written {name}:")
    print(f"    train.parquet: {len(train_df):,} rows ({train_mb:.1f} MB)")
    print(f"    val.parquet:   {len(val_df):,} rows ({val_mb:.1f} MB)")


def print_sample(parquet_path: Path, n: int = 3):
    """Print sample rows from a Parquet file."""
    if not parquet_path.exists():
        return
    df = pd.read_parquet(parquet_path)
    print(f"\n  Sample from {parquet_path.name} ({len(df):,} total rows):")
    print(df.head(n).to_string(index=False))
    print()


def main():
    parser = argparse.ArgumentParser(
        description="Process chess datasets for AI training"
    )
    parser.add_argument(
        "--download", action="store_true", help="Download raw datasets first"
    )
    parser.add_argument(
        "--evaluations", action="store_true", help="Process evaluations only"
    )
    parser.add_argument(
        "--puzzles", action="store_true", help="Process puzzles only"
    )
    parser.add_argument(
        "--max-rows",
        type=int,
        default=None,
        help="Max rows to process per dataset (for testing)",
    )
    parser.add_argument(
        "--sample", action="store_true", help="Print sample rows from processed files"
    )
    args = parser.parse_args()

    # If neither flag is set, process both
    process_both = not args.evaluations and not args.puzzles

    if not check_zstd():
        print("ERROR: zstd CLI not found. Install it or enter the nix dev shell:")
        print("  nix develop")
        sys.exit(1)

    print("=" * 60)
    print("CAIVAS Chess Data Processor")
    print("=" * 60)

    if args.download:
        print("\n[1/2] Downloading datasets...")
        if process_both or args.evaluations:
            download_file(EVAL_URL, EVAL_RAW)
        if process_both or args.puzzles:
            download_file(PUZZLE_URL, PUZZLE_RAW)

    if args.sample:
        print("\nSample data from processed files:")
        for subdir in ["evaluations", "puzzles"]:
            for split in ["train", "val"]:
                p = PROCESSED_DIR / subdir / f"{split}.parquet"
                print_sample(p)
        return

    max_label = f" (max {args.max_rows:,})" if args.max_rows else ""

    if process_both or args.evaluations:
        print(f"\n[Evaluations] Processing position evaluations{max_label}...")
        process_evaluations(max_rows=args.max_rows)

    if process_both or args.puzzles:
        print(f"\n[Puzzles] Processing tactical puzzles{max_label}...")
        process_puzzles(max_rows=args.max_rows)

    print("\nDone! Processed files are in:")
    print(f"  {PROCESSED_DIR}/")

    # Print summary of all output files
    print("\nOutput files:")
    for f in sorted(PROCESSED_DIR.rglob("*.parquet")):
        size_mb = f.stat().st_size / (1024 * 1024)
        rel = f.relative_to(PROJECT_ROOT)
        df = pd.read_parquet(f)
        print(f"  {rel}: {len(df):,} rows ({size_mb:.1f} MB)")


if __name__ == "__main__":
    main()
