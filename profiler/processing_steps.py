#!/usr/bin/env python3
"""
Process raw per-worker RL profiler CSV files.

Expected input filenames:
    step_w0_raw.csv
    step_w1_raw.csv
    ...

The script creates:
    all_iterations.csv
    stage_summary.csv
    worker_summary.csv
    episode_summary.csv
    run_summary.csv

Usage:
    python process_profiler_data.py --input-dir ./raw --output-dir ./processed

Requires:
    pandas
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd


METADATA_COLUMNS = {"iteration", "episode", "worker_id"}
TOTAL_TIME_COLUMN = "total_time"


def extract_worker_id(path: Path) -> int | str:
    """Extract worker number from names such as step_w0_raw.csv."""
    match = re.search(r"_w(\d+)_raw\.csv$", path.name)
    return int(match.group(1)) if match else path.stem


def read_worker_file(path: Path) -> pd.DataFrame:
    """Read one worker file and attach its worker ID."""
    # sep=None lets pandas detect comma-, tab-, or semicolon-separated files.
    df = pd.read_csv(path, sep=None, engine="python")
    df.columns = df.columns.astype(str).str.strip()

    if "iteration" not in df.columns:
        raise ValueError(f"{path.name}: missing required 'iteration' column")

    df.insert(0, "worker_id", extract_worker_id(path))

    # Convert measurement columns to numeric; empty cells remain NaN.
    for column in df.columns:
        if column != "worker_id":
            df[column] = pd.to_numeric(df[column], errors="coerce")

    return df


def get_timing_columns(df: pd.DataFrame) -> list[str]:
    """Return timing columns, excluding identifiers."""
    excluded = METADATA_COLUMNS
    return [
        column
        for column in df.columns
        if column not in excluded
        and pd.api.types.is_numeric_dtype(df[column])
    ]


def describe_measurements(
    df: pd.DataFrame,
    group_columns: list[str],
    timing_columns: list[str],
) -> pd.DataFrame:
    """
    Produce one row per group and timing metric.

    Empty measurements are excluded from the statistics for that metric.
    """
    records = []

    grouped = (
        df.groupby(group_columns, dropna=False, sort=True)
        if group_columns
        else [((), df)]
    )

    for group_key, group in grouped:
        if not isinstance(group_key, tuple):
            group_key = (group_key,)

        group_values = dict(zip(group_columns, group_key))

        for metric in timing_columns:
            values = group[metric].dropna()
            if values.empty:
                continue

            record = {
                **group_values,
                "metric": metric,
                "count": int(values.count()),
                "total_s": values.sum(),
                "mean_s": values.mean(),
                "median_s": values.median(),
                "std_s": values.std(),
                "p95_s": values.quantile(0.95),
                "min_s": values.min(),
                "max_s": values.max(),
            }
            records.append(record)

    return pd.DataFrame(records)


def build_episode_summary(
    df: pd.DataFrame,
    timing_columns: list[str],
) -> pd.DataFrame:
    """Summarize step counts and timing measurements per worker and episode."""
    if "episode" not in df.columns:
        return pd.DataFrame(
            columns=["worker_id", "episode", "steps"]
        )

    records = []
    for (worker_id, episode), group in df.groupby(
        ["worker_id", "episode"], dropna=False, sort=True
    ):
        record = {
            "worker_id": worker_id,
            "episode": episode,
            "steps": int(group["iteration"].count()),
        }

        for metric in timing_columns:
            values = group[metric].dropna()
            record[f"{metric}_total_s"] = values.sum() if not values.empty else pd.NA
            record[f"{metric}_mean_s"] = values.mean() if not values.empty else pd.NA
            record[f"{metric}_median_s"] = values.median() if not values.empty else pd.NA

        records.append(record)

    return pd.DataFrame(records)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Aggregate raw per-worker RL profiler CSV files."
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path("."),
        help="Directory containing step_w*_raw.csv files (default: current directory).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory (default: INPUT_DIR/processed).",
    )
    args = parser.parse_args()

    input_dir = args.input_dir.expanduser().resolve()
    output_dir = (
        args.output_dir.expanduser().resolve()
        if args.output_dir
        else input_dir / "processed"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    files = sorted(input_dir.glob("step_w*_raw.csv"))
    if not files:
        raise SystemExit(
            f"No files matching 'step_w*_raw.csv' found in {input_dir}"
        )

    frames = []
    for path in files:
        try:
            frame = read_worker_file(path)
            frames.append(frame)
            print(f"Read {path.name}: {len(frame)} rows")
        except Exception as exc:
            raise SystemExit(f"Could not process {path}: {exc}") from exc

    all_data = pd.concat(frames, ignore_index=True, sort=False)

    # Sort for easier inspection and plotting. Iteration numbers are local
    # to each worker, so worker_id must be retained when plotting.
    sort_columns = ["worker_id", "iteration"]
    all_data = all_data.sort_values(sort_columns, kind="stable")
    all_data.to_csv(output_dir / "all_iterations.csv", index=False)

    timing_columns = get_timing_columns(all_data)

    # Long/tidy format: one row per metric, which is convenient for plotting.
    stage_summary = describe_measurements(
        all_data, group_columns=[], timing_columns=timing_columns
    )
    stage_summary.to_csv(output_dir / "stage_summary.csv", index=False)

    worker_summary = describe_measurements(
        all_data, group_columns=["worker_id"], timing_columns=timing_columns
    )
    worker_summary.to_csv(output_dir / "worker_summary.csv", index=False)

    episode_summary = build_episode_summary(all_data, timing_columns)
    episode_summary.to_csv(output_dir / "episode_summary.csv", index=False)

    run_summary = pd.DataFrame(
        [
            {
                "workers": all_data["worker_id"].nunique(),
                "total_steps": int(all_data["iteration"].count()),
                "worker_episode_pairs": (
                    int(all_data[["worker_id", "episode"]].dropna(subset=["episode"]).drop_duplicates().shape[0])
                    if "episode" in all_data.columns
                    else pd.NA
                ),
                "input_files": len(files),
                "total_worker_time_s": (
                    all_data[TOTAL_TIME_COLUMN].sum(min_count=1)
                    if TOTAL_TIME_COLUMN in all_data.columns
                    else pd.NA
                ),
                "mean_step_time_s": (
                    all_data[TOTAL_TIME_COLUMN].mean()
                    if TOTAL_TIME_COLUMN in all_data.columns
                    else pd.NA
                ),
            }
        ]
    )
    run_summary.to_csv(output_dir / "run_summary.csv", index=False)

    print(f"\nProcessed {len(files)} worker files.")
    print(f"Combined rows: {len(all_data)}")
    print(f"Timing columns: {', '.join(timing_columns)}")
    print(f"Output directory: {output_dir}")
    print("Created:")
    for filename in (
        "all_iterations.csv",
        "stage_summary.csv",
        "worker_summary.csv",
        "episode_summary.csv",
        "run_summary.csv",
    ):
        print(f"  - {filename}")


if __name__ == "__main__":
    main()
