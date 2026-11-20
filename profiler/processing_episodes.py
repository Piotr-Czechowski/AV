#!/usr/bin/env python3
"""
Process raw per-worker episode-profiler CSV files.

Expected input filenames:
    episode_w0_raw.csv
    episode_w1_raw.csv
    ...

Expected columns include:
    iteration, episode, total_time,
    state_processing, neural_network_computation,
    simulation_interaction, transition_processing,
    step_overhead, model_update

The script creates:
    all_episode_iterations.csv
    stage_summary.csv
    worker_summary.csv
    episode_summary.csv
    run_summary.csv

Usage:
    python process_episode_profiler_data.py --input-dir ./raw --output-dir ./processed

Requires:
    pandas
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd


METADATA_COLUMNS = {"iteration", "episode", "worker_id"}

# Keep this order in the summary output.
PREFERRED_TIMING_COLUMNS = [
    "total_time",
    "state_processing",
    "neural_network_computation",
    "simulation_interaction",
    "transition_processing",
    "step_overhead",
    "model_update",
]


def extract_worker_id(path: Path) -> int | str:
    """Extract worker number from names such as episode_w0_raw.csv."""
    match = re.search(r"_w(\d+)_raw\.csv$", path.name)
    return int(match.group(1)) if match else path.stem


def read_worker_file(path: Path) -> pd.DataFrame:
    """Read one worker file and attach its worker ID."""
    # sep=None lets pandas detect comma-, tab-, or semicolon-separated files.
    df = pd.read_csv(path, sep=None, engine="python")
    df.columns = df.columns.astype(str).str.strip()

    required_columns = {"iteration", "episode"}
    missing = required_columns - set(df.columns)
    if missing:
        raise ValueError(
            f"{path.name}: missing required column(s): {', '.join(sorted(missing))}"
        )

    if "worker_id" in df.columns:
        df = df.drop(columns=["worker_id"])

    df.insert(0, "worker_id", extract_worker_id(path))

    # Convert all data columns to numeric. Empty timing cells remain NaN,
    # so missing measurements (for example model_update) are not treated as 0.
    for column in df.columns:
        if column != "worker_id":
            df[column] = pd.to_numeric(df[column], errors="coerce")

    return df


def get_timing_columns(df: pd.DataFrame) -> list[str]:
    """Return timing columns, excluding identifiers."""
    available = [
        column
        for column in df.columns
        if column not in METADATA_COLUMNS
        and pd.api.types.is_numeric_dtype(df[column])
    ]

    ordered = [c for c in PREFERRED_TIMING_COLUMNS if c in available]
    extras = [c for c in available if c not in ordered]
    return ordered + extras


def describe_measurements(
    df: pd.DataFrame,
    group_columns: list[str],
    timing_columns: list[str],
) -> pd.DataFrame:
    """
    Produce one row per group and timing metric.

    NaN values are excluded separately for each metric.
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

            records.append({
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
            })

    return pd.DataFrame(records)


def build_episode_summary(
    df: pd.DataFrame,
    timing_columns: list[str],
) -> pd.DataFrame:
    """Summarize iteration counts and timing measurements per worker/episode."""
    records = []

    for (worker_id, episode), group in df.groupby(
        ["worker_id", "episode"], dropna=False, sort=True
    ):
        record = {
            "worker_id": worker_id,
            "episode": episode,
            "iterations": int(group["iteration"].count()),
        }

        for metric in timing_columns:
            values = group[metric].dropna()

            # Keep missing metrics empty rather than recording them as zero.
            record[f"{metric}_total_s"] = (
                values.sum() if not values.empty else pd.NA
            )
            record[f"{metric}_mean_s"] = (
                values.mean() if not values.empty else pd.NA
            )
            record[f"{metric}_median_s"] = (
                values.median() if not values.empty else pd.NA
            )

        records.append(record)

    return pd.DataFrame(records)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Aggregate raw per-worker episode-profiler CSV files."
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path("."),
        help="Directory containing episode_w*_raw.csv files (default: current directory).",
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

    files = sorted(input_dir.glob("episode_w*_raw.csv"))
    if not files:
        raise SystemExit(
            f"No files matching 'episode_w*_raw.csv' found in {input_dir}"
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

    # Iteration numbers are local to each worker, so retain worker_id.
    all_data = all_data.sort_values(
        ["worker_id", "episode", "iteration"], kind="stable"
    )
    all_data.to_csv(output_dir / "all_episode_iterations.csv", index=False)

    timing_columns = get_timing_columns(all_data)

    # Overall statistics: one row per timing metric.
    stage_summary = describe_measurements(
        all_data, group_columns=[], timing_columns=timing_columns
    )
    stage_summary.to_csv(output_dir / "stage_summary.csv", index=False)

    # Statistics separated by worker.
    worker_summary = describe_measurements(
        all_data, group_columns=["worker_id"], timing_columns=timing_columns
    )
    worker_summary.to_csv(output_dir / "worker_summary.csv", index=False)

    # One row per worker and episode, with sums and averages for each metric.
    episode_summary = build_episode_summary(all_data, timing_columns)
    episode_summary.to_csv(output_dir / "episode_summary.csv", index=False)

    # One row per worker/episode pair is one observed episode.
    run_summary = pd.DataFrame([{
        "workers": all_data["worker_id"].nunique(),
        "total_episodes": int(
            all_data[["worker_id", "episode"]]
            .dropna(subset=["episode"])
            .drop_duplicates()
            .shape[0]
        ),
        "total_iterations": int(all_data["iteration"].count()),
        "input_files": len(files),
        "total_time_s": (
            all_data["total_time"].sum(min_count=1)
            if "total_time" in all_data.columns
            else pd.NA
        ),
        "mean_iteration_time_s": (
            all_data["total_time"].mean()
            if "total_time" in all_data.columns
            else pd.NA
        ),
    }])
    run_summary.to_csv(output_dir / "run_summary.csv", index=False)

    print(f"\nProcessed {len(files)} worker files.")
    print(f"Combined rows: {len(all_data)}")
    print(f"Timing columns: {', '.join(timing_columns)}")
    print(f"Output directory: {output_dir}")
    print("Created:")
    for filename in (
        "all_episode_iterations.csv",
        "stage_summary.csv",
        "worker_summary.csv",
        "episode_summary.csv",
        "run_summary.csv",
    ):
        print(f"  - {filename}")


if __name__ == "__main__":
    main()
