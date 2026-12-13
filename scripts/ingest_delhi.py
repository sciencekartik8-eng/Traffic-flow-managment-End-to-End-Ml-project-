"""
Ingest raw 1-second IIT Delhi daily CSV files into a 15-minute interim parquet.

Runnable from the project root using relative paths (`python scripts/ingest_delhi.py`)
or imported via `ingest_raw_csvs(...)`.
"""

import argparse
from pathlib import Path
from typing import Optional
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = PROJECT_ROOT / "data" / "external" / "DelhiTrafficDensityDataset"
DEFAULT_OUTPUT_FILE = PROJECT_ROOT / "data" / "interim" / "reproduced" / "delhi_15min_density.parquet"


def ingest_raw_csvs(
    data_dir: Path = DEFAULT_DATA_DIR,
    output_file: Path = DEFAULT_OUTPUT_FILE,
    resample_interval: str = "15min",
    start_time: str = "07:00",
    end_time: str = "21:45",
) -> pd.DataFrame:
    """Read all daily 1s CSVs, convert EpochTime to IST, resample, and aggregate approaches."""
    csv_files = sorted(list(data_dir.glob("**/*.csv")))
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found under {data_dir}")

    print(f"Found {len(csv_files)} daily CSV files to process in {data_dir}.")
    daily_frames = []

    for f in csv_files:
        df = pd.read_csv(f)
        df["datetime"] = (
            pd.to_datetime(df["EpochTime"], unit="s", utc=True)
            .dt.tz_convert("Asia/Kolkata")
            .dt.tz_localize(None)
        )
        df = df.set_index("datetime").drop(columns=["EpochTime"]).sort_index()
        df_15min = df.resample(resample_interval).mean().between_time(start_time, end_time)
        daily_frames.append(df_15min)

    full_df = pd.concat(daily_frames).sort_index()
    full_df["Approach1_Queue"] = (full_df["QueueDensity1"] + full_df["QueueDensity2"]) / 2.0
    full_df["Approach1_Stop"] = (full_df["StopDensity1"] + full_df["StopDensity2"]) / 2.0
    full_df["Approach2_Queue"] = (full_df["QueueDensity3"] + full_df["QueueDensity4"]) / 2.0
    full_df["Approach2_Stop"] = (full_df["StopDensity3"] + full_df["StopDensity4"]) / 2.0
    full_df["Approach3_Queue"] = (full_df["QueueDensity5"] + full_df["QueueDensity6"]) / 2.0
    full_df["Approach3_Stop"] = (full_df["StopDensity5"] + full_df["StopDensity6"]) / 2.0

    output_file.parent.mkdir(parents=True, exist_ok=True)
    full_df.to_parquet(output_file)

    print("--- Ingestion Summary ---")
    print(f"Saved file to: {output_file}")
    print(f"Full dataset shape: {full_df.shape}")
    print(f"Date range: {full_df.index.min()} to {full_df.index.max()}")
    return full_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest raw 1s Delhi traffic CSVs to 15m parquet.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_FILE)
    args = parser.parse_args()
    ingest_raw_csvs(data_dir=args.data_dir, output_file=args.output)


if __name__ == "__main__":
    main()
