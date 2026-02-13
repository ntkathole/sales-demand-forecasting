#!/usr/bin/env python3
"""
Local data generator for complete-mlops-pipeline (same data as K8s dataprep job).

Generates sales_features.parquet and store_features.parquet in the pipeline's
data/ directory so you can run the example locally (e.g. feast apply, materialize,
notebooks) without Kubernetes.

Usage:
  # From repo root or examples/complete-mlops-pipeline:
  python examples/complete-mlops-pipeline/scripts/generate_data.py

  # Or from this script's directory with DATA_DIR set:
  DATA_DIR=/path/to/data python scripts/generate_data.py

  # Optional: override config (env JSON)
  DATA_CONFIG='{"start_date": "2022-01-01", "weeks": 52, "stores": 10, "departments": 5, "seed": 42}'
"""

import os
import json
import pandas as pd
import numpy as np
from datetime import datetime, timedelta, timezone
from pathlib import Path

# Default DATA_DIR: feature_repo/data/ (so data lives under feature_repo)
_SCRIPT_DIR = Path(__file__).resolve().parent
_DEFAULT_DATA_DIR = _SCRIPT_DIR.parent / "feature_repo" / "data"

def main():
    print("🚀 Local Feature Data Generator (same as complete-mlops-pipeline)")
    print("=" * 60)

    config = json.loads(
        os.getenv(
            "DATA_CONFIG",
            '{"start_date": "2022-01-01", "weeks": 104, "stores": 45, "departments": 14, "seed": 42}',
        )
    )
    data_dir = Path(os.getenv("DATA_DIR", str(_DEFAULT_DATA_DIR)))

    np.random.seed(config.get("seed", 42))
    base_date = datetime.fromisoformat(config["start_date"]).replace(tzinfo=timezone.utc)

    MAJOR_HOLIDAYS = {
        6: "Super Bowl",
        47: "Thanksgiving",
        51: "Christmas",
        52: "New Year",
        27: "July 4th",
        36: "Labor Day",
    }

    print(f"📊 Generating: {config['weeks']} weeks × {config['stores']} stores × {config['departments']} depts")
    print(f"📁 Output: {data_dir}")

    records = []
    for week in range(config["weeks"]):
        week_date = base_date + timedelta(weeks=week)
        week_of_year = week_date.isocalendar()[1]
        month = week_date.month
        quarter = (month - 1) // 3 + 1
        day_of_month = week_date.day
        week_of_month = min(5, (day_of_month - 1) // 7 + 1)
        next_month = (week_date.replace(day=28) + timedelta(days=4)).replace(day=1)
        days_until_month_end = (next_month - week_date).days
        is_month_end = int(days_until_month_end <= 7)
        is_holiday = int(week_of_year in MAJOR_HOLIDAYS)
        days_to_holiday = 365
        for hw in MAJOR_HOLIDAYS.keys():
            days_diff = (hw - week_of_year) % 52
            if days_diff > 0:
                days_to_holiday = min(days_to_holiday, days_diff * 7)
        seasonal = 1 + 0.3 * np.sin(2 * np.pi * week_of_year / 52)
        holiday_boost = 1.5 if is_holiday else 1.0

        for store_id in range(1, config["stores"] + 1):
            store_base = 50000 + store_id * 5000
            for dept_id in range(1, config["departments"] + 1):
                dept_factor = 0.5 + dept_id * 0.2
                noise = np.random.normal(0, 2000)
                records.append({
                    "store_id": store_id,
                    "dept_id": dept_id,
                    "event_timestamp": week_date,
                    "weekly_sales": round(max(0, store_base * dept_factor * seasonal * holiday_boost + noise), 2),
                    "week_of_year": week_of_year,
                    "month": month,
                    "quarter": quarter,
                    "week_of_month": week_of_month,
                    "is_month_end": is_month_end,
                    "is_holiday": is_holiday,
                    "days_to_holiday": days_to_holiday,
                    "temperature": round(60 + 20 * np.sin(2 * np.pi * week_of_year / 52) + np.random.normal(0, 5), 1),
                    "fuel_price": round(3 + 0.5 * np.random.random(), 2),
                    "cpi": round(220 + week * 0.1, 1),
                    "unemployment": round(5 + np.random.normal(0, 0.5), 1),
                })

    data_dir.mkdir(parents=True, exist_ok=True)

    print("📦 Building DataFrame and sorting for fast PIT joins...")
    sales_df = pd.DataFrame(records)
    sales_df = sales_df.sort_values(["store_id", "dept_id", "event_timestamp"]).reset_index(drop=True)

    print("⏱️  Computing lag features...")
    for lag in [1, 2, 4, 8]:
        sales_df[f"lag_{lag}"] = sales_df.groupby(["store_id", "dept_id"])["weekly_sales"].shift(lag)

    print("📈 Computing rolling statistics...")
    grouped = sales_df.groupby(["store_id", "dept_id"])["weekly_sales"]
    sales_df["rolling_mean_4w"] = grouped.transform(lambda x: x.rolling(4, min_periods=1).mean())
    sales_df["rolling_std_4w"] = grouped.transform(lambda x: x.rolling(4, min_periods=2).std())
    sales_df["sales_vs_avg"] = sales_df["weekly_sales"] / sales_df["rolling_mean_4w"].replace(0, 1)
    sales_df["rolling_std_4w"] = sales_df["rolling_std_4w"].fillna(0)
    sales_df["sales_vs_avg"] = sales_df["sales_vs_avg"].fillna(1.0)
    for lag in [1, 2, 4, 8]:
        sales_df[f"lag_{lag}"] = sales_df[f"lag_{lag}"].fillna(sales_df["rolling_mean_4w"])
    sales_df = sales_df.fillna(0)

    valid_rows = len(sales_df[sales_df["lag_8"] > 0])
    print(f"   Valid training rows (with 8-week history): {valid_rows:,} ({100*valid_rows/len(sales_df):.1f}%)")

    print("💾 Saving parquet files...")
    sales_df.to_parquet(data_dir / "sales_features.parquet", index=False)
    training_df = sales_df.rename(columns={"event_timestamp": "date"})
    training_df.to_parquet(data_dir / "features.parquet", index=False)
    entities_df = sales_df[["store_id", "dept_id", "event_timestamp"]].rename(columns={"event_timestamp": "date"})
    entities_df.to_parquet(data_dir / "entities.parquet", index=False)

    stores_records = []
    for store_id in range(1, config["stores"] + 1):
        for dept_id in range(1, config["departments"] + 1):
            stores_records.append({
                "store_id": store_id,
                "dept_id": dept_id,
                "event_timestamp": base_date,
                "store_type": ["A", "B", "C"][store_id % 3],
                "store_size": 100000 + store_id * 10000,
                "region": f"region_{(store_id - 1) // 15 + 1}",
            })
    stores_df = pd.DataFrame(stores_records)
    stores_df.to_parquet(data_dir / "store_features.parquet", index=False)

    print("")
    print("=" * 60)
    print(f"✅ Generated {len(sales_df):,} sales records")
    print(f"   Stores: {config['stores']}, Departments: {config['departments']}")
    print(f"   Files: {data_dir}/")
    print("   - sales_features.parquet")
    print("   - store_features.parquet")
    print("   - features.parquet, entities.parquet")
    print("")
    print("Next: cd feature_repo && feast apply  (data is in feature_repo/data/)")


if __name__ == "__main__":
    main()
