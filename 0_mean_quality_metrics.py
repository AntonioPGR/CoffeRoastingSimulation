"""Evaluation Summary: Aggregate per-gas-pair quality metrics into per-horizon means.

Reads the detailed `*_Always.csv`, `*_Mostly.csv`, and `*_DTW.csv` tables produced by
`0_quality_metrics.py` and averages each model's score across all `gas_comparison`
pairs for every `(weight, input_output)` combination.

Outputs: `_METRICS/<metric_file_stem>_Mean.csv` (9 summary CSV files).
"""

from pathlib import Path

import pandas as pd

METRICS_DIR = Path("_METRICS")
GROUP_COLUMNS = ["weight", "input_output"]
MODEL_COLUMNS = ["RandomForest", "Ridge", "XGBoost", "LSTM", "DNN"]
METRIC_FILES = [
    "Retroalimentado_Gas_Always.csv",
    "Retroalimentado_Gas_DTW.csv",
    "Retroalimentado_Gas_Mostly.csv",
    "Sintetico_Always.csv",
    "Sintetico_DTW.csv",
    "Sintetico_Mostly.csv",
    "Sintetico_Smooth_Always.csv",
    "Sintetico_Smooth_DTW.csv",
    "Sintetico_Smooth_Mostly.csv",
]


def main() -> None:
    for filename in METRIC_FILES:
        input_path = METRICS_DIR / filename
        if not input_path.exists():
            continue

        metrics = pd.read_csv(input_path)
        present_models = [col for col in MODEL_COLUMNS if col in metrics.columns]
        required_columns = [*GROUP_COLUMNS, "gas_comparison"]
        missing_columns = [col for col in required_columns if col not in metrics.columns]
        if missing_columns:
            raise ValueError(f"{input_path} is missing columns: {missing_columns}")

        # Average across all gas_comparison pairs for each (weight, input_output) setting.
        means = metrics.groupby(GROUP_COLUMNS, as_index=False, sort=False)[present_models].mean()
        output_path = input_path.with_name(f"{input_path.stem}_Mean.csv")
        means.to_csv(output_path, index=False)
        print(f"Saved {output_path} ({len(means)} rows, models={present_models})", flush=True)


if __name__ == "__main__":
    main()
