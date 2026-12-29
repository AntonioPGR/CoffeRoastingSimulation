"""Evaluation (Accuracy): Compute MAE and RMSE for Real and Retroalimentado experiments.

For each experiment (`Real`, `Retroalimentado`), batch weight, and `(input, output)`
horizon, this script reads every per-roast prediction CSV in `_RESULTS/`, computes
per-roast MAE and RMSE against the `real` bean temperature curve, and averages those
errors across all roasts in that configuration.

Outputs:
  - `_METRICS/Real_MAE.csv`, `_METRICS/Real_RMSE.csv`
  - `_METRICS/Retroalimentado_MAE.csv`, `_METRICS/Retroalimentado_RMSE.csv`
"""

from pathlib import Path

import pandas as pd
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

RESULTS_DIR = Path("_RESULTS")
OUTPUT_DIR = Path("_METRICS")

EXPERIMENT_TYPES = ["Real", "Retroalimentado"]
WEIGHTS = ["0.25", "0.5", "1.0", "2.0"]
INOUTS = [
    (10, 1),
    (10, 10),
    (20, 10),
    (20, 20),
    (30, 30),
    (30, 60),
    (60, 30),
    (60, 60),
]
MODELS = ["RandomForest", "Ridge", "XGBoost", "LSTM", "DNN"]


def main() -> None:
    OUTPUT_DIR.mkdir(exist_ok=True)

    for experiment_type in EXPERIMENT_TYPES:
        mae_rows = []
        rmse_rows = []

        for weight in WEIGHTS:
            for input_size, output_size in INOUTS:
                directory = (
                    RESULTS_DIR
                    / experiment_type
                    / f"weight_{weight}"
                    / f"in_{input_size}_out_{output_size}"
                )
                if not directory.exists():
                    continue

                files = sorted(directory.glob("*.csv"))
                if not files:
                    continue

                model_maes: dict[str, list[float]] = {model: [] for model in MODELS}
                model_rmses: dict[str, list[float]] = {model: [] for model in MODELS}

                for file_path in files:
                    df = pd.read_csv(file_path)
                    if "real" not in df.columns:
                        continue

                    real = df["real"]
                    for model in MODELS:
                        if model not in df.columns:
                            continue
                        predicted = df[model]
                        model_maes[model].append(mean_absolute_error(real, predicted))
                        model_rmses[model].append(root_mean_squared_error(real, predicted))

                # Average per-roast errors across all evaluated test roasts.
                mae_means = {
                    model: sum(vals) / len(vals) if vals else None
                    for model, vals in model_maes.items()
                }
                rmse_means = {
                    model: sum(vals) / len(vals) if vals else None
                    for model, vals in model_rmses.items()
                }

                row_key = {"weight": weight, "input_output": f"{input_size}_{output_size}"}
                mae_rows.append({**row_key, **mae_means})
                rmse_rows.append({**row_key, **rmse_means})

        columns = ["weight", "input_output", *MODELS]
        pd.DataFrame(mae_rows, columns=columns).to_csv(
            OUTPUT_DIR / f"{experiment_type}_MAE.csv", index=False
        )
        pd.DataFrame(rmse_rows, columns=columns).to_csv(
            OUTPUT_DIR / f"{experiment_type}_RMSE.csv", index=False
        )
        print(
            f"Saved {experiment_type}_MAE.csv and {experiment_type}_RMSE.csv ({len(mae_rows)} rows)",
            flush=True,
        )


if __name__ == "__main__":
    main()
