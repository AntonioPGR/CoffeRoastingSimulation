"""Evaluation (Physical Consistency): Compute Always, Mostly, and DTW metrics for gas-sweep experiments.

Evaluates whether counterfactual gas-sweep simulations (`Retroalimentado_Gas`,
`Sintetico`, `Sintetico_Smooth`) respect physical monotonicity—i.e., higher constant
burner gas must produce higher simulated bean temperatures across gas levels 10%..100%
(evaluated strictly on the predicted portion `[input_size:]`, excluding the shared seed):

  - Always (%): Percentage of test roasts where `T(g_low) < T(g_high)` holds at EVERY
    predicted timestep (computed across all 45 ordered pairs `g_low < g_high`).
  - Mostly (%): Percentage of test roasts where `T(g_low) < T(g_high)` holds for at
    least 50% of predicted timesteps (across all 45 ordered pairs).
  - DTW: Mean path-normalized L1 FastDTW distance (`distance / len(path)`) between
    adjacent gas levels `(10, 20), (20, 30), ..., (90, 100)`, measuring separation
    smoothness between consecutive gas settings.

Outputs (per experiment `<exp>`):
  - `_METRICS/<exp>_Always.csv`
  - `_METRICS/<exp>_Mostly.csv`
  - `_METRICS/<exp>_DTW.csv`
"""

import argparse
from pathlib import Path

import pandas as pd
from fastdtw import fastdtw

OUTPUT_DIR = Path("_METRICS")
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
GAS_LEVELS = list(range(10, 101, 10))


def save_metric(rows: list[dict], value_column: str, filename: str) -> None:
    """Pivot long-format metric records into wide model columns and save as CSV."""
    if not rows:
        return
    result = pd.DataFrame(rows)
    result = result.pivot(
        index=["weight", "input_output", "gas_comparison"],
        columns="model",
        values=value_column,
    ).reset_index()
    result.columns.name = None
    result = result.reindex(columns=["weight", "input_output", "gas_comparison", *MODELS])
    result.to_csv(OUTPUT_DIR / filename, index=False)
    print(f"Saved {OUTPUT_DIR / filename} ({len(result)} rows)", flush=True)


def evaluate_experiment(exp_type: str) -> None:
    """Compute Always, Mostly, and DTW metrics across all weights/models/horizons for one experiment."""
    data_dir = Path("_RESULTS") / exp_type
    if not data_dir.exists():
        print(f"Skipping {exp_type}: {data_dir} not found", flush=True)
        return

    is_synthetic = exp_type in ("Sintetico", "Sintetico_Smooth")
    always_results: list[dict] = []
    mostly_results: list[dict] = []
    dtw_results: list[dict] = []

    # All 45 ordered pairs (g_low, g_high) with g_low < g_high.
    gas_comparisons = {
        gas: [higher_gas for higher_gas in GAS_LEVELS if higher_gas > gas]
        for gas in GAS_LEVELS[:-1]
    }
    required_columns = [f"gas_{gas}" for gas in GAS_LEVELS]

    for weight in WEIGHTS:
        weight_folder = f"weight_{weight}_synthetic" if is_synthetic else f"weight_{weight}"
        for model in MODELS:
            for input_size, output_size in INOUTS:
                directory = data_dir / weight_folder / model / f"in_{input_size}_out_{output_size}"
                if not directory.exists():
                    continue
                files = sorted(directory.glob("*.csv"))
                if not files:
                    continue

                always_counts = {
                    (gas, higher_gas): 0
                    for gas, higher_levels in gas_comparisons.items()
                    for higher_gas in higher_levels
                }
                mostly_counts = always_counts.copy()
                dtw_distances: dict[tuple[int, int], list[float]] = {
                    (gas, gas + 10): [] for gas in GAS_LEVELS[:-1]
                }
                total_series = 0

                for file_path in files:
                    df = pd.read_csv(file_path)
                    if not all(col in df.columns for col in required_columns):
                        continue

                    # Exclude the initial `input_size` ground-truth seed window.
                    curves = {gas: df[f"gas_{gas}"].to_numpy()[input_size:] for gas in GAS_LEVELS}
                    if not len(curves[GAS_LEVELS[0]]):
                        continue

                    total_series += 1

                    # Pairwise monotonicity checks (Always = 100% of steps, Mostly >= 50% of steps).
                    for gas, higher_levels in gas_comparisons.items():
                        lower_curve = curves[gas]
                        for higher_gas in higher_levels:
                            correct = lower_curve < curves[higher_gas]
                            comparison = (gas, higher_gas)
                            always_counts[comparison] += int(correct.all())
                            mostly_counts[comparison] += int(correct.mean() >= 0.5)

                    # Adjacent-step separation via path-normalized L1 FastDTW.
                    for gas in GAS_LEVELS[:-1]:
                        distance, path = fastdtw(curves[gas], curves[gas + 10], dist=1)
                        if path:
                            dtw_distances[(gas, gas + 10)].append(distance / len(path))

                input_output = f"{input_size}_{output_size}"
                for comparison in always_counts:
                    gas_comparison = f"{comparison[0]}_{comparison[1]}"
                    always_results.append(
                        {
                            "weight": weight,
                            "input_output": input_output,
                            "gas_comparison": gas_comparison,
                            "model": model,
                            "always_correct_pct": (
                                always_counts[comparison] / total_series * 100
                                if total_series
                                else None
                            ),
                        }
                    )
                    mostly_results.append(
                        {
                            "weight": weight,
                            "input_output": input_output,
                            "gas_comparison": gas_comparison,
                            "model": model,
                            "mostly_correct_pct": (
                                mostly_counts[comparison] / total_series * 100
                                if total_series
                                else None
                            ),
                        }
                    )

                for comparison, distances in dtw_distances.items():
                    dtw_results.append(
                        {
                            "weight": weight,
                            "input_output": input_output,
                            "gas_comparison": f"{comparison[0]}_{comparison[1]}",
                            "model": model,
                            "dtw_mean_distance": (
                                sum(distances) / len(distances) if distances else None
                            ),
                        }
                    )

                print(
                    f"[{exp_type}] weight={weight}, model={model}, in_out={input_output}: "
                    f"{total_series}/{len(files)} series",
                    flush=True,
                )

    save_metric(always_results, "always_correct_pct", f"{exp_type}_Always.csv")
    save_metric(mostly_results, "mostly_correct_pct", f"{exp_type}_Mostly.csv")
    save_metric(dtw_results, "dtw_mean_distance", f"{exp_type}_DTW.csv")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compute Always, Mostly, and DTW quality metrics across gas-sweep experiments"
    )
    parser.add_argument(
        "--types",
        nargs="+",
        default=["Retroalimentado_Gas", "Sintetico", "Sintetico_Smooth"],
        choices=["Retroalimentado_Gas", "Sintetico", "Sintetico_Smooth"],
    )
    args = parser.parse_args()

    OUTPUT_DIR.mkdir(exist_ok=True)
    for exp_type in args.types:
        evaluate_experiment(exp_type)


if __name__ == "__main__":
    main()
