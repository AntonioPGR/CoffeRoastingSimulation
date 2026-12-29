"""Experiment 4 (Sintetico): Closed-loop gas sweep using models trained on synthetic gas-scaled roasts.

Methodology:
  - Dataset: Formatted synthetic roasts (`_DADOS/weight_<w>_synthetic_formatted/`),
    where each real roast was expanded into 10 gas-scaled variants by `0_scale_data.py`.
  - Validation: 5-fold `GroupKFold` grouped by original roast ID (`getRoastGroup`) so
    all 10 synthetic variants of a roast stay strictly in either train or test—preventing
    data leakage across folds.
  - Simulation: Identical 11-level (`0%..100%`) closed-loop counterfactual gas sweep
    with recomputed RoR as Experiment 3 (`SimulationEnv.simulateGasSweep`).

Outputs: `_RESULTS/Sintetico/<synthetic_data_dir>/<model>/in_<INPUT>_out_<OUTPUT>/<roast_id>.csv`
         Columns: `real`, `gas_0`, `gas_10`, ..., `gas_100`
"""

from datetime import datetime
from glob import glob
from pathlib import Path

import pandas as pd
from sklearn.model_selection import GroupKFold

from SimulationEnv import SimulationEnv
from settings import CV, GAS_LEVELS, INOUTS, SYNTHETIC_DATA_DIRS

EXPERIMENT_TYPE = "Sintetico"


def main() -> None:
    print(f"START: {datetime.now()}")

    for synthetic_data_dir in SYNTHETIC_DATA_DIRS:
        input_root = Path("_DADOS") / f"{synthetic_data_dir}_formatted"

        for input_amount, output_amount in INOUTS:
            SimulationEnv.informTraining(synthetic_data_dir, input_amount, output_amount)

            formatted_dir = input_root / f"in_{input_amount}_OUT_{output_amount}"
            files = sorted(glob(f"{formatted_dir}/*.csv"))
            if not files:
                raise FileNotFoundError(
                    f"No formatted synthetic data found in {formatted_dir}. "
                    "Run 0_scale_data.py and 2_data_format.py first."
                )

            # Group synthetic variants by their source roast ID to prevent cross-fold leakage.
            groups = [SimulationEnv.getRoastGroup(file_path) for file_path in files]
            group_count = len(set(groups))
            if group_count < CV.n_splits:
                raise ValueError(
                    f"Synthetic cross-validation needs at least {CV.n_splits} original "
                    f"roasts in {synthetic_data_dir}; found {group_count}"
                )

            y_columns = SimulationEnv.getYColumns(output_amount)
            dataframes = [pd.read_csv(file_path) for file_path in files]
            group_cv = GroupKFold(
                n_splits=CV.n_splits,
                shuffle=True,
                random_state=CV.random_state,
            )

            for train_idxs, test_idxs in group_cv.split(dataframes, groups=groups):
                trained_models, x_scaler, y_scaler = SimulationEnv.trainModels(
                    [dataframes[i] for i in train_idxs],
                    output_amount,
                )

                for model_name, model in trained_models.items():
                    output_dir = (
                        Path("_RESULTS")
                        / EXPERIMENT_TYPE
                        / synthetic_data_dir
                        / model_name
                        / f"in_{input_amount}_out_{output_amount}"
                    )
                    output_dir.mkdir(parents=True, exist_ok=True)

                    for idx in test_idxs:
                        test_df = dataframes[idx]
                        curves_df = SimulationEnv.simulateGasSweep(
                            model=model,
                            x_df=test_df.drop(columns=y_columns),
                            y_df=test_df[y_columns],
                            x_scaler=x_scaler,
                            y_scaler=y_scaler,
                            input_amount=input_amount,
                            output_amount=output_amount,
                            gas_levels=GAS_LEVELS,
                        )
                        roast_id = Path(files[idx]).stem
                        curves_df.to_csv(output_dir / f"{roast_id}.csv", index=False)

    print(f"END: {datetime.now()}")


if __name__ == "__main__":
    main()
