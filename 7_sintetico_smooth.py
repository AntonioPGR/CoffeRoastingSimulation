"""Experiment 5 (Sintetico_Smooth): Closed-loop synthetic gas sweep with moving-average smoothing.

Methodology:
  - Identical to Experiment 4 (`6_sintetico.py`: synthetic gas-scaled training data,
    5-fold `GroupKFold` by source roast ID, 11-level closed-loop gas sweep), with one
    addition:
  - Smoothing: After inverse-scaling each multi-step prediction block of length `OUTPUT`,
    a causal trailing moving average of width `smoothing_window = min(5, max(1, OUTPUT // 4))`
    is applied across the predicted horizon before feeding the curve back into the
    autoregressive loop. This dampens high-frequency oscillations and RoR spikes.

Outputs: `_RESULTS/Sintetico_Smooth/<synthetic_data_dir>/<model>/in_<INPUT>_out_<OUTPUT>/<roast_id>.csv`
         Columns: `real`, `gas_0`, `gas_10`, ..., `gas_100`
"""

from datetime import datetime
from glob import glob
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from SimulationEnv import SimulationEnv
from settings import CV, GAS_LEVELS, INOUTS, SYNTHETIC_DATA_DIRS

EXPERIMENT_TYPE = "Sintetico_Smooth"


def moving_average(predictions: np.ndarray, window: int) -> np.ndarray:
    """Apply a causal trailing moving average along each row (time axis) of `predictions`.

    For positions earlier than `window`, averages all available points `0..t` (expanding
    prefix) so output shape `(n_gas_levels, output_amount)` is preserved without padding.
    """
    if window <= 1:
        return predictions
    cumulative = np.cumsum(predictions, axis=1)
    cumulative[:, window:] -= cumulative[:, :-window]
    counts = np.minimum(np.arange(1, predictions.shape[1] + 1), window)
    return cumulative / counts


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

            # Adaptive causal smoothing window: 2 for out=10, 5 for out>=20.
            smoothing_window = min(5, max(1, output_amount // 4))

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
                            postprocess=lambda preds, w=smoothing_window: moving_average(preds, w),
                        )
                        roast_id = Path(files[idx]).stem
                        curves_df.to_csv(output_dir / f"{roast_id}.csv", index=False)

    print(f"END: {datetime.now()}")


if __name__ == "__main__":
    main()
