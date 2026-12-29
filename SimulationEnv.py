"""Shared training and closed-loop simulation utilities used across experiments 3–7."""

from pathlib import Path
from typing import Callable, Iterable, Optional

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.preprocessing import MinMaxScaler

from settings import MODELS


class SimulationEnv:
    """Stateless helper methods for model training and autoregressive roast rollouts."""

    @staticmethod
    def informTraining(dataset: str, input_amount: int, output_amount: int) -> None:
        """Print a compact progress banner for the current dataset and window horizon."""
        print(f"DATASET: {dataset} | INPUT: {input_amount} | OUTPUT: {output_amount}", flush=True)

    @staticmethod
    def getYColumns(output_amount: int) -> list[str]:
        """Return target column names `['y+1', ..., 'y+<output_amount>']`."""
        return [f"y+{i + 1}" for i in range(output_amount)]

    @staticmethod
    def extractInitialBean(x_df: pd.DataFrame, input_amount: int) -> list[float]:
        """Extract the initial bean temperature history in chronological order (oldest -> newest)."""
        return [x_df.iloc[0][f"bean-{lag}"] for lag in range(input_amount - 1, -1, -1)]

    @staticmethod
    def getRoastGroup(file_path: str) -> str:
        """Parse the original roast ID from a synthetic filename `<roast_id>_gas_<level>.csv`.

        Used by `GroupKFold` in synthetic experiments (6 and 7) so all 10 gas-scaled
        variants of the same physical roast remain in the same cross-validation fold.
        """
        stem = Path(file_path).stem
        prefix, separator, gas_suffix = stem.rpartition("_gas_")
        if not separator or not gas_suffix.isdigit():
            raise ValueError(f"Unexpected synthetic dataset filename: {file_path}")
        gas_level = int(gas_suffix)
        if gas_level not in range(10, 101, 10):
            raise ValueError(f"Unexpected gas level in synthetic dataset filename: {file_path}")
        return prefix

    @staticmethod
    def trainModels(
        train_dfs: list[pd.DataFrame],
        output_amount: int,
        model_names: Optional[Iterable[str]] = None,
    ) -> tuple[dict[str, object], MinMaxScaler, MinMaxScaler]:
        """Fit MinMax scalers and train a fresh clone of each configured model on one CV fold.

        Args:
            train_dfs: Formatted sliding-window DataFrames belonging to the training fold.
            output_amount: Number of future bean temperature steps (`y+1 .. y+output_amount`).
            model_names: Optional subset of keys from `settings.MODELS` (defaults to all).

        Returns:
            Tuple `(trained_models, x_scaler, y_scaler)`.
        """
        y_columns = SimulationEnv.getYColumns(output_amount)

        # Fit independent [0, 1] MinMax scalers on training-fold features and targets only.
        x_train = pd.concat([df.drop(columns=y_columns) for df in train_dfs], ignore_index=True)
        x_scaler = MinMaxScaler().fit(x_train)
        x_train_scaled = x_scaler.transform(x_train)

        y_train = pd.concat([df[y_columns] for df in train_dfs], ignore_index=True)
        y_scaler = MinMaxScaler().fit(y_train)
        y_train_scaled = y_scaler.transform(y_train)

        selected = list(MODELS.keys()) if model_names is None else list(model_names)
        trained_models: dict[str, object] = {}
        for model_name in selected:
            model = clone(MODELS[model_name])
            # Scikit-learn Ridge/RandomForest expect 1D targets when predicting a single step.
            needs_1d = y_train_scaled.shape[1] == 1 and model_name not in ("XGBoost", "LSTM", "DNN")
            y_fit = y_train_scaled.ravel() if needs_1d else y_train_scaled
            model.fit(x_train_scaled, y_fit)
            trained_models[model_name] = model

        return trained_models, x_scaler, y_scaler

    @staticmethod
    def simulateGasSweep(
        model: object,
        x_df: pd.DataFrame,
        y_df: pd.DataFrame,
        x_scaler: MinMaxScaler,
        y_scaler: MinMaxScaler,
        input_amount: int,
        output_amount: int,
        gas_levels: list[int],
        postprocess: Optional[Callable[[np.ndarray], np.ndarray]] = None,
    ) -> pd.DataFrame:
        """Run a closed-loop counterfactual gas sweep for a single test roast.

        Starting from the roast's true initial `input_amount` bean temperatures, this
        method rolls the model forward in blocks of `output_amount` seconds for every
        constant gas level in `gas_levels` simultaneously:
          1. Feeds back the model's own predicted bean temperatures (`bean-0 .. bean-(IN-1)`).
          2. Overrides all lagged gas features (`gas-0 .. gas-(IN-1)`) with the constant test gas.
          3. Recomputes Rate of Rise (`ror-0 .. ror-(IN-1)`) from the predicted bean window
             (oldest window RoR = 0.0, matching `2_data_format.py`).
          4. Retains the recorded `airflow` and `drum` trajectories from the test roast.
          5. Optionally post-processes each predicted block (e.g., moving average in Exp. 7).

        Returns:
            DataFrame with columns `real`, `gas_0`, `gas_10`, ..., `gas_100`.
        """
        y_answer = y_df.iloc[::output_amount]
        initial_bean = SimulationEnv.extractInitialBean(x_df, input_amount)

        # Ground-truth bean trajectory plus one autoregressive trajectory per gas level.
        curves: dict[str, list[float]] = {
            "real": [*initial_bean, *y_answer.to_numpy().flatten().tolist()]
        }
        predicted: dict[int, list[float]] = {gas: initial_bean.copy() for gas in gas_levels}

        # Advance in non-overlapping horizon blocks across the roast.
        for step in range(0, len(x_df), output_amount):
            base_row = x_df.iloc[step]
            rows = []

            for gas in gas_levels:
                recent_bean = predicted[gas][-input_amount:]
                row = base_row.copy()

                # Populate lags from most recent (lag=0) to oldest (lag=input_amount-1).
                for lag in range(input_amount):
                    row[f"bean-{lag}"] = recent_bean[input_amount - 1 - lag]
                    row[f"gas-{lag}"] = gas

                # Recompute RoR (°C/min) on the predicted bean window; oldest step has RoR = 0.
                ror = [0.0] * input_amount
                for pos in range(1, input_amount):
                    ror[pos] = (recent_bean[pos] - recent_bean[pos - 1]) * 60.0
                for lag in range(input_amount):
                    row[f"ror-{lag}"] = ror[input_amount - 1 - lag]

                rows.append(row)

            # Batch all gas levels into a single model.predict() call for efficiency.
            batch_df = pd.DataFrame(rows)
            input_scaled = x_scaler.transform(batch_df)
            pred_scaled = model.predict(input_scaled)
            if pred_scaled.ndim == 1:
                pred_scaled = pred_scaled.reshape(-1, 1)
            predictions = y_scaler.inverse_transform(pred_scaled)

            if postprocess is not None:
                predictions = postprocess(predictions)

            for gas_index, gas in enumerate(gas_levels):
                predicted[gas].extend(predictions[gas_index].tolist())

        for gas in gas_levels:
            curves[f"gas_{gas}"] = predicted[gas]

        return pd.DataFrame(curves)
