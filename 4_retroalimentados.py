"""Experiment 2 (Retroalimentado): Closed-loop (autoregressive) bean temperature simulation.

Methodology:
  - Dataset & CV: Same real roasts and 5-fold roast-level `CV` split as Experiment 1.
  - Evaluation: Instead of teacher forcing, each model simulates the full roast
    autoregressively in blocks of `OUTPUT` seconds. Starting from the initial `INPUT`
    ground-truth bean temperatures, the model's own previously predicted bean
    temperatures are fed back into `bean-0 .. bean-(INPUT-1)` at every step.
  - Note: Recorded control profiles (`gas`, `airflow`, `drum`) and `ror` from the
    original test roast row are retained as-is; only the `bean` lags are fed back.
    This isolates cumulative prediction drift under real control inputs.

Outputs: `_RESULTS/Retroalimentado/<DATA_DIR>/in_<INPUT>_out_<OUTPUT>/<roast_id>.csv`
         Columns: `real`, `RandomForest`, `Ridge`, `XGBoost`, `LSTM`, `DNN`
"""

from datetime import datetime
from glob import glob
from pathlib import Path

import pandas as pd

from SimulationEnv import SimulationEnv
from settings import CV, DATA_DIRS, INOUTS

EXPERIMENT_TYPE = "Retroalimentado"


def main() -> None:
    print(f"START: {datetime.now()}")

    for data_dir in DATA_DIRS:
        for input_amount, output_amount in INOUTS:
            SimulationEnv.informTraining(data_dir, input_amount, output_amount)

            input_dir = Path("_DADOS") / f"{data_dir}_formatted" / f"in_{input_amount}_OUT_{output_amount}"
            files = sorted(glob(f"{input_dir}/*.csv"))
            if not files:
                raise FileNotFoundError(
                    f"No formatted data found in {input_dir}. Run 2_data_format.py first."
                )

            y_columns = SimulationEnv.getYColumns(output_amount)
            dfs = [pd.read_csv(file_path) for file_path in files]

            output_dir = Path("_RESULTS") / EXPERIMENT_TYPE / data_dir / f"in_{input_amount}_out_{output_amount}"
            output_dir.mkdir(parents=True, exist_ok=True)

            # 5-fold cross-validation over complete roast files.
            for train_idxs, test_idxs in CV.split(dfs):
                trained_models, x_scaler, y_scaler = SimulationEnv.trainModels(
                    [dfs[i] for i in train_idxs],
                    output_amount,
                )

                for idx in test_idxs:
                    test_df = dfs[idx]
                    x_df = test_df.drop(columns=y_columns)
                    y_answer = test_df[y_columns].iloc[::output_amount]

                    initial_bean = SimulationEnv.extractInitialBean(x_df, input_amount)
                    curves: dict[str, list[float]] = {
                        "real": [*initial_bean, *y_answer.to_numpy().flatten().tolist()]
                    }

                    for model_name, model in trained_models.items():
                        predicted = initial_bean.copy()

                        # Autoregressive rollout: feed predicted bean history back at each horizon block.
                        for step in range(0, len(x_df), output_amount):
                            recent_bean = predicted[-input_amount:]
                            row_input = x_df.iloc[step].copy()

                            # Overwrite bean lags (lag=0 is most recent, lag=INPUT-1 is oldest).
                            for lag in range(input_amount):
                                row_input[f"bean-{lag}"] = recent_bean[input_amount - 1 - lag]

                            input_scaled = x_scaler.transform(row_input.to_frame().T)
                            y_pred_scaled = model.predict(input_scaled)
                            if y_pred_scaled.ndim == 1:
                                y_pred_scaled = y_pred_scaled.reshape(-1, 1)
                            y_pred = y_scaler.inverse_transform(y_pred_scaled)
                            predicted.extend(y_pred.flatten().tolist())

                        curves[model_name] = predicted

                    roast_id = Path(files[idx]).stem
                    pd.DataFrame(curves).to_csv(output_dir / f"{roast_id}.csv", index=False)

    print(f"END: {datetime.now()}")


if __name__ == "__main__":
    main()
