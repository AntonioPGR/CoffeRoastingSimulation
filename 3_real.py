"""Experiment 1 (Real): Open-loop (teacher-forced) multi-step bean temperature forecasting.

Methodology:
  - Dataset: Formatted real roasts (`_DADOS/weight_<w>_formatted/`).
  - Validation: 5-fold cross-validation (`CV`) split at the roast-file level so entire
    roasts are held out in each test fold.
  - Evaluation: Each test roast is stepped in non-overlapping blocks of `OUTPUT` seconds
    (`iloc[::OUTPUT]`), ALWAYS feeding the true recorded historical inputs (`bean`, `gas`,
    `airflow`, `drum`, `ror`) into the model. This establishes the open-loop accuracy
    baseline (no error accumulation).

Outputs: `_RESULTS/Real/<DATA_DIR>/in_<INPUT>_out_<OUTPUT>/<roast_id>.csv`
         Columns: `real`, `RandomForest`, `Ridge`, `XGBoost`, `LSTM`, `DNN`
"""

from glob import glob
from pathlib import Path

import pandas as pd

from SimulationEnv import SimulationEnv
from settings import CV, DATA_DIRS, INOUTS

EXPERIMENT_TYPE = "Real"


def main() -> None:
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
            for train_idxs, test_idxs in CV.split(files):
                trained_models, x_scaler, y_scaler = SimulationEnv.trainModels(
                    [dfs[i] for i in train_idxs],
                    output_amount,
                )

                for idx in test_idxs:
                    test_df = dfs[idx]
                    x_df = test_df.drop(columns=y_columns)
                    y_df = test_df[y_columns]

                    # Sample non-overlapping prediction blocks spaced by `output_amount` seconds.
                    x_blocks = x_df.iloc[::output_amount].reset_index(drop=True)
                    y_blocks = y_df.iloc[::output_amount]
                    x_scaled = x_scaler.transform(x_blocks)

                    # Prepend the initial `input_amount` true bean temperatures to align full curves.
                    initial_bean = SimulationEnv.extractInitialBean(x_df, input_amount)
                    curves: dict[str, list[float]] = {
                        "real": [*initial_bean, *y_blocks.to_numpy().flatten().tolist()]
                    }

                    for model_name, model in trained_models.items():
                        y_pred_scaled = model.predict(x_scaled)
                        if y_pred_scaled.ndim == 1:
                            y_pred_scaled = y_pred_scaled.reshape(-1, 1)
                        y_pred = y_scaler.inverse_transform(y_pred_scaled)
                        curves[model_name] = [*initial_bean, *y_pred.flatten().tolist()]

                    roast_id = Path(files[idx]).stem
                    pd.DataFrame(curves).to_csv(output_dir / f"{roast_id}.csv", index=False)

            print("")


if __name__ == "__main__":
    main()
