"""Experiment 3 (Retroalimentado_Gas): Closed-loop counterfactual gas sweep on real-trained models.

Methodology:
  - Training: Same real roasts and 5-fold roast-level `CV` split as Experiments 1 and 2.
  - Simulation: Tests whether models trained purely on real roasts capture the physical
    causal effect of burner gas on bean temperature. For every test roast and model,
    `SimulationEnv.simulateGasSweep` simulates 11 closed-loop trajectories with gas fixed
    at constant levels `0%, 10%, ..., 100%`, feeding back predicted bean temperatures AND
    recomputing Rate of Rise (`ror`) from the predicted bean window at every step.

Outputs: `_RESULTS/Retroalimentado_Gas/<DATA_DIR>/<model>/in_<INPUT>_out_<OUTPUT>/<roast_id>.csv`
         Columns: `real`, `gas_0`, `gas_10`, ..., `gas_100`
"""

from datetime import datetime
from glob import glob
from pathlib import Path

import pandas as pd

from SimulationEnv import SimulationEnv
from settings import CV, DATA_DIRS, GAS_LEVELS, INOUTS

EXPERIMENT_TYPE = "Retroalimentado_Gas"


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

            # 5-fold cross-validation over complete real roast files.
            for train_idxs, test_idxs in CV.split(dfs):
                trained_models, x_scaler, y_scaler = SimulationEnv.trainModels(
                    [dfs[i] for i in train_idxs],
                    output_amount,
                )

                for model_name, model in trained_models.items():
                    output_dir = (
                        Path("_RESULTS")
                        / EXPERIMENT_TYPE
                        / data_dir
                        / model_name
                        / f"in_{input_amount}_out_{output_amount}"
                    )
                    output_dir.mkdir(parents=True, exist_ok=True)

                    for idx in test_idxs:
                        test_df = dfs[idx]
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
