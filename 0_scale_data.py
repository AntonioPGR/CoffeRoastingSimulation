"""Data Augmentation: Generate synthetic gas-scaled coffee roast trajectories.

Real roasting datasets often have limited gas diversity because roasters follow
repeatable production profiles. To teach models how burner gas physically affects
bean temperature, this script takes each real roast and synthesizes 10 constant-gas
variants (gas = 10%, 20%, ..., 100%):

  1. Locate the roast turning point (minimum bean temperature, floored at t = 30 s).
  2. Compute the roast's mean post-turning-point gas level rounded to the nearest 10%.
  3. Assign weight = 1.0 to that baseline gas bucket and step by +/-0.06 for each
     10% gas increment above or below it.
  4. Multiply post-turning-point bean temperature increments `diff(bean)` by each
     weight and integrate them back from the turning point, keeping the pre-turning-
     point cooling phase unchanged.

Outputs: `_DADOS/<data_dir>_synthetic/<roast_id>_gas_<10..100>.csv`
"""

from glob import glob
from pathlib import Path

import numpy as np
import pandas as pd

from settings import DATA_DIRS, EVAL_GAS_LEVELS

# Minimum time index (seconds) allowed for the turning point.
MIN_TURNING_POINT_IDX = 30

# Fractional slope change applied per 10% step away from the roast's mean gas level.
GAS_SCALE_STEP = 0.06


def scale_roast(df: pd.DataFrame, file_path: str) -> list[tuple[int, np.ndarray]]:
    """Generate 10 synthetic bean-temperature curves (gas 10%..100%) from one real roast."""
    required_columns = {"bean", "gas"}
    if not required_columns.issubset(df.columns):
        missing = sorted(required_columns - set(df.columns))
        raise ValueError(f"{file_path} is missing required columns: {missing}")

    bean = df["bean"].to_numpy(dtype=np.float64)
    gas = df["gas"].to_numpy(dtype=np.float64)
    if len(bean) <= MIN_TURNING_POINT_IDX:
        raise ValueError(f"{file_path} must contain more than {MIN_TURNING_POINT_IDX} rows")
    if not np.isfinite(bean).all() or not np.isfinite(gas).all():
        raise ValueError(f"{file_path} contains non-finite bean or gas values")

    # 1. Identify the turning point (lowest bean temperature after charge, >= 30 s).
    minimum_index = max(int(np.argmin(bean)), MIN_TURNING_POINT_IDX)

    # 2. Quantize the mean post-turning-point gas level to a 1..10 bucket (10%..100%).
    average_gas_index = max(1, int(np.rint(np.mean(gas[minimum_index:]) / 10)))
    if not 1 <= average_gas_index <= 10:
        raise ValueError(
            f"{file_path} has an average post-minimum gas level outside 10-100: "
            f"{average_gas_index * 10}"
        )

    # 3. Build linear scaling weights centered at 1.0 for the roast's baseline gas bucket.
    weights = [0.0] * len(EVAL_GAS_LEVELS)
    weights[average_gas_index - 1] = 1.0
    for idx in range(average_gas_index - 2, -1, -1):
        weights[idx] = round(weights[idx + 1] - GAS_SCALE_STEP, 2)
    for idx in range(average_gas_index, len(EVAL_GAS_LEVELS)):
        weights[idx] = round(weights[idx - 1] + GAS_SCALE_STEP, 2)

    # 4. Scale post-turning-point temperature deltas and reconstruct each curve via cumsum.
    bean_differences = np.diff(bean)
    scaled_roasts: list[tuple[int, np.ndarray]] = []
    for gas_level, weight in zip(EVAL_GAS_LEVELS, weights):
        scaled_differences = bean_differences.copy()
        scaled_differences[minimum_index:] *= weight

        scaled_bean = np.empty_like(bean)
        scaled_bean[: minimum_index + 1] = bean[: minimum_index + 1]
        scaled_bean[minimum_index + 1 :] = (
            bean[minimum_index] + np.cumsum(scaled_differences[minimum_index:])
        )
        scaled_roasts.append((gas_level, scaled_bean))

    return scaled_roasts


def main() -> None:
    files = [
        (data_dir, file_path)
        for data_dir in DATA_DIRS
        for file_path in sorted(glob(f"_DADOS/{data_dir}/*.csv"))
    ]
    if not files:
        raise FileNotFoundError("No raw roast CSV files found in the configured DATA_DIRS folders")

    for data_dir, file_path in files:
        output_dir = Path("_DADOS") / f"{data_dir}_synthetic"
        output_dir.mkdir(parents=True, exist_ok=True)
        df = pd.read_csv(file_path)

        for gas_level, scaled_bean in scale_roast(df, file_path):
            output_df = df.copy()
            output_df["bean"] = scaled_bean
            output_df["gas"] = gas_level
            output_path = output_dir / f"{Path(file_path).stem}_gas_{gas_level}.csv"
            output_df.to_csv(output_path, index=False)

        print(f"Scaled: {data_dir}/{Path(file_path).name} | GENERATED={len(EVAL_GAS_LEVELS)}")


if __name__ == "__main__":
    main()
