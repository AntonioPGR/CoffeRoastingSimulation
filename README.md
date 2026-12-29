# Coffee Roasting Simulation — Experimental Benchmark

This repository contains the reproducible experimental pipeline used to evaluate machine learning and deep learning models for **coffee roasting bean-temperature prediction** and **closed-loop counterfactual gas-control simulation**.

Five regression models—**RandomForest**, **Ridge**, **XGBoost**, **LSTM**, and **DNN**—are compared across four roast batch weights (`0.25`, `0.5`, `1.0`, `2.0` kg), multiple sliding-window `(input, output)` horizons, and five progressive experimental stages designed to evaluate both **forecasting accuracy** and **physical consistency** (monotonic temperature response to burner gas).

---

## Repository Structure

| File / Directory | Stage | Role |
|---|---|---|
| [`settings.py`](settings.py) | Core | Central configuration: random seed (`42`), batch weights, `(INPUT, OUTPUT)` horizons, gas levels, 5-fold CV, feature schema, and model hyperparameters. |
| [`models_dl.py`](models_dl.py) | Core | Scikit-learn-compatible PyTorch GPU regressors (`PyTorchDNNRegressor`, `PyTorchLSTMRegressor`). |
| [`SimulationEnv.py`](SimulationEnv.py) | Core | Shared model training (`MinMaxScaler` + `clone`), roast grouping, and batched closed-loop gas-sweep simulation. |
| [`0_scale_data.py`](0_scale_data.py) | Preprocessing | Generates 10 synthetic constant-gas roast variants (`10%..100%`) per real roast by scaling post-turning-point heating rates. |
| [`2_data_format.py`](2_data_format.py) | Preprocessing | Converts raw and synthetic 1 Hz time series into lagged tabular sliding-window datasets with derived Rate of Rise (`ror`). |
| [`3_real.py`](3_real.py) | Experiment 1 | **`Real`**: Open-loop (teacher-forced) multi-step forecasting baseline on real roasts. |
| [`4_retroalimentados.py`](4_retroalimentados.py) | Experiment 2 | **`Retroalimentado`**: Closed-loop (autoregressive) bean temperature simulation under recorded control inputs. |
| [`5_retroalimentados_gas.py`](5_retroalimentados_gas.py) | Experiment 3 | **`Retroalimentado_Gas`**: Closed-loop counterfactual gas sweep (`0%..100%`) using models trained on real roasts. |
| [`6_sintetico.py`](6_sintetico.py) | Experiment 4 | **`Sintetico`**: Closed-loop counterfactual gas sweep using models trained on synthetic gas-scaled roasts (`GroupKFold`). |
| [`7_sintetico_smooth.py`](7_sintetico_smooth.py) | Experiment 5 | **`Sintetico_Smooth`**: Same as Experiment 4, plus causal moving-average smoothing inside the autoregressive feedback loop. |
| [`0_calculate_MAE.py`](0_calculate_MAE.py) | Evaluation | Computes per-configuration MAE and RMSE for `Real` and `Retroalimentado`. |
| [`0_quality_metrics.py`](0_quality_metrics.py) | Evaluation | Computes physical monotonicity (`Always`, `Mostly`) and adjacent-curve separation (`DTW`) for all three gas-sweep experiments. |
| [`0_mean_quality_metrics.py`](0_mean_quality_metrics.py) | Evaluation | Aggregates per-gas-pair quality metrics into per-`(weight, input_output)` summary tables (`*_Mean.csv`). |
| `_DADOS/` | Data | Raw 1 Hz roast CSVs organized by batch weight (`weight_0.25`, `weight_0.5`, `weight_1.0`, `weight_2.0`). |
| `_METRICS/` | Outputs | Aggregated MAE, RMSE, Always, Mostly, and DTW CSV tables across all models, weights, and horizons. |

---

## Pipeline Overview

```mermaid
flowchart TD
    RAW["_DADOS/weight_<w>/*.csv<br/>(1,242 real 1 Hz roasts)"]

    RAW --> SCALE["0_scale_data.py<br/>Synthetic gas scaling (10 levels)"]
    SCALE --> SYNTH["_DADOS/weight_<w>_synthetic/"]

    RAW --> FMT["2_data_format.py<br/>Sliding windows + RoR"]
    SYNTH --> FMT

    FMT --> RFMT["weight_<w>_formatted/"]
    FMT --> SFMT["weight_<w>_synthetic_formatted/"]

    RFMT --> E1["3_real.py<br/>Exp. 1: Real (Open-Loop)"]
    RFMT --> E2["4_retroalimentados.py<br/>Exp. 2: Retroalimentado (Closed-Loop)"]
    RFMT --> E3["5_retroalimentados_gas.py<br/>Exp. 3: Retroalimentado_Gas"]

    SFMT --> E4["6_sintetico.py<br/>Exp. 4: Sintetico (GroupKFold)"]
    SFMT --> E5["7_sintetico_smooth.py<br/>Exp. 5: Sintetico_Smooth"]

    E1 --> MAE["0_calculate_MAE.py<br/>MAE & RMSE"]
    E2 --> MAE

    E3 --> QM["0_quality_metrics.py<br/>Always, Mostly, FastDTW"]
    E4 --> QM
    E5 --> QM

    QM --> QMM["0_mean_quality_metrics.py<br/>Mean across gas pairs"]

    MAE --> MET["_METRICS/*.csv"]
    QM --> MET
    QMM --> MET
```

---

## Dataset (`_DADOS/`)

Each raw CSV represents a single coffee roast sampled at **1 Hz** (1 row = 1 second) with four columns:

- `bean`: Bean temperature (°C) — both an input feature and the prediction target.
- `gas`: Burner gas power (%).
- `airflow`: Exhaust airflow (%).
- `drum`: Drum rotation speed (%).

During preprocessing (`2_data_format.py`), a fifth feature is derived:

- `ror`: **Rate of Rise** (°C/min), computed as $\text{RoR}_t = (\text{bean}_t - \text{bean}_{t-1}) \times 60$, with $\text{RoR}_0 = 0$.

| Batch Weight Directory | Batch Size | Number of Real Roasts | Synthetic Roasts (`×10`) |
|---|---:|---:|---:|
| `_DADOS/weight_0.25/` | 0.25 kg | 630 | 6,300 |
| `_DADOS/weight_0.5/` | 0.50 kg | 75 | 750 |
| `_DADOS/weight_1.0/` | 1.00 kg | 160 | 1,600 |
| `_DADOS/weight_2.0/` | 2.00 kg | 377 | 3,770 |
| **Total** | | **1,242** | **12,420** |

---

## Models & Training Protocol (`settings.py`, `models_dl.py`, `SimulationEnv.py`)

All five models are trained per cross-validation fold via `SimulationEnv.trainModels()`:

1. **Roast-level splitting**: Cross-validation splits **whole roast files** (`5` folds, `shuffle=True`, `random_state=42`), preventing overlapping sliding windows from the same roast from appearing in both training and test folds.
2. **Leak-free scaling**: Independent `[0, 1]` `MinMaxScaler` instances (`x_scaler`, `y_scaler`) are fit **only** on the training fold and applied to test inputs / inverse-transformed on model predictions.
3. **Fresh instantiation**: Each model is `clone()`d from `settings.MODELS` on every fold.

| Model | Library / Class | Key Hyperparameters |
|---|---|---|
| **RandomForest** | `sklearn.ensemble.RandomForestRegressor` | `n_estimators=200`, `max_depth=20`, `min_samples_split=5`, `min_samples_leaf=2`, `max_features="sqrt"`, `bootstrap=True` |
| **Ridge** | `sklearn.linear_model.Ridge` | `alpha=1.0`, `fit_intercept=True`, `solver="auto"` |
| **XGBoost** | `MultiOutputRegressor(XGBRegressor)` | `n_estimators=200`, `learning_rate=0.1`, `max_depth=4`, `subsample=0.8`, `colsample_bytree=0.8`, `reg_alpha=0.1`, `reg_lambda=1.0`, `min_child_weight=3`, `tree_method="hist"`, `device="cuda"` |
| **DNN** | `PyTorchDNNRegressor` (`models_dl.py`) | MLP with hidden layers `(256, 128, 64)`, ReLU, `dropout=0.1` (between hidden layers), flattened window input `(5 × INPUT)` -> `OUTPUT` |
| **LSTM** | `PyTorchLSTMRegressor` (`models_dl.py`) | 2-layer LSTM (`hidden_size=128`, `dropout=0.1`) over chronological `(INPUT, 5)` sequences + MLP head (`128 -> 64 -> OUTPUT`) from the final time step |

### PyTorch Training Details (`models_dl.py`)

Both `PyTorchDNNRegressor` and `PyTorchLSTMRegressor` share `_BaseTorchRegressor`:
- **Loss & Optimizer**: MSE loss, `AdamW(lr=1e-3, weight_decay=1e-4)`, gradient norm clipping (`1.0`).
- **Validation & Early Stopping**: Internal random 90% / 10% train/validation split (`random_state=42`), `ReduceLROnPlateau(factor=0.5, patience=3)`, `batch_size=512`, `max_epochs=50`, early stopping `patience=7`, restoring the best validation checkpoint.
- **Sequence Reconstruction (LSTM)**: Flattened columns `[col-0, ..., col-(INPUT-1)]` (newest-first) are reshaped to `(N, 5, INPUT)`, reversed along the lag axis to restore chronological order (oldest -> newest), and transposed to `(N, INPUT, 5)`.

### Window Horizons

- **Primary training horizons** (`settings.INOUTS`): `(10, 10)`, `(20, 20)`, `(30, 30)`, `(30, 60)`, `(60, 60)` seconds `(INPUT, OUTPUT)`.
- **Full evaluation grid** (`EVAL_INOUTS` in metric scripts / `_METRICS/`): also includes `(10, 1)`, `(20, 10)`, and `(60, 30)` where results exist.

---

## Detailed File-by-File Description

### Data Preparation

#### `0_scale_data.py` — Synthetic Gas-Scaled Roast Generation
Real production roasts typically follow narrow gas profiles, making it difficult for data-driven models to learn the causal effect of burner gas across the full `0%–100%` operating range. For each real roast in `DATA_DIRS`, `0_scale_data.py` synthesizes **10 constant-gas trajectories** (`10%, 20%, ..., 100%`):

1. **Turning point detection**: Finds the minimum bean temperature index $t_{\min} = \max(\arg\min_t \text{bean}_t,\; 30)$.
2. **Baseline gas quantization**: Computes the roast's mean post-turning-point gas and quantizes it to bucket $b \in \{1, \dots, 10\}$ corresponding to $10b\%$.
3. **Linear slope scaling weights**: Assigns $w_b = 1.0$ and steps by $\pm 0.06$ per $10\%$ gas difference:
   $$w_k = 1.0 + 0.06 \cdot (k - b), \quad k \in \{1, \dots, 10\}.$$
4. **Curve reconstruction**: Leaves bean temperatures before $t_{\min}$ unchanged, multiplies post-turning-point increments $\Delta \text{bean}_t = \text{bean}_{t+1} - \text{bean}_t$ ($t \ge t_{\min}$) by $w_k$, and integrates via cumulative sum from $\text{bean}_{t_{\min}}$. Sets `gas` to the constant level $10k$ while keeping original `airflow` and `drum`.

Saves `<roast_id>_gas_<level>.csv` under `_DADOS/<data_dir>_synthetic/`.

#### `2_data_format.py` — Sliding-Window Supervised Formatting
Transforms each 1 Hz CSV (both real `DATA_DIRS` and synthetic `SYNTHETIC_DATA_DIRS`) into a tabular supervised dataset for every `(INPUT, OUTPUT)` pair:

- Computes `ror = diff(bean) * 60` (`ror[0] = 0`).
- Extracts sliding input windows of length `INPUT` across all 5 features `[bean, gas, airflow, drum, ror]`.
- Orders lag columns newest-first: `<feature>-0` (current step $t$) through `<feature>-(INPUT-1)` (oldest step $t - \text{INPUT} + 1$).
- Sets the oldest Rate of Rise in every window (`ror-(INPUT-1)`) to `0.0` so each window's RoR depends only on temperatures inside that window.
- Extracts future bean temperature targets `y+1` through `y+OUTPUT`.

Saves `_DADOS/<data_dir>_formatted/in_<INPUT>_OUT_<OUTPUT>/<roast_id>.csv`.

---

### Experiment Series (`3_real.py` – `7_sintetico_smooth.py`)

#### Comparison Summary

| Script | Experiment Name | Training Data | CV Strategy | Feedback Loop | Gas Override | Recompute RoR | Smoothing | Primary Metrics |
|---|---|---|---|---|---|---|---|---|
| `3_real.py` | `Real` | Real roasts | 5-fold `KFold` | None (Open-loop) | No | No | No | MAE, RMSE |
| `4_retroalimentados.py` | `Retroalimentado` | Real roasts | 5-fold `KFold` | `bean` only | No | No | No | MAE, RMSE |
| `5_retroalimentados_gas.py` | `Retroalimentado_Gas` | Real roasts | 5-fold `KFold` | `bean` + `ror` | Constant `0..100%` | Yes | No | Always, Mostly, DTW |
| `6_sintetico.py` | `Sintetico` | Synthetic (`×10`) | 5-fold `GroupKFold` | `bean` + `ror` | Constant `0..100%` | Yes | No | Always, Mostly, DTW |
| `7_sintetico_smooth.py` | `Sintetico_Smooth` | Synthetic (`×10`) | 5-fold `GroupKFold` | `bean` + `ror` | Constant `0..100%` | Yes | Causal MA | Always, Mostly, DTW |

#### Experiment 1: `3_real.py` (`Real` — Open-Loop Forecasting)
- **Objective**: Establish each model's raw multi-step forecasting accuracy without error accumulation.
- **How it works**: Splits real formatted roasts with 5-fold `KFold`. On each test roast, selects non-overlapping windows spaced every `OUTPUT` seconds (`iloc[::OUTPUT]`), predicts `y+1..y+OUTPUT` directly from the **ground-truth** historical inputs, and concatenates the predicted blocks after the initial `INPUT` ground-truth temperatures.
- **Output**: `_RESULTS/Real/<DATA_DIR>/in_<IN>_out_<OUT>/<roast_id>.csv` (columns: `real`, plus one column per model).

#### Experiment 2: `4_retroalimentados.py` (`Retroalimentado` — Closed-Loop Simulation)
- **Objective**: Measure trajectory drift when models operate autoregressively over an entire roast under recorded control actions.
- **How it works**: Uses the same real data and 5-fold `KFold` split as Experiment 1. Starting from the initial `INPUT` true bean temperatures, each model steps forward in blocks of `OUTPUT` seconds. At each step, the latest `INPUT` **predicted** bean temperatures overwrite `bean-0 .. bean-(INPUT-1)` before inference.
- **Important methodological note**: Recorded `gas`, `airflow`, `drum`, and `ror` from `x_df.iloc[step]` are kept unchanged; only the `bean` lag features are fed back autoregressively.
- **Output**: `_RESULTS/Retroalimentado/<DATA_DIR>/in_<IN>_out_<OUT>/<roast_id>.csv` (columns: `real`, plus one column per model).

#### Experiment 3: `5_retroalimentados_gas.py` (`Retroalimentado_Gas` — Counterfactual Gas Sweep on Real-Trained Models)
- **Objective**: Evaluate whether models trained exclusively on real roasts learn physically consistent sensitivity to burner gas during closed-loop simulation.
- **How it works**: Trains on real roasts via 5-fold `KFold`, then calls `SimulationEnv.simulateGasSweep()` on every test roast to simulate **11 parallel closed-loop trajectories** with constant gas fixed at `GAS_LEVELS = [0, 10, 20, ..., 100]`:
  1. Overwrites `bean-0 .. bean-(INPUT-1)` with the trajectory's own predicted bean history.
  2. Overwrites `gas-0 .. gas-(INPUT-1)` with the constant counterfactual gas level.
  3. Recomputes `ror-0 .. ror-(INPUT-1)` from the predicted bean window (`(bean[i] - bean[i-1]) * 60`, with oldest window `ror-(INPUT-1) = 0.0`).
  4. Keeps the test roast's recorded `airflow` and `drum` profiles.
  5. Batches all 11 gas levels into a single `model.predict()` call per step.
- **Output**: `_RESULTS/Retroalimentado_Gas/<DATA_DIR>/<model>/in_<IN>_out_<OUT>/<roast_id>.csv` (columns: `real`, `gas_0`, `gas_10`, ..., `gas_100`).

#### Experiment 4: `6_sintetico.py` (`Sintetico` — Counterfactual Gas Sweep on Synthetic-Trained Models)
- **Objective**: Test whether training on the physics-informed synthetic dataset (`0_scale_data.py`) improves physical gas monotonicity in closed-loop rollouts.
- **How it works**: Loads formatted synthetic datasets (`weight_<w>_synthetic_formatted`). To prevent data leakage, groups all 10 synthetic variants (`<roast_id>_gas_10..100`) by their original `<roast_id>` (`SimulationEnv.getRoastGroup`) and splits folds with `GroupKFold(n_splits=5, shuffle=True, random_state=42)`. Runs the exact same 11-level closed-loop `SimulationEnv.simulateGasSweep()` rollout as Experiment 3.
- **Output**: `_RESULTS/Sintetico/<synthetic_data_dir>/<model>/in_<IN>_out_<OUT>/<roast_id>.csv`.

#### Experiment 5: `7_sintetico_smooth.py` (`Sintetico_Smooth` — Synthetic Closed-Loop Simulation with Smoothing)
- **Objective**: Reduce high-frequency oscillations and RoR instability during multi-step autoregressive rollouts.
- **How it works**: Identical to Experiment 4 (`GroupKFold` on synthetic data + `SimulationEnv.simulateGasSweep`), except a **causal trailing moving average** (`moving_average`) is applied to each predicted block of length `OUTPUT` right after inverse scaling and before appending it to the feedback history. The smoothing window adapts to the horizon:
  $$w = \min\!\left(5,\; \max\!\left(1,\; \lfloor \text{OUTPUT} / 4 \rfloor\right)\right)$$
  (giving $w = 2$ for `OUTPUT = 10` and $w = 5$ for `OUTPUT >= 20`). For the first $t < w$ points in a block, an expanding prefix average over `0..t` preserves the block length without edge artifacts.
- **Output**: `_RESULTS/Sintetico_Smooth/<synthetic_data_dir>/<model>/in_<IN>_out_<OUT>/<roast_id>.csv`.

---

### Evaluation & Metrics (`0_calculate_MAE.py`, `0_quality_metrics.py`, `0_mean_quality_metrics.py`)

#### `0_calculate_MAE.py` — Forecasting Accuracy (`Real`, `Retroalimentado`)
Reads every per-roast prediction CSV in `_RESULTS/{Real,Retroalimentado}/`, computes per-roast **MAE** and **RMSE** against `real`, and averages across all test roasts per `(weight, input_output)`:
- `_METRICS/Real_MAE.csv`, `_METRICS/Real_RMSE.csv`
- `_METRICS/Retroalimentado_MAE.csv`, `_METRICS/Retroalimentado_RMSE.csv`

#### `0_quality_metrics.py` — Physical Monotonicity & Separation (`Retroalimentado_Gas`, `Sintetico`, `Sintetico_Smooth`)
Evaluates simulated gas curves across `GAS_LEVELS = 10, 20, ..., 100` (excluding `gas_0`), slicing out the initial `INPUT` ground-truth seed window (`curve[input_size:]`):

- **Always (%)** (`*_Always.csv`): For each of the $\binom{10}{2} = 45$ ordered pairs $(g_{\text{low}}, g_{\text{high}})$ with $g_{\text{low}} < g_{\text{high}}$, the percentage of test roasts where $\hat{T}(g_{\text{low}}, t) < \hat{T}(g_{\text{high}}, t)$ holds at **every** predicted timestep $t$.
- **Mostly (%)** (`*_Mostly.csv`): For each of the 45 pairs, the percentage of test roasts where $\hat{T}(g_{\text{low}}, t) < \hat{T}(g_{\text{high}}, t)$ holds for **at least 50%** of predicted timesteps.
- **DTW** (`*_DTW.csv`): For each of the 9 adjacent gas pairs $(10, 20), (20, 30), \dots, (90, 100)$, the mean path-normalized L1 FastDTW distance (`fastdtw(c_low, c_high, dist=1)`, divided by warping path length) across all test roasts.

Supports selective execution via CLI:
```bash
python 0_quality_metrics.py --types Retroalimentado_Gas Sintetico Sintetico_Smooth
```

#### `0_mean_quality_metrics.py` — Summary Tables (`*_Mean.csv`)
Averages each of the 9 detailed `*_Always.csv`, `*_Mostly.csv`, and `*_DTW.csv` tables across all `gas_comparison` pairs per `(weight, input_output)`, generating the 9 summary `*_Mean.csv` files in `_METRICS/`.

---

## How to Run

1. **Configure datasets and horizons** in [`settings.py`](settings.py):
   - Set `DATA_DIRS` (e.g., `["weight_0.25"]` or `[f"weight_{w}" for w in ALL_WEIGHTS]`).
   - Set `INOUTS` as desired.
2. **Run preprocessing**:
   ```bash
   python 0_scale_data.py      # Generates _DADOS/<weight>_synthetic/
   python 2_data_format.py     # Generates _DADOS/<weight>*_formatted/
   ```
3. **Run experiments**:
   ```bash
   python 3_real.py
   python 4_retroalimentados.py
   python 5_retroalimentados_gas.py
   python 6_sintetico.py
   python 7_sintetico_smooth.py
   ```
4. **Aggregate metrics**:
   ```bash
   python 0_calculate_MAE.py
   python 0_quality_metrics.py
   python 0_mean_quality_metrics.py
   ```
