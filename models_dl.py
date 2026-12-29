"""Scikit-learn-compatible PyTorch regressors (DNN and LSTM) for roast forecasting.

Both models inherit from `_BaseTorchRegressor` so they plug directly into the
same `clone()` / `fit()` / `predict()` workflow as scikit-learn and XGBoost.
"""

from __future__ import annotations

import copy
import warnings
from typing import Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.base import BaseEstimator, RegressorMixin


def _set_seed(seed: int) -> None:
    """Seed NumPy and PyTorch (CPU + CUDA) RNGs for reproducible training."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _resolve_device(requested: str) -> torch.device:
    """Use CUDA when requested and available; otherwise fall back to CPU."""
    if requested == "cuda":
        if torch.cuda.is_available():
            return torch.device("cuda")
        warnings.warn(
            "CUDA was requested for PyTorch model but torch.cuda.is_available() is False; falling back to CPU.",
            RuntimeWarning,
            stacklevel=2,
        )
    return torch.device("cpu")


class _DNNNet(nn.Module):
    """Feed-forward MLP: Linear -> ReLU (-> Dropout) blocks ending in a linear head."""

    def __init__(self, in_dim: int, out_dim: int, hidden_dims: Tuple[int, ...], dropout: float) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        prev_dim = in_dim
        for idx, hidden_dim in enumerate(hidden_dims):
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(nn.ReLU())
            # Apply dropout after every hidden layer except the last one.
            if dropout > 0 and idx < len(hidden_dims) - 1:
                layers.append(nn.Dropout(dropout))
            prev_dim = hidden_dim
        layers.append(nn.Linear(prev_dim, out_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class _LSTMNet(nn.Module):
    """Stacked LSTM encoder followed by a 2-layer MLP head over the final time step."""

    def __init__(
        self,
        n_features: int,
        out_dim: int,
        hidden_size: int,
        num_layers: int,
        head_dim: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=n_features,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=True,
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_size, head_dim),
            nn.ReLU(),
            nn.Linear(head_dim, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Take the hidden representation at the most recent time step (index -1).
        output, _ = self.lstm(x)
        return self.head(output[:, -1, :])


class _BaseTorchRegressor(BaseEstimator, RegressorMixin):
    """Shared training loop (AdamW, LR plateau decay, early stopping) for PyTorch models."""

    def __init__(
        self,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        batch_size: int = 512,
        max_epochs: int = 50,
        patience: int = 7,
        val_fraction: float = 0.1,
        grad_clip: float = 1.0,
        predict_batch_size: int = 8192,
        random_state: int = 42,
        device: str = "cuda",
    ) -> None:
        self.lr = lr
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.patience = patience
        self.val_fraction = val_fraction
        self.grad_clip = grad_clip
        self.predict_batch_size = predict_batch_size
        self.random_state = random_state
        self.device = device

    def _prepare_x(self, x: np.ndarray) -> np.ndarray:
        """Convert input array to contiguous float32 (overridden by sequence models)."""
        return np.ascontiguousarray(x, dtype=np.float32)

    def _build_network(self, x_prepared: np.ndarray, out_dim: int) -> nn.Module:
        raise NotImplementedError

    def fit(self, X: np.ndarray, y: np.ndarray) -> "_BaseTorchRegressor":
        """Train the network with an internal train/validation split and early stopping."""
        _set_seed(self.random_state)
        dev = _resolve_device(self.device)
        self.device_ = dev

        x_arr = self._prepare_x(np.asarray(X, dtype=np.float32))
        y_arr = np.asarray(y, dtype=np.float32)
        if y_arr.ndim == 1:
            y_arr = y_arr.reshape(-1, 1)
        y_arr = np.ascontiguousarray(y_arr, dtype=np.float32)

        n_samples = len(x_arr)
        out_dim = y_arr.shape[1]
        self.out_dim_ = out_dim

        # Hold out a random validation slice (default 10%) for LR scheduling & early stopping.
        rng = np.random.default_rng(self.random_state)
        perm = rng.permutation(n_samples)
        n_val = max(1, int(n_samples * self.val_fraction)) if n_samples >= 20 else 0
        val_idx = perm[:n_val]
        train_idx = perm[n_val:] if n_val > 0 else perm

        model = self._build_network(x_arr, out_dim).to(dev)
        optimizer = torch.optim.AdamW(model.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=3)
        criterion = nn.MSELoss()

        # Keep tensors resident in VRAM when they fit comfortably (< 2.5 GB) to avoid per-batch copy overhead.
        approx_bytes = x_arr.nbytes + y_arr.nbytes
        keep_on_gpu = dev.type == "cuda" and approx_bytes < int(2.5 * 1024**3)

        x_train_t = torch.from_numpy(x_arr[train_idx])
        y_train_t = torch.from_numpy(y_arr[train_idx])
        x_val_t = torch.from_numpy(x_arr[val_idx]) if n_val > 0 else None
        y_val_t = torch.from_numpy(y_arr[val_idx]) if n_val > 0 else None

        if keep_on_gpu:
            x_train_t = x_train_t.to(dev, non_blocking=True)
            y_train_t = y_train_t.to(dev, non_blocking=True)
            if x_val_t is not None:
                x_val_t = x_val_t.to(dev, non_blocking=True)
                y_val_t = y_val_t.to(dev, non_blocking=True)

        n_train = len(train_idx)
        best_val_loss = float("inf")
        best_state = copy.deepcopy(model.state_dict())
        epochs_no_improve = 0
        torch_gen = torch.Generator(device=dev if keep_on_gpu else "cpu")
        torch_gen.manual_seed(self.random_state)

        for _epoch in range(self.max_epochs):
            # --- Training pass ---
            model.train()
            order = torch.randperm(n_train, generator=torch_gen, device=x_train_t.device)
            train_loss_sum = 0.0
            for start in range(0, n_train, self.batch_size):
                idx = order[start : start + self.batch_size]
                xb = x_train_t[idx]
                yb = y_train_t[idx]
                if not keep_on_gpu:
                    xb = xb.to(dev, non_blocking=True)
                    yb = yb.to(dev, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                loss = criterion(model(xb), yb)
                loss.backward()
                if self.grad_clip > 0:
                    nn.utils.clip_grad_norm_(model.parameters(), self.grad_clip)
                optimizer.step()
                train_loss_sum += float(loss.item()) * len(idx)

            # --- Validation pass ---
            if x_val_t is not None and y_val_t is not None:
                model.eval()
                val_loss_sum = 0.0
                with torch.inference_mode():
                    for start in range(0, n_val, self.predict_batch_size):
                        xb = x_val_t[start : start + self.predict_batch_size]
                        yb = y_val_t[start : start + self.predict_batch_size]
                        if not keep_on_gpu:
                            xb = xb.to(dev, non_blocking=True)
                            yb = yb.to(dev, non_blocking=True)
                        val_loss_sum += float(criterion(model(xb), yb).item()) * len(xb)
                monitor_loss = val_loss_sum / n_val
            else:
                monitor_loss = train_loss_sum / max(1, n_train)

            # Update LR schedule and check early-stopping criterion.
            scheduler.step(monitor_loss)
            if monitor_loss < best_val_loss - 1e-6:
                best_val_loss = monitor_loss
                best_state = copy.deepcopy(model.state_dict())
                epochs_no_improve = 0
            else:
                epochs_no_improve += 1
                if epochs_no_improve >= self.patience:
                    break

        # Restore best-performing weights and release temporary GPU buffers.
        model.load_state_dict(best_state)
        model.eval()
        self.model_ = model
        self.best_val_loss_ = best_val_loss

        del x_train_t, y_train_t, x_val_t, y_val_t
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Run batched inference and return predictions as float64."""
        x_arr = self._prepare_x(np.asarray(X, dtype=np.float32))
        n_samples = len(x_arr)
        preds = np.empty((n_samples, self.out_dim_), dtype=np.float32)
        self.model_.eval()
        with torch.inference_mode():
            for start in range(0, n_samples, self.predict_batch_size):
                end = min(start + self.predict_batch_size, n_samples)
                xb = torch.from_numpy(x_arr[start:end]).to(self.device_, non_blocking=True)
                preds[start:end] = self.model_(xb).detach().cpu().numpy()
        return preds.astype(np.float64)


class PyTorchDNNRegressor(_BaseTorchRegressor):
    """Multi-output MLP regressor consuming flattened sliding-window features."""

    def __init__(
        self,
        hidden_dims: Tuple[int, ...] = (256, 128, 64),
        dropout: float = 0.1,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        batch_size: int = 512,
        max_epochs: int = 50,
        patience: int = 7,
        val_fraction: float = 0.1,
        grad_clip: float = 1.0,
        predict_batch_size: int = 8192,
        random_state: int = 42,
        device: str = "cuda",
    ) -> None:
        super().__init__(
            lr=lr,
            weight_decay=weight_decay,
            batch_size=batch_size,
            max_epochs=max_epochs,
            patience=patience,
            val_fraction=val_fraction,
            grad_clip=grad_clip,
            predict_batch_size=predict_batch_size,
            random_state=random_state,
            device=device,
        )
        self.hidden_dims = hidden_dims
        self.dropout = dropout

    def _build_network(self, x_prepared: np.ndarray, out_dim: int) -> nn.Module:
        return _DNNNet(x_prepared.shape[1], out_dim, self.hidden_dims, self.dropout)


class PyTorchLSTMRegressor(_BaseTorchRegressor):
    """Multi-output LSTM regressor that reconstructs chronological sequences from lagged features."""

    def __init__(
        self,
        n_features: int = 5,
        hidden_size: int = 128,
        num_layers: int = 2,
        head_dim: int = 64,
        dropout: float = 0.1,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        batch_size: int = 512,
        max_epochs: int = 50,
        patience: int = 7,
        val_fraction: float = 0.1,
        grad_clip: float = 1.0,
        predict_batch_size: int = 4096,
        random_state: int = 42,
        device: str = "cuda",
    ) -> None:
        super().__init__(
            lr=lr,
            weight_decay=weight_decay,
            batch_size=batch_size,
            max_epochs=max_epochs,
            patience=patience,
            val_fraction=val_fraction,
            grad_clip=grad_clip,
            predict_batch_size=predict_batch_size,
            random_state=random_state,
            device=device,
        )
        self.n_features = n_features
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.head_dim = head_dim
        self.dropout = dropout

    def _prepare_x(self, x: np.ndarray) -> np.ndarray:
        """Reshape flat lagged features into chronological `(N, seq_len, n_features)` tensors.

        Tabular columns are ordered `[f"{col}-{lag}" for col in columns for lag in range(INPUT)]`,
        where `lag=0` is the most recent step and `lag=INPUT-1` is the oldest.
        We reshape to `(N, n_features, INPUT)`, reverse the lag axis to restore chronological
        order (oldest -> newest), and transpose to `(N, INPUT, n_features)`.
        """
        n_samples, total_cols = x.shape
        if total_cols % self.n_features != 0:
            raise ValueError(f"Expected feature count divisible by {self.n_features}, got {total_cols}")
        seq_len = total_cols // self.n_features
        seq = x.reshape(n_samples, self.n_features, seq_len)[:, :, ::-1].transpose(0, 2, 1)
        return np.ascontiguousarray(seq, dtype=np.float32)

    def _build_network(self, x_prepared: np.ndarray, out_dim: int) -> nn.Module:
        return _LSTMNet(
            n_features=self.n_features,
            out_dim=out_dim,
            hidden_size=self.hidden_size,
            num_layers=self.num_layers,
            head_dim=self.head_dim,
            dropout=self.dropout,
        )
