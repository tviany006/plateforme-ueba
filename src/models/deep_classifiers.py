"""Classifieurs PyTorch MLP, LSTM et GRU pour le benchmark supervisé."""
from __future__ import annotations

from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.models.base import AnomalyModel, SUPERVISED


class _MLP(nn.Module):
    def __init__(self, n_features: int, hidden_sizes: tuple[int, ...], dropout: float):
        super().__init__()
        layers: list[nn.Module] = []
        n_in = n_features
        for width in hidden_sizes:
            layers.extend((nn.Linear(n_in, width), nn.ReLU(), nn.Dropout(dropout)))
            n_in = width
        layers.append(nn.Linear(n_in, 1))
        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x).squeeze(-1)


class _RecurrentClassifier(nn.Module):
    def __init__(
        self, n_features: int, hidden_size: int, num_layers: int, dropout: float, cell: str
    ):
        super().__init__()
        recurrent = nn.LSTM if cell == "lstm" else nn.GRU
        self.recurrent = recurrent(
            n_features,
            hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=True,
        )
        self.dropout = nn.Dropout(dropout)
        self.output = nn.Linear(hidden_size, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        output, _ = self.recurrent(x)
        return self.output(self.dropout(output[:, -1, :])).squeeze(-1)


class _TorchBinaryClassifier(AnomalyModel):
    paradigm = SUPERVISED
    consumes_sequences = False
    max_score_batch_size = 8192

    def __init__(self, **hyperparams: Any):
        super().__init__(**hyperparams)
        self.hidden_sizes = tuple(hyperparams.get("hidden_sizes", (64, 32)))
        self.hidden_size = int(hyperparams.get("hidden_size", 32))
        self.num_layers = int(hyperparams.get("num_layers", 1))
        self.dropout = float(hyperparams.get("dropout", 0.2))
        self.learning_rate = float(hyperparams.get("learning_rate", 1e-3))
        self.weight_decay = float(hyperparams.get("weight_decay", 1e-4))
        self.epochs = int(hyperparams.get("epochs", 20))
        self.batch_size = int(hyperparams.get("batch_size", 256))
        self.patience = int(hyperparams.get("patience", 5))
        self.max_train_samples = int(hyperparams.get("max_train_samples", 50_000))
        self.device = torch.device(hyperparams.get("device", "cpu"))
        self._net: nn.Module | None = None
        self._mu: np.ndarray | None = None
        self._sigma: np.ndarray | None = None

    def _make_network(self, n_features: int) -> nn.Module:
        raise NotImplementedError

    def _standardize(self, X: np.ndarray, fit: bool) -> np.ndarray:
        axes = (0, 1) if self.consumes_sequences else (0,)
        if fit:
            self._mu = X.mean(axis=axes, keepdims=True)
            self._sigma = X.std(axis=axes, keepdims=True) + 1e-6
        if self._mu is None or self._sigma is None:
            raise RuntimeError(f"{self.name} doit être entraîné avant le scoring.")
        return (X - self._mu) / self._sigma

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray | None = None,
        validation_data: tuple[np.ndarray, np.ndarray] | None = None,
    ) -> "_TorchBinaryClassifier":
        X = np.asarray(X, dtype=np.float32)
        if y is None:
            raise ValueError(f"{self.name} nécessite les labels d'entraînement.")
        y = np.asarray(y, dtype=np.float32).reshape(-1)
        if len(X) != len(y) or np.unique(y).size < 2:
            raise ValueError(f"{self.name} requiert X et y alignés contenant les deux classes.")
        if len(X) > self.max_train_samples:
            rng = np.random.default_rng(42)
            positives = np.flatnonzero(y == 1)
            negatives = np.flatnonzero(y == 0)
            pos_keep = min(len(positives), max(1, self.max_train_samples // 2))
            neg_keep = self.max_train_samples - pos_keep
            selected = np.concatenate(
                (
                    rng.choice(positives, pos_keep, replace=False),
                    rng.choice(negatives, min(len(negatives), neg_keep), replace=False),
                )
            )
            rng.shuffle(selected)
            X, y = X[selected], y[selected]

        self.n_fit_samples = len(X)
        X_scaled = self._standardize(X, fit=True)
        self._net = self._make_network(X.shape[-1]).to(self.device)
        positives = float(np.count_nonzero(y == 1))
        negatives = float(np.count_nonzero(y == 0))
        if positives == 0 or negatives == 0:
            raise ValueError(f"{self.name} requiert des exemples des deux classes après échantillonnage.")
        criterion = nn.BCEWithLogitsLoss(
            pos_weight=torch.tensor(negatives / positives, device=self.device)
        )
        optimizer = torch.optim.AdamW(
            self._net.parameters(), lr=self.learning_rate, weight_decay=self.weight_decay
        )
        train_loader = DataLoader(
            TensorDataset(
                torch.as_tensor(X_scaled, dtype=torch.float32),
                torch.as_tensor(y, dtype=torch.float32),
            ),
            batch_size=self.batch_size,
            shuffle=True,
        )
        validation = None
        if validation_data is not None:
            X_val, y_val = validation_data
            validation = (
                torch.as_tensor(self._standardize(np.asarray(X_val, dtype=np.float32), fit=False),
                                dtype=torch.float32, device=self.device),
                torch.as_tensor(np.asarray(y_val, dtype=np.float32), dtype=torch.float32,
                                device=self.device),
            )

        best_loss = float("inf")
        best_state = None
        stale_epochs = 0
        # Journal de l'apprentissage (sans effet sur le modèle) : époques effectuées,
        # meilleure époque et pertes de validation, pour diagnostiquer un arrêt anticipé précoce.
        self.epochs_run_ = 0
        self.best_epoch_ = None
        self.validation_losses_: list[float] = []
        for epoch in range(self.epochs):
            self.epochs_run_ = epoch + 1
            self._net.train()
            for batch_x, batch_y in train_loader:
                batch_x = batch_x.to(self.device)
                batch_y = batch_y.to(self.device)
                optimizer.zero_grad()
                loss = criterion(self._net(batch_x), batch_y)
                loss.backward()
                optimizer.step()
            if validation is None:
                continue
            self._net.eval()
            with torch.no_grad():
                val_loss = float(criterion(self._net(validation[0]), validation[1]).item())
            self.validation_losses_.append(val_loss)
            if val_loss < best_loss:
                best_loss = val_loss
                self.best_epoch_ = epoch + 1
                best_state = {key: value.detach().clone() for key, value in self._net.state_dict().items()}
                stale_epochs = 0
            else:
                stale_epochs += 1
                if stale_epochs >= self.patience:
                    break
        if best_state is not None:
            self._net.load_state_dict(best_state)
        self.is_fitted = True
        return self

    def raw_score(self, X: np.ndarray) -> np.ndarray:
        if self._net is None:
            raise RuntimeError(f"{self.name} doit être entraîné avant le scoring.")
        X_scaled = self._standardize(np.asarray(X, dtype=np.float32), fit=False)
        self._net.eval()
        scores = []
        with torch.no_grad():
            for start in range(0, len(X_scaled), self.max_score_batch_size):
                batch = torch.as_tensor(
                    X_scaled[start : start + self.max_score_batch_size],
                    dtype=torch.float32,
                    device=self.device,
                )
                scores.append(torch.sigmoid(self._net(batch)).cpu().numpy())
        return np.concatenate(scores) if scores else np.empty(0, dtype=float)


class MLPModel(_TorchBinaryClassifier):
    name = "mlp"

    def _make_network(self, n_features: int) -> nn.Module:
        return _MLP(n_features, self.hidden_sizes, self.dropout)


class _RecurrentSequenceClassifier(_TorchBinaryClassifier):
    consumes_sequences = True
    cell = "lstm"

    def _make_network(self, n_features: int) -> nn.Module:
        return _RecurrentClassifier(
            n_features, self.hidden_size, self.num_layers, self.dropout, self.cell
        )


class LSTMClassifier(_RecurrentSequenceClassifier):
    name = "lstm"
    cell = "lstm"


class GRUClassifier(_RecurrentSequenceClassifier):
    name = "gru"
    cell = "gru"
