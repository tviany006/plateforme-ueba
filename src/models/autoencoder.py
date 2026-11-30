"""Autoencodeur semi-supervisé entraîné uniquement sur les jours normaux."""
from __future__ import annotations

from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.models.base import AnomalyModel, SEMI_SUPERVISED


class _Autoencoder(nn.Module):
    def __init__(self, n_features: int, hidden_size: int, latent_size: int):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(n_features, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, latent_size),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, n_features),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(x))


class AutoencoderModel(AnomalyModel):
    name = "autoencoder"
    paradigm = SEMI_SUPERVISED

    def __init__(self, **hyperparams: Any):
        super().__init__(**hyperparams)
        self.hidden_size = int(hyperparams.get("hidden_size", 32))
        self.latent_size = int(hyperparams.get("latent_size", 8))
        self.learning_rate = float(hyperparams.get("learning_rate", 1e-3))
        self.epochs = int(hyperparams.get("epochs", 15))
        self.batch_size = int(hyperparams.get("batch_size", 64))
        self.max_train_samples = int(hyperparams.get("max_train_samples", 50_000))
        self.device = torch.device(hyperparams.get("device", "cpu"))
        self._net: _Autoencoder | None = None
        self._mu: np.ndarray | None = None
        self._sigma: np.ndarray | None = None

    def fit(self, X: np.ndarray, y: np.ndarray | None = None) -> "AutoencoderModel":
        X, _ = self.training_subset(np.asarray(X, dtype=np.float32), y)
        if len(X) == 0:
            raise ValueError("L'autoencodeur ne dispose d'aucun exemple normal pour l'entraînement.")
        if len(X) > self.max_train_samples:
            rng = np.random.default_rng(42)
            X = X[rng.choice(len(X), self.max_train_samples, replace=False)]
        self.n_fit_samples = len(X)
        self._mu = X.mean(axis=0, keepdims=True)
        self._sigma = X.std(axis=0, keepdims=True) + 1e-6
        X_scaled = (X - self._mu) / self._sigma
        self._net = _Autoencoder(X.shape[1], self.hidden_size, self.latent_size).to(self.device)
        loader = DataLoader(
            TensorDataset(torch.as_tensor(X_scaled, dtype=torch.float32)),
            batch_size=self.batch_size,
            shuffle=True,
        )
        optimizer = torch.optim.Adam(self._net.parameters(), lr=self.learning_rate)
        criterion = nn.MSELoss()
        for _ in range(self.epochs):
            self._net.train()
            for (batch,) in loader:
                batch = batch.to(self.device)
                optimizer.zero_grad()
                loss = criterion(self._net(batch), batch)
                loss.backward()
                optimizer.step()
        self.is_fitted = True
        return self

    def raw_score(self, X: np.ndarray) -> np.ndarray:
        if self._net is None or self._mu is None or self._sigma is None:
            raise RuntimeError("L'autoencodeur doit être entraîné avant le scoring.")
        X_scaled = (np.asarray(X, dtype=np.float32) - self._mu) / self._sigma
        self._net.eval()
        errors = []
        with torch.no_grad():
            for start in range(0, len(X_scaled), 8192):
                batch = torch.as_tensor(
                    X_scaled[start : start + 8192], dtype=torch.float32, device=self.device
                )
                errors.append(((self._net(batch) - batch) ** 2).mean(dim=1).cpu().numpy())
        return np.concatenate(errors) if errors else np.empty(0, dtype=float)
