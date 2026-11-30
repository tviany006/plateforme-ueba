"""
ANCIEN PROTOCOLE — module conservé pour traçabilité, utilisé seulement par les scripts
archivés (experiments/run_training.py, run_walk_forward.py, …) et par le benchmark
historique. N'intervient dans aucun résultat actuel du mémoire.

Autoencodeur LSTM — famille "reconstruction" (cf. mémoire, chapitre 1, section
1.2-II-1, équation 1.10, et section 4 de l'introduction, équation 3).

Seul modèle des 3 qui consomme une séquence (fenêtre glissante de
WINDOW_SIZE pas de temps) plutôt qu'un vecteur agrégé par jour : il apprend à
reconstruire la trajectoire comportementale récente d'un utilisateur, et le
score d'anomalie est l'erreur de reconstruction ‖x - x̂‖².
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.models.base import AnomalyModel


class _LSTMAutoencoderNet(nn.Module):
    def __init__(self, n_features: int, hidden_size: int, latent_size: int, num_layers: int = 1):
        super().__init__()
        self.encoder = nn.LSTM(n_features, hidden_size, num_layers, batch_first=True)
        self.to_latent = nn.Linear(hidden_size, latent_size)
        self.from_latent = nn.Linear(latent_size, hidden_size)
        self.decoder = nn.LSTM(hidden_size, hidden_size, num_layers, batch_first=True)
        self.output_layer = nn.Linear(hidden_size, n_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        seq_len = x.shape[1]
        _, (h_n, _) = self.encoder(x)
        z = self.to_latent(h_n[-1])                        # (batch, latent_size)
        h0 = self.from_latent(z).unsqueeze(0)               # (1, batch, hidden_size)
        h0 = h0.repeat(self.decoder.num_layers, 1, 1)
        c0 = torch.zeros_like(h0)
        decoder_input = h0[-1].unsqueeze(1).repeat(1, seq_len, 1)  # état latent répété sur la séquence
        dec_out, _ = self.decoder(decoder_input, (h0, c0))  # (batch, seq_len, hidden_size)
        x_hat = self.output_layer(dec_out)                  # (batch, seq_len, n_features)
        return x_hat


class LSTMAutoencoderModel(AnomalyModel):
    name = "lstm_autoencoder"

    def __init__(self, **hyperparams):
        super().__init__(**hyperparams)
        self.hidden_size = hyperparams.get("hidden_size", 32)
        self.latent_size = hyperparams.get("latent_size", 8)
        self.num_layers = hyperparams.get("num_layers", 1)
        self.learning_rate = hyperparams.get("learning_rate", 1e-3)
        self.epochs = hyperparams.get("epochs", 15)
        self.batch_size = hyperparams.get("batch_size", 64)
        self.device = hyperparams.get("device", "cpu")
        self._net: _LSTMAutoencoderNet | None = None
        self._mu = None
        self._sigma = None

    def _standardize(self, X: np.ndarray, fit: bool) -> np.ndarray:
        if fit:
            self._mu = X.mean(axis=(0, 1), keepdims=True)
            self._sigma = X.std(axis=(0, 1), keepdims=True) + 1e-6
        return (X - self._mu) / self._sigma

    def fit(self, X: np.ndarray) -> "LSTMAutoencoderModel":
        """X : tableau (n_windows, window_size, n_features), cf. src.data.features.build_windows."""
        n_features = X.shape[2]
        self._net = _LSTMAutoencoderNet(n_features, self.hidden_size, self.latent_size, self.num_layers)
        self._net.to(self.device)

        Xs = self._standardize(X, fit=True)
        loader = DataLoader(
            TensorDataset(torch.tensor(Xs, dtype=torch.float32)),
            batch_size=self.batch_size, shuffle=True,
        )
        optimizer = torch.optim.Adam(self._net.parameters(), lr=self.learning_rate)
        criterion = nn.MSELoss()

        self._net.train()
        for _ in range(self.epochs):
            for (batch,) in loader:
                batch = batch.to(self.device)
                optimizer.zero_grad()
                x_hat = self._net(batch)
                loss = criterion(x_hat, batch)
                loss.backward()
                optimizer.step()

        self.is_fitted = True
        return self

    def _reconstruction_error(self, X: np.ndarray) -> np.ndarray:
        """Erreur de reconstruction par fenêtre ET par variable : (n, window, n_features)."""
        self._net.eval()
        Xs = self._standardize(X, fit=False)
        with torch.no_grad():
            x_hat = self._net(torch.tensor(Xs, dtype=torch.float32).to(self.device)).cpu().numpy()
        return (Xs - x_hat) ** 2

    def raw_score(self, X: np.ndarray) -> np.ndarray:
        err = self._reconstruction_error(X)
        return err.mean(axis=(1, 2))  # moyenne sur le temps et les variables

    def error_per_feature(self, X: np.ndarray) -> np.ndarray:
        """Erreur de reconstruction moyenne par variable (moyennée sur le temps),
        utilisée par la page Explicabilité : (n, n_features)."""
        err = self._reconstruction_error(X)
        return err.mean(axis=1)
