"""
Representation Learning for Churn & Fraud via Autoencoders.

Learns compact tabular embeddings that capture latent behavioral patterns.
Architecture: Encoder → Bottleneck → Decoder with reconstruction loss.

Use cases:
  1. Pre-train embeddings → feed to XGBoost (semi-supervised)
  2. Reconstruction error as anomaly score (unsupervised fraud detection)
  3. Latent space clustering for customer segmentation
"""
import logging
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

logger = logging.getLogger(__name__)


class TabularAutoencoder(nn.Module):
    """
    Autoencoder for tabular data representation learning.
    Encoder compresses features to latent embedding.
    Decoder reconstructs original features.
    """

    def __init__(self, input_dim: int, latent_dim: int = 16,
                 hidden_dims: List[int] = None, dropout: float = 0.2):
        super().__init__()
        if hidden_dims is None:
            hidden_dims = [128, 64, 32]

        # Encoder
        encoder_layers = []
        prev_dim = input_dim
        for h in hidden_dims:
            encoder_layers += [nn.Linear(prev_dim, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(dropout)]
            prev_dim = h
        encoder_layers.append(nn.Linear(prev_dim, latent_dim))
        self.encoder = nn.Sequential(*encoder_layers)

        # Decoder
        decoder_layers = []
        prev_dim = latent_dim
        for h in reversed(hidden_dims):
            decoder_layers += [nn.Linear(prev_dim, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(dropout)]
            prev_dim = h
        decoder_layers.append(nn.Linear(prev_dim, input_dim))
        self.decoder = nn.Sequential(*decoder_layers)

        self.input_dim = input_dim
        self.latent_dim = latent_dim

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(z)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        z = self.encode(x)
        x_hat = self.decode(z)
        return x_hat, z


@dataclass
class AutoencoderResult:
    latent_dim: int
    n_epochs: int
    final_train_loss: float
    final_val_loss: float
    loss_history: List[float]
    reconstruction_errors: Optional[np.ndarray] = None
    anomaly_auc: Optional[float] = None


class RepresentationLearner:
    """
    Trains autoencoder for tabular representation learning.
    Extracts embeddings and reconstruction errors for downstream tasks.
    """

    def __init__(self, latent_dim: int = 16, hidden_dims: List[int] = None,
                 lr: float = 1e-3, batch_size: int = 1024, device: str = "cpu"):
        self.latent_dim = latent_dim
        self.hidden_dims = hidden_dims or [128, 64, 32]
        self.lr = lr
        self.batch_size = batch_size
        self.device = torch.device(device)
        self.model: Optional[TabularAutoencoder] = None
        self.result: Optional[AutoencoderResult] = None

    def fit(self, X: np.ndarray, n_epochs: int = 30,
            val_split: float = 0.1) -> AutoencoderResult:
        """Train autoencoder on feature matrix."""
        n_val = int(len(X) * val_split)
        X_train, X_val = X[n_val:], X[:n_val]

        logger.info(f"Training autoencoder: input={X.shape[1]}, latent={self.latent_dim}, "
                    f"hidden={self.hidden_dims}, epochs={n_epochs}")

        self.model = TabularAutoencoder(
            input_dim=X.shape[1],
            latent_dim=self.latent_dim,
            hidden_dims=self.hidden_dims,
        ).to(self.device)

        optimizer = optim.Adam(self.model.parameters(), lr=self.lr, weight_decay=1e-5)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=n_epochs)
        criterion = nn.MSELoss()

        train_tensor = torch.FloatTensor(X_train).to(self.device)
        val_tensor = torch.FloatTensor(X_val).to(self.device)
        loader = DataLoader(TensorDataset(train_tensor), batch_size=self.batch_size, shuffle=True)

        loss_history = []
        t0 = time.perf_counter()

        for epoch in range(n_epochs):
            self.model.train()
            epoch_loss = 0.0
            for (batch,) in loader:
                optimizer.zero_grad()
                x_hat, _ = self.model(batch)
                loss = criterion(x_hat, batch)
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                optimizer.step()
                epoch_loss += loss.item()
            avg_loss = epoch_loss / len(loader)
            loss_history.append(round(avg_loss, 6))
            scheduler.step()

            if (epoch + 1) % 10 == 0:
                self.model.eval()
                with torch.no_grad():
                    x_hat_val, _ = self.model(val_tensor)
                    val_loss = criterion(x_hat_val, val_tensor).item()
                logger.info(f"  Epoch {epoch+1}/{n_epochs}: train={avg_loss:.5f} val={val_loss:.5f}")

        # Final val loss
        self.model.eval()
        with torch.no_grad():
            x_hat_val, _ = self.model(val_tensor)
            final_val_loss = criterion(x_hat_val, val_tensor).item()

        elapsed = time.perf_counter() - t0
        logger.info(f"Training complete in {elapsed:.1f}s | Final loss: {loss_history[-1]:.5f}")

        self.result = AutoencoderResult(
            latent_dim=self.latent_dim,
            n_epochs=n_epochs,
            final_train_loss=round(loss_history[-1], 6),
            final_val_loss=round(final_val_loss, 6),
            loss_history=loss_history,
        )
        return self.result

    def get_embeddings(self, X: np.ndarray) -> np.ndarray:
        """Extract latent embeddings for downstream ML."""
        if self.model is None:
            raise RuntimeError("Model not trained. Call fit() first.")
        self.model.eval()
        with torch.no_grad():
            tensor = torch.FloatTensor(X).to(self.device)
            # Process in batches to avoid OOM
            embeddings = []
            for i in range(0, len(tensor), self.batch_size):
                batch = tensor[i:i + self.batch_size]
                z = self.model.encode(batch)
                embeddings.append(z.cpu().numpy())
        return np.vstack(embeddings)

    def get_reconstruction_errors(self, X: np.ndarray) -> np.ndarray:
        """Reconstruction error per sample — high error = anomaly."""
        if self.model is None:
            raise RuntimeError("Model not trained. Call fit() first.")
        self.model.eval()
        errors = []
        with torch.no_grad():
            tensor = torch.FloatTensor(X).to(self.device)
            for i in range(0, len(tensor), self.batch_size):
                batch = tensor[i:i + self.batch_size]
                x_hat, _ = self.model(batch)
                err = ((x_hat - batch) ** 2).mean(dim=1)
                errors.append(err.cpu().numpy())
        return np.concatenate(errors)

    def evaluate_anomaly_detection(self, X: np.ndarray, y: np.ndarray) -> Dict:
        """Evaluate reconstruction error as anomaly score."""
        from sklearn.metrics import roc_auc_score, average_precision_score
        errors = self.get_reconstruction_errors(X)
        auc = roc_auc_score(y, errors)
        pr_auc = average_precision_score(y, errors)
        threshold = np.percentile(errors, 98)
        pred = (errors >= threshold).astype(int)
        from sklearn.metrics import f1_score
        f1 = f1_score(y, pred, zero_division=0)
        logger.info(f"Autoencoder anomaly detection: AUC={auc:.4f} PR-AUC={pr_auc:.4f} F1={f1:.4f}")
        return {"auc_roc": round(auc, 4), "pr_auc": round(pr_auc, 4), "f1": round(f1, 4),
                "threshold_p98": round(float(threshold), 6)}
