"""
Transaction Anomaly Detector — Autoencoder + Isolation Forest Ensemble
Monitors agent wallet activity for suspicious patterns.
Inference target: <1ms per transaction on RTX 5090.
"""

import sys
import json
import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from pathlib import Path
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    precision_score, recall_score, f1_score, roc_auc_score, classification_report
)
from torch.utils.data import DataLoader, TensorDataset
from rich.console import Console

sys.path.insert(0, str(Path(__file__).parent.parent))
from config import AnomalyDetectorConfig, DeviceConfig
from src.data_utils import load_anomaly_data

console = Console()


# =============================================================================
# Autoencoder Model
# =============================================================================
class TransactionAutoencoder(nn.Module):
    def __init__(self, input_dim: int, hidden_dims: list[int], latent_dim: int):
        super().__init__()

        # Encoder
        encoder_layers = []
        prev_dim = input_dim
        for h_dim in hidden_dims:
            encoder_layers.extend([
                nn.Linear(prev_dim, h_dim),
                nn.BatchNorm1d(h_dim),
                nn.GELU(),
                nn.Dropout(0.1),
            ])
            prev_dim = h_dim
        encoder_layers.append(nn.Linear(prev_dim, latent_dim))
        self.encoder = nn.Sequential(*encoder_layers)

        # Decoder (mirror)
        decoder_layers = []
        prev_dim = latent_dim
        for h_dim in reversed(hidden_dims):
            decoder_layers.extend([
                nn.Linear(prev_dim, h_dim),
                nn.BatchNorm1d(h_dim),
                nn.GELU(),
                nn.Dropout(0.1),
            ])
            prev_dim = h_dim
        decoder_layers.append(nn.Linear(prev_dim, input_dim))
        self.decoder = nn.Sequential(*decoder_layers)

    def forward(self, x):
        z = self.encoder(x)
        reconstructed = self.decoder(z)
        return reconstructed

    def get_reconstruction_error(self, x):
        reconstructed = self.forward(x)
        return ((x - reconstructed) ** 2).mean(dim=1)


def train(cfg: AnomalyDetectorConfig = None, dev: DeviceConfig = None):
    cfg = cfg or AnomalyDetectorConfig()
    dev = dev or DeviceConfig()

    save_dir = Path(cfg.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(dev.device if torch.cuda.is_available() else "cpu")

    if dev.tf32 and torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True

    console.print("[cyan]Loading transaction data (real + synthetic)...[/]")
    df = load_anomaly_data()
    console.print(f"Combined data: {len(df)} samples (anomalous: {df['is_anomaly'].sum()})")

    feature_cols = cfg.feature_names
    X = df[feature_cols].values.astype(np.float32)
    y = df["is_anomaly"].values

    # Scale features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    joblib.dump(scaler, save_dir / "scaler.joblib")

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42, stratify=y
    )

    # Train only on normal transactions (unsupervised)
    X_train_normal = X_train[y_train == 0]

    # ==========================================================================
    # 1. Autoencoder Training
    # ==========================================================================
    console.print("\n[bold cyan]Training Autoencoder...[/]")

    train_tensor = torch.tensor(X_train_normal, dtype=torch.float32)
    train_loader = DataLoader(
        TensorDataset(train_tensor, train_tensor),
        batch_size=cfg.batch_size, shuffle=True,
        pin_memory=dev.pin_memory, num_workers=min(dev.num_workers, 4),
    )

    autoencoder = TransactionAutoencoder(
        input_dim=cfg.input_dim,
        hidden_dims=cfg.hidden_dims,
        latent_dim=cfg.latent_dim,
    ).to(device)

    if dev.compile_model and hasattr(torch, "compile"):
        autoencoder = torch.compile(autoencoder)

    optimizer = torch.optim.AdamW(autoencoder.parameters(), lr=cfg.learning_rate)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs)
    criterion = nn.MSELoss()

    best_loss = float("inf")
    for epoch in range(cfg.epochs):
        autoencoder.train()
        total_loss = 0.0
        for batch_x, _ in train_loader:
            batch_x = batch_x.to(device)
            reconstructed = autoencoder(batch_x)
            loss = criterion(reconstructed, batch_x)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        scheduler.step()
        avg_loss = total_loss / len(train_loader)

        if (epoch + 1) % 20 == 0:
            console.print(f"  Epoch {epoch + 1}/{cfg.epochs} | Loss: {avg_loss:.6f}")

        if avg_loss < best_loss:
            best_loss = avg_loss
            model_to_save = autoencoder._orig_mod if hasattr(autoencoder, "_orig_mod") else autoencoder
            torch.save(model_to_save.state_dict(), save_dir / "autoencoder.pt")

    # Compute threshold on training normal data
    autoencoder.eval()
    with torch.no_grad():
        train_errors = autoencoder.get_reconstruction_error(
            train_tensor.to(device)
        ).cpu().numpy()
    ae_threshold = np.percentile(train_errors, 97)  # 97th percentile as threshold
    console.print(f"  Autoencoder threshold: {ae_threshold:.6f}")

    # ==========================================================================
    # 2. Isolation Forest Training
    # ==========================================================================
    console.print("\n[bold cyan]Training Isolation Forest...[/]")

    iso_forest = IsolationForest(
        n_estimators=cfg.n_estimators,
        contamination=cfg.contamination,
        random_state=42,
        n_jobs=-1,
    )
    iso_forest.fit(X_train_normal)
    joblib.dump(iso_forest, save_dir / "isolation_forest.joblib")
    console.print("  Isolation Forest trained and saved.")

    # ==========================================================================
    # 3. Ensemble Evaluation
    # ==========================================================================
    console.print("\n[bold cyan]Evaluating Ensemble...[/]")

    # Autoencoder scores
    test_tensor = torch.tensor(X_test, dtype=torch.float32).to(device)
    with torch.no_grad():
        ae_errors = autoencoder.get_reconstruction_error(test_tensor).cpu().numpy()
    ae_preds = (ae_errors > ae_threshold).astype(int)

    # Isolation Forest scores
    iso_scores = iso_forest.decision_function(X_test)
    iso_preds = (iso_forest.predict(X_test) == -1).astype(int)

    # Ensemble: flag anomaly if either model detects it
    ensemble_preds = ((ae_preds + iso_preds) >= 1).astype(int)

    for name, preds in [("Autoencoder", ae_preds), ("IsoForest", iso_preds), ("Ensemble", ensemble_preds)]:
        f1 = f1_score(y_test, preds)
        prec = precision_score(y_test, preds)
        rec = recall_score(y_test, preds)
        console.print(f"  {name:12s} | Precision: {prec:.4f} | Recall: {rec:.4f} | F1: {f1:.4f}")

    console.print("\n[bold]Ensemble Classification Report:[/]")
    console.print(classification_report(y_test, ensemble_preds, target_names=["normal", "anomaly"]))

    # Save config
    with open(save_dir / "config.json", "w") as f:
        json.dump({
            "ae_threshold": float(ae_threshold),
            "input_dim": cfg.input_dim,
            "hidden_dims": cfg.hidden_dims,
            "latent_dim": cfg.latent_dim,
            "feature_names": cfg.feature_names,
        }, f, indent=2)

    return f1_score(y_test, ensemble_preds)


class AnomalyDetectorInference:
    """Production inference wrapper for transaction anomaly detection."""

    def __init__(self, model_dir: str, device: str = "cuda"):
        model_dir = Path(model_dir)
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")

        with open(model_dir / "config.json") as f:
            self.config = json.load(f)

        self.scaler = joblib.load(model_dir / "scaler.joblib")
        self.xgb_clf = joblib.load(model_dir / "xgb_classifier.joblib")

        self.autoencoder = TransactionAutoencoder(
            input_dim=self.config["input_dim"],
            hidden_dims=self.config["hidden_dims"],
            latent_dim=self.config["latent_dim"],
        )
        self.autoencoder.load_state_dict(torch.load(model_dir / "autoencoder.pt", weights_only=True))
        self.autoencoder.to(self.device).eval()

        self.ae_threshold = self.config["ae_threshold"]

    @torch.no_grad()
    def predict(self, features: dict) -> dict:
        x = np.array([[features.get(f, 0) for f in self.config["feature_names"]]], dtype=np.float32)
        x_scaled = self.scaler.transform(x)

        x_tensor = torch.tensor(x_scaled, dtype=torch.float32).to(self.device)
        ae_error = self.autoencoder.get_reconstruction_error(x_tensor).item()
        ae_anomaly = ae_error > self.ae_threshold

        xgb_proba = float(self.xgb_clf.predict_proba(x_scaled)[0][1])
        xgb_anomaly = xgb_proba > 0.5

        is_anomaly = ae_anomaly or xgb_anomaly
        confidence = max(xgb_proba, ae_error / max(self.ae_threshold, 1e-6))

        return {
            "is_anomaly": bool(is_anomaly),
            "confidence": float(min(1.0, confidence)),
            "ae_error": float(ae_error),
            "xgb_score": float(xgb_proba),
        }


if __name__ == "__main__":
    train()
