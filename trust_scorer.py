"""
Trust Score Predictor — XGBoost + LightGBM Ensemble
Predicts agent reputation score (0-100) from on-chain and behavioral features.
Inference target: <1ms per prediction.
"""

import sys
import json
import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import xgboost as xgb
import lightgbm as lgb
from rich.console import Console

sys.path.insert(0, str(Path(__file__).parent.parent))
from config import TrustScorerConfig, DeviceConfig
from src.data_utils import generate_trust_score_data

console = Console()


def train(cfg: TrustScorerConfig = None, dev: DeviceConfig = None):
    cfg = cfg or TrustScorerConfig()
    dev = dev or DeviceConfig()

    save_dir = Path(cfg.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    # --- Data ---
    console.print("[cyan]Generating trust score data...[/]")
    df = generate_trust_score_data(n_samples=30000)
    console.print(f"Samples: {len(df)} | Score range: [{df['trust_score'].min():.1f}, {df['trust_score'].max():.1f}]")

    X = df[cfg.feature_names].values
    y = df["trust_score"].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # ==========================================================================
    # 1. XGBoost (GPU-accelerated)
    # ==========================================================================
    console.print("\n[bold cyan]Training XGBoost...[/]")

    xgb_model = xgb.XGBRegressor(
        n_estimators=cfg.n_estimators,
        max_depth=cfg.max_depth,
        learning_rate=cfg.learning_rate,
        subsample=cfg.subsample,
        colsample_bytree=cfg.colsample_bytree,
        tree_method="hist",
        device="cuda" if dev.device == "cuda" else "cpu",
        random_state=42,
    )
    xgb_model.fit(
        X_train, y_train,
        eval_set=[(X_test, y_test)],
        verbose=50,
    )

    xgb_preds = xgb_model.predict(X_test).clip(*cfg.output_range)
    xgb_mae = mean_absolute_error(y_test, xgb_preds)
    xgb_r2 = r2_score(y_test, xgb_preds)
    console.print(f"  XGBoost — MAE: {xgb_mae:.3f} | R²: {xgb_r2:.4f}")

    # ==========================================================================
    # 2. LightGBM
    # ==========================================================================
    console.print("\n[bold cyan]Training LightGBM...[/]")

    lgb_model = lgb.LGBMRegressor(
        n_estimators=cfg.n_estimators,
        max_depth=cfg.max_depth,
        learning_rate=cfg.learning_rate,
        subsample=cfg.subsample,
        colsample_bytree=cfg.colsample_bytree,
        device="gpu" if dev.device == "cuda" else "cpu",
        random_state=42,
        verbose=-1,
    )
    lgb_model.fit(
        X_train, y_train,
        eval_set=[(X_test, y_test)],
    )

    lgb_preds = lgb_model.predict(X_test).clip(*cfg.output_range)
    lgb_mae = mean_absolute_error(y_test, lgb_preds)
    lgb_r2 = r2_score(y_test, lgb_preds)
    console.print(f"  LightGBM — MAE: {lgb_mae:.3f} | R²: {lgb_r2:.4f}")

    # ==========================================================================
    # 3. Ensemble (weighted average)
    # ==========================================================================
    console.print("\n[bold cyan]Ensemble Results:[/]")

    # Weight by inverse MAE (better model gets higher weight)
    w_xgb = (1 / xgb_mae)
    w_lgb = (1 / lgb_mae)
    total_w = w_xgb + w_lgb
    w_xgb /= total_w
    w_lgb /= total_w

    ensemble_preds = (xgb_preds * w_xgb + lgb_preds * w_lgb).clip(*cfg.output_range)
    ens_mae = mean_absolute_error(y_test, ensemble_preds)
    ens_rmse = np.sqrt(mean_squared_error(y_test, ensemble_preds))
    ens_r2 = r2_score(y_test, ensemble_preds)

    console.print(f"  Ensemble — MAE: {ens_mae:.3f} | RMSE: {ens_rmse:.3f} | R²: {ens_r2:.4f}")
    console.print(f"  Weights  — XGBoost: {w_xgb:.3f} | LightGBM: {w_lgb:.3f}")

    # --- Feature Importance ---
    console.print("\n[bold]Top Feature Importances (XGBoost):[/]")
    importances = xgb_model.feature_importances_
    sorted_idx = np.argsort(importances)[::-1]
    for i in sorted_idx[:10]:
        console.print(f"  {cfg.feature_names[i]:40s} {importances[i]:.4f}")

    # --- Save ---
    joblib.dump(xgb_model, save_dir / "xgboost_model.joblib")
    joblib.dump(lgb_model, save_dir / "lightgbm_model.joblib")
    with open(save_dir / "config.json", "w") as f:
        json.dump({
            "feature_names": cfg.feature_names,
            "output_range": list(cfg.output_range),
            "weights": {"xgboost": w_xgb, "lightgbm": w_lgb},
            "metrics": {
                "xgboost": {"mae": xgb_mae, "r2": xgb_r2},
                "lightgbm": {"mae": lgb_mae, "r2": lgb_r2},
                "ensemble": {"mae": ens_mae, "rmse": ens_rmse, "r2": ens_r2},
            },
        }, f, indent=2)

    console.print(f"\n[green]Models saved to {save_dir}[/]")
    return ens_mae


class TrustScorerInference:
    """Production inference wrapper for trust score prediction."""

    def __init__(self, model_dir: str):
        model_dir = Path(model_dir)

        with open(model_dir / "config.json") as f:
            self.config = json.load(f)

        self.xgb_model = joblib.load(model_dir / "xgboost_model.joblib")
        self.lgb_model = joblib.load(model_dir / "lightgbm_model.joblib")
        self.weights = self.config["weights"]
        self.output_range = tuple(self.config["output_range"])

    def predict(self, features: dict) -> dict:
        """Predict trust score for a single agent."""
        x = np.array([[features.get(f, 0) for f in self.config["feature_names"]]])

        xgb_score = float(self.xgb_model.predict(x)[0])
        lgb_score = float(self.lgb_model.predict(x)[0])

        ensemble_score = (
            xgb_score * self.weights["xgboost"]
            + lgb_score * self.weights["lightgbm"]
        )
        ensemble_score = np.clip(ensemble_score, *self.output_range)

        return {
            "trust_score": round(float(ensemble_score), 2),
            "xgboost_score": round(xgb_score, 2),
            "lightgbm_score": round(lgb_score, 2),
            "tier": self._score_to_tier(ensemble_score),
        }

    @staticmethod
    def _score_to_tier(score: float) -> str:
        if score >= 80:
            return "trusted"
        elif score >= 60:
            return "reliable"
        elif score >= 40:
            return "neutral"
        elif score >= 20:
            return "suspicious"
        return "untrusted"


if __name__ == "__main__":
    train()
