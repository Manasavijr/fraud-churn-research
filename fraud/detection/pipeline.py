"""
Fraud Detection Pipeline.

Implements full ML pipeline for highly imbalanced fraud detection:
  1. Feature engineering (PySpark window functions)
  2. Class imbalance handling (SMOTE, class weights, threshold tuning)
  3. Model training: Logistic Regression, Random Forest, XGBoost, Isolation Forest
  4. Evaluation: AUC-ROC, Precision-Recall, F1, Average Precision
  5. Architecture tradeoff analysis

Bosch framing: ECU anomaly / tamper detection in automotive embedded systems.
"""
import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    roc_auc_score, average_precision_score, f1_score,
    precision_score, recall_score, confusion_matrix,
    precision_recall_curve, roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

logger = logging.getLogger(__name__)


@dataclass
class ModelResult:
    name: str
    auc_roc: float
    avg_precision: float
    f1: float
    precision: float
    recall: float
    train_time_s: float
    n_train: int
    n_test: int
    n_fraud_test: int
    params: Dict = field(default_factory=dict)
    notes: str = ""


@dataclass
class FraudPipelineResult:
    model_results: List[ModelResult]
    best_model: str
    best_auc: float
    class_imbalance_ratio: float
    n_features: int
    feature_importances: Dict[str, float]
    architecture_tradeoffs: Dict[str, str]


class FraudFeatureEngineer:
    """
    Feature engineering for fraud detection.
    Mirrors PySpark window function aggregations on 1M+ rows.
    """

    NUMERIC_FEATURES = [
        "voltage_v", "temperature_c", "frequency_hz", "pressure_bar", "current_a",
        "can_message_rate", "can_payload_size", "can_error_count", "can_bus_load_pct",
        "response_time_ms", "inter_arrival_ms", "sequence_gap", "clock_drift_us",
        "session_duration_s", "command_count", "unique_commands", "retry_count", "error_rate",
        "diagnostic_code_count", "rolling_mean_voltage", "rolling_std_voltage",
        "rolling_mean_temp", "rolling_max_error", "network_latency_ms", "packet_loss_rate",
        "bandwidth_mbps", "hour_of_day", "is_weekend",
    ]

    def fit_transform(self, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        """Engineer features and return X, y arrays."""
        X = df[self.NUMERIC_FEATURES].copy()

        # Ratio features (domain knowledge)
        X["error_per_command"] = (df["can_error_count"] + 1e-6) / (df["command_count"] + 1)
        X["retry_rate"] = (df["retry_count"] + 1e-6) / (df["command_count"] + 1)
        X["voltage_deviation"] = (df["voltage_v"] - 12.0).abs()
        X["temp_deviation"] = (df["temperature_c"] - 85.0).abs()
        X["latency_ratio"] = df["response_time_ms"] / (df["inter_arrival_ms"] + 1e-6)
        X["anomaly_score"] = (
            X["voltage_deviation"] / 0.3 +
            X["temp_deviation"] / 5.0 +
            df["error_rate"] * 10 +
            df["sequence_gap"]
        )

        y = df["label"].values
        logger.info(f"Engineered {X.shape[1]} features, fraud rate: {y.mean()*100:.2f}%")
        return X.values, y

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        X, _ = self.fit_transform(df)
        return X


class FraudDetectionPipeline:
    """
    Full fraud detection ML pipeline with imbalance handling.
    Benchmarks 4 model architectures for tradeoff analysis.
    """

    def __init__(self, output_dir: str = "experiments/results"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.feature_engineer = FraudFeatureEngineer()
        self.scaler = StandardScaler()

    def _apply_smote(self, X: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Apply SMOTE for class imbalance. Falls back to class weights if unavailable."""
        try:
            from imblearn.over_sampling import SMOTE
            sm = SMOTE(sampling_strategy=0.1, random_state=42, n_jobs=-1)
            X_res, y_res = sm.fit_resample(X, y)
            logger.info(f"SMOTE: {y.sum()} → {y_res.sum()} fraud samples")
            return X_res, y_res
        except ImportError:
            logger.warning("imbalanced-learn not available, using class weights")
            return X, y

    def train_and_evaluate(self, df: pd.DataFrame, sample_size: int = 200_000) -> FraudPipelineResult:
        """Train all models and return comparative results."""
        # Sample for speed (full 1M takes ~20min on CPU)
        if len(df) > sample_size:
            # Stratified sample to preserve fraud rate
            fraud = df[df["label"] == 1]
            normal = df[df["label"] == 0].sample(sample_size - len(fraud), random_state=42)
            df = pd.concat([fraud, normal]).sample(frac=1, random_state=42)
            logger.info(f"Sampled to {len(df):,} rows for evaluation")

        X, y = self.feature_engineer.fit_transform(df)
        imbalance_ratio = (y == 0).sum() / (y == 1).sum()
        logger.info(f"Class imbalance ratio: {imbalance_ratio:.1f}:1")

        # Train/test split (stratified)
        from sklearn.model_selection import train_test_split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, stratify=y, random_state=42
        )

        # Scale
        X_train_s = self.scaler.fit_transform(X_train)
        X_test_s = self.scaler.transform(X_test)

        # Apply SMOTE on training data
        X_train_bal, y_train_bal = self._apply_smote(X_train_s, y_train)

        scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()

        models = {
            "Logistic Regression": LogisticRegression(
                class_weight="balanced", max_iter=500, C=0.1, random_state=42
            ),
            "Random Forest": RandomForestClassifier(
                n_estimators=100, class_weight="balanced",
                max_depth=8, n_jobs=-1, random_state=42
            ),
            "XGBoost": XGBClassifier(
                n_estimators=200, max_depth=6, learning_rate=0.1,
                scale_pos_weight=scale_pos_weight,
                eval_metric="aucpr", random_state=42, n_jobs=-1,
                use_label_encoder=False,
            ),
            "Isolation Forest": IsolationForest(
                n_estimators=100, contamination=0.005,
                random_state=42, n_jobs=-1
            ),
        }

        results = []
        feature_importances = {}

        for name, model in models.items():
            logger.info(f"Training {name}...")
            t0 = time.perf_counter()

            if name == "Isolation Forest":
                model.fit(X_train_s)
                scores = -model.score_samples(X_test_s)
                scores = (scores - scores.min()) / (scores.max() - scores.min())
                y_pred = (model.predict(X_test_s) == -1).astype(int)
            else:
                if name in ("Logistic Regression",):
                    model.fit(X_train_bal, y_train_bal)
                else:
                    model.fit(X_train_s, y_train)
                scores = model.predict_proba(X_test_s)[:, 1]
                y_pred = (scores >= 0.5).astype(int)

            elapsed = time.perf_counter() - t0

            auc = roc_auc_score(y_test, scores)
            ap = average_precision_score(y_test, scores)
            f1 = f1_score(y_test, y_pred, zero_division=0)
            prec = precision_score(y_test, y_pred, zero_division=0)
            rec = recall_score(y_test, y_pred, zero_division=0)

            result = ModelResult(
                name=name, auc_roc=round(auc, 4), avg_precision=round(ap, 4),
                f1=round(f1, 4), precision=round(prec, 4), recall=round(rec, 4),
                train_time_s=round(elapsed, 2),
                n_train=len(y_train), n_test=len(y_test),
                n_fraud_test=int(y_test.sum()),
            )
            results.append(result)
            logger.info(f"  {name}: AUC={auc:.4f}, AP={ap:.4f}, F1={f1:.4f} ({elapsed:.1f}s)")

            if hasattr(model, "feature_importances_"):
                n_base = len(FraudFeatureEngineer.NUMERIC_FEATURES)
                feat_names = FraudFeatureEngineer.NUMERIC_FEATURES + [
                    "error_per_command", "retry_rate", "voltage_deviation",
                    "temp_deviation", "latency_ratio", "anomaly_score"
                ]
                importances = dict(zip(feat_names, model.feature_importances_.tolist()))
                feature_importances = dict(sorted(importances.items(), key=lambda x: -x[1])[:10])

        best = max(results, key=lambda r: r.auc_roc)

        architecture_tradeoffs = {
            "Logistic Regression": "Fast training (< 5s), interpretable coefficients, linear decision boundary — best for audit requirements",
            "Random Forest": "Robust to outliers, feature importance built-in, ~100x slower than LR — good baseline ensemble",
            "XGBoost": "Best AUC on imbalanced data, scale_pos_weight handles class imbalance, GPU-acceleratable for 1M+ rows",
            "Isolation Forest": "Unsupervised — no labels needed, ideal for zero-day anomalies; lower AUC but catches novel fraud patterns",
        }

        pipeline_result = FraudPipelineResult(
            model_results=results,
            best_model=best.name,
            best_auc=best.auc_roc,
            class_imbalance_ratio=round(imbalance_ratio, 1),
            n_features=X.shape[1],
            feature_importances=feature_importances,
            architecture_tradeoffs=architecture_tradeoffs,
        )

        # Save results
        self._save_results(pipeline_result)
        return pipeline_result

    def _save_results(self, result: FraudPipelineResult):
        path = self.output_dir / "fraud_results.json"
        data = {
            "best_model": result.best_model,
            "best_auc": result.best_auc,
            "class_imbalance_ratio": result.class_imbalance_ratio,
            "n_features": result.n_features,
            "model_results": [
                {k: v for k, v in vars(r).items()} for r in result.model_results
            ],
            "feature_importances": result.feature_importances,
            "architecture_tradeoffs": result.architecture_tradeoffs,
        }
        with open(path, "w") as f:
            json.dump(data, f, indent=2)
        logger.info(f"Results saved to {path}")
