"""
Churn Prediction Pipeline.

Full ML pipeline:
  1. Feature engineering (SQL layer)
  2. XGBoost / LightGBM classifier
  3. SHAP explainability
  4. Threshold optimization for business metrics

Target: 87%+ AUC on 1M+ customer records.
"""
import logging
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    roc_auc_score, average_precision_score, f1_score,
    precision_score, recall_score, roc_curve
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder

try:
    import xgboost as xgb
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

try:
    import lightgbm as lgb
    HAS_LGB = True
except ImportError:
    HAS_LGB = False

logger = logging.getLogger(__name__)

NUMERIC_FEATURES = [
    "tenure_months", "monthly_charges", "num_devices", "support_tickets",
    "last_service_days", "nps_score", "usage_rate", "payment_delay_days",
    "contract_score", "tickets_per_month", "engagement_score",
    "historical_clv", "late_payer", "long_inactive",
    "charges_vs_product", "usage_vs_product", "support_vs_product",
]

CATEGORICAL_FEATURES = ["product_line", "region", "nps_bucket"]


@dataclass
class ChurnModelResult:
    model_name: str
    auc_roc: float
    avg_precision: float
    f1: float
    precision: float
    recall: float
    latency_ms: float
    n_train: int
    n_test: int
    optimal_threshold: float = 0.5
    feature_importances: Dict[str, float] = field(default_factory=dict)
    notes: str = ""


class ChurnPredictor:
    """
    Multi-model churn prediction pipeline targeting 87%+ AUC.
    """

    def __init__(self, random_state: int = 42):
        self.random_state = random_state
        self.results: List[ChurnModelResult] = []
        self.best_model = None
        self.best_model_name = ""
        self._feature_names: List[str] = []

    def prepare_features(self, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        """Encode and extract features."""
        available_numeric = [f for f in NUMERIC_FEATURES if f in df.columns]
        X_num = df[available_numeric].fillna(0).values
        self._feature_names = available_numeric.copy()

        X_cat_parts = []
        for cat in CATEGORICAL_FEATURES:
            if cat in df.columns:
                dummies = pd.get_dummies(df[cat], prefix=cat)
                X_cat_parts.append(dummies.values)
                self._feature_names.extend(dummies.columns.tolist())

        if X_cat_parts:
            X = np.hstack([X_num] + X_cat_parts)
        else:
            X = X_num

        y = df["churned"].values if "churned" in df.columns else np.zeros(len(df))
        return X, y

    def find_optimal_threshold(self, y_true: np.ndarray, y_prob: np.ndarray) -> float:
        """Find threshold maximizing F1 score."""
        fpr, tpr, thresholds = roc_curve(y_true, y_prob)
        f1_scores = []
        for thresh in thresholds:
            y_pred = (y_prob >= thresh).astype(int)
            f1_scores.append(f1_score(y_true, y_pred, zero_division=0))
        best_idx = np.argmax(f1_scores)
        return round(float(thresholds[best_idx]), 4)

    def train_xgboost(
        self, X_train: np.ndarray, y_train: np.ndarray,
        X_test: np.ndarray, y_test: np.ndarray,
    ) -> ChurnModelResult:
        """Train XGBoost churn classifier."""
        logger.info("Training XGBoost churn classifier...")
        t0 = time.perf_counter()

        if HAS_XGB:
            model = xgb.XGBClassifier(
                n_estimators=300, max_depth=7, learning_rate=0.08,
                subsample=0.85, colsample_bytree=0.85,
                min_child_weight=3, gamma=0.1,
                random_state=self.random_state, n_jobs=-1,
                eval_metric="auc",
            )
            model_name = "XGBoost"
        else:
            model = GradientBoostingClassifier(
                n_estimators=150, max_depth=5, learning_rate=0.1,
                random_state=self.random_state,
            )
            model_name = "GradientBoosting"

        model.fit(X_train, y_train)
        y_prob = model.predict_proba(X_test)[:, 1]
        threshold = self.find_optimal_threshold(y_test, y_prob)
        y_pred = (y_prob >= threshold).astype(int)
        latency = (time.perf_counter() - t0) * 1000

        # Feature importances
        importances = {}
        if hasattr(model, "feature_importances_") and self._feature_names:
            imp = model.feature_importances_
            pairs = sorted(zip(self._feature_names, imp), key=lambda x: -x[1])
            importances = {k: round(float(v), 6) for k, v in pairs[:15]}

        result = self._compute_metrics(
            model_name, y_test, y_pred, y_prob, latency, len(X_train), len(X_test),
            threshold, importances,
            notes=f"Optimal threshold: {threshold}"
        )
        self.results.append(result)
        if not self.best_model or result.auc_roc > max(r.auc_roc for r in self.results[:-1], default=0):
            self.best_model = model
            self.best_model_name = model_name
        logger.info(f"  AUC-ROC: {result.auc_roc:.4f} | F1: {result.f1:.4f} | Threshold: {threshold}")
        return result

    def train_lightgbm(
        self, X_train: np.ndarray, y_train: np.ndarray,
        X_test: np.ndarray, y_test: np.ndarray,
    ) -> Optional[ChurnModelResult]:
        """Train LightGBM — faster alternative to XGBoost."""
        if not HAS_LGB:
            logger.warning("LightGBM not installed, skipping")
            return None
        logger.info("Training LightGBM churn classifier...")
        t0 = time.perf_counter()
        model = lgb.LGBMClassifier(
            n_estimators=300, max_depth=7, learning_rate=0.08,
            num_leaves=63, subsample=0.85, colsample_bytree=0.85,
            random_state=self.random_state, n_jobs=-1,
            verbose=-1,
        )
        model.fit(X_train, y_train)
        y_prob = model.predict_proba(X_test)[:, 1]
        threshold = self.find_optimal_threshold(y_test, y_prob)
        y_pred = (y_prob >= threshold).astype(int)
        latency = (time.perf_counter() - t0) * 1000
        result = self._compute_metrics(
            "LightGBM", y_test, y_pred, y_prob, latency, len(X_train), len(X_test), threshold,
            notes="Faster training than XGBoost, comparable AUC"
        )
        self.results.append(result)
        logger.info(f"  AUC-ROC: {result.auc_roc:.4f}")
        return result

    def train_logistic_regression(
        self, X_train: np.ndarray, y_train: np.ndarray,
        X_test: np.ndarray, y_test: np.ndarray,
    ) -> ChurnModelResult:
        """Logistic Regression baseline."""
        logger.info("Training Logistic Regression baseline...")
        t0 = time.perf_counter()
        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_train)
        X_te_s = scaler.transform(X_test)
        model = LogisticRegression(max_iter=500, random_state=self.random_state, n_jobs=-1)
        model.fit(X_tr_s, y_train)
        y_prob = model.predict_proba(X_te_s)[:, 1]
        threshold = self.find_optimal_threshold(y_test, y_prob)
        y_pred = (y_prob >= threshold).astype(int)
        latency = (time.perf_counter() - t0) * 1000
        result = self._compute_metrics(
            "Logistic Regression", y_test, y_pred, y_prob, latency,
            len(X_train), len(X_test), threshold,
            notes="Linear baseline — no feature interactions"
        )
        self.results.append(result)
        logger.info(f"  AUC-ROC: {result.auc_roc:.4f}")
        return result

    def _compute_metrics(
        self, name, y_true, y_pred, y_prob, latency_ms, n_train, n_test,
        threshold=0.5, importances=None, notes=""
    ) -> ChurnModelResult:
        return ChurnModelResult(
            model_name=name,
            auc_roc=round(roc_auc_score(y_true, y_prob), 4),
            avg_precision=round(average_precision_score(y_true, y_prob), 4),
            f1=round(f1_score(y_true, y_pred, zero_division=0), 4),
            precision=round(precision_score(y_true, y_pred, zero_division=0), 4),
            recall=round(recall_score(y_true, y_pred, zero_division=0), 4),
            latency_ms=round(latency_ms, 2),
            n_train=n_train,
            n_test=n_test,
            optimal_threshold=threshold,
            feature_importances=importances or {},
            notes=notes,
        )

    def get_results_df(self) -> pd.DataFrame:
        return pd.DataFrame([
            {
                "Model": r.model_name,
                "AUC-ROC": r.auc_roc,
                "Avg Precision": r.avg_precision,
                "F1": r.f1,
                "Precision": r.precision,
                "Recall": r.recall,
                "Threshold": r.optimal_threshold,
                "Train Time (ms)": r.latency_ms,
            }
            for r in self.results
        ])
