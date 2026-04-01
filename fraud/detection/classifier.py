"""
Fraud Detection Classifier.

Handles class imbalance with SMOTE + class weights.
Models: Logistic Regression, Random Forest, XGBoost, Isolation Forest.
Evaluation: AUC-ROC, PR-AUC, F1, precision@k.
"""
import logging
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    roc_auc_score, average_precision_score, f1_score,
    classification_report, confusion_matrix
)
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
import xgboost as xgb

logger = logging.getLogger(__name__)

EXCLUDE_COLS = {"event_id", "timestamp", "is_fraud"}
CATEGORICAL_COLS = {"ecu_id", "protocol", "firmware_version", "day_of_week", "time_of_day"}


@dataclass
class ModelResult:
    model_name: str
    auc_roc: float
    pr_auc: float
    f1: float
    precision: float
    recall: float
    train_time_s: float
    n_train: int
    n_test: int
    feature_importances: Optional[Dict[str, float]] = None
    confusion_matrix: Optional[List] = None


def prepare_features(df: pd.DataFrame, label_col: str = "is_fraud") -> Tuple:
    feature_cols = [c for c in df.columns if c not in EXCLUDE_COLS and c != label_col]
    X = df[feature_cols].fillna(0).astype(float)
    y = df[label_col].values
    return X, y, feature_cols


class FraudDetectionPipeline:
    """
    End-to-end fraud detection pipeline with multiple models and SMOTE resampling.
    """

    def __init__(self, test_size: float = 0.2, random_state: int = 42, use_smote: bool = True):
        self.test_size = test_size
        self.random_state = random_state
        self.use_smote = use_smote
        self.results: List[ModelResult] = []
        self.scaler = StandardScaler()

    def run(self, df: pd.DataFrame, sample_size: int = 200_000) -> List[ModelResult]:
        """Run full fraud detection pipeline on dataset."""
        logger.info(f"Starting fraud detection pipeline on {len(df):,} rows")

        # Sample for speed if needed
        if len(df) > sample_size:
            df = df.sample(sample_size, random_state=self.random_state)
            logger.info(f"Sampled to {sample_size:,} rows")

        X, y, feature_cols = prepare_features(df)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=self.test_size, random_state=self.random_state, stratify=y
        )
        logger.info(f"Train: {len(X_train):,} | Test: {len(X_test):,} | Fraud rate: {y.mean()*100:.2f}%")

        # Scale
        X_train_sc = self.scaler.fit_transform(X_train)
        X_test_sc = self.scaler.transform(X_test)

        # Apply SMOTE to training data
        if self.use_smote:
            smote = SMOTE(random_state=self.random_state, sampling_strategy=0.1)
            X_train_res, y_train_res = smote.fit_resample(X_train_sc, y_train)
            logger.info(f"After SMOTE: {len(X_train_res):,} rows, fraud rate: {y_train_res.mean()*100:.2f}%")
        else:
            X_train_res, y_train_res = X_train_sc, y_train

        models = [
            ("Logistic Regression", LogisticRegression(
                class_weight="balanced", max_iter=500, C=0.1, random_state=self.random_state)),
            ("Random Forest", RandomForestClassifier(
                n_estimators=100, max_depth=12, class_weight="balanced",
                n_jobs=-1, random_state=self.random_state)),
            ("XGBoost", xgb.XGBClassifier(
                n_estimators=200, max_depth=6, learning_rate=0.05,
                scale_pos_weight=int((y_train == 0).sum() / max((y_train == 1).sum(), 1)),
                subsample=0.8, colsample_bytree=0.8,
                eval_metric="auc", random_state=self.random_state, verbosity=0)),
        ]

        for name, model in models:
            result = self._train_evaluate(name, model, X_train_res, y_train_res,
                                          X_test_sc, y_test, feature_cols)
            self.results.append(result)
            logger.info(f"  {name}: AUC={result.auc_roc:.4f} PR-AUC={result.pr_auc:.4f} F1={result.f1:.4f}")

        # Isolation Forest (unsupervised)
        iso_result = self._run_isolation_forest(X_train_sc, X_test_sc, y_test)
        self.results.append(iso_result)

        return self.results

    def _train_evaluate(self, name, model, X_train, y_train, X_test, y_test, feature_cols) -> ModelResult:
        t0 = time.perf_counter()
        model.fit(X_train, y_train)
        elapsed = time.perf_counter() - t0

        proba = model.predict_proba(X_test)[:, 1]
        pred = (proba >= 0.5).astype(int)

        auc = roc_auc_score(y_test, proba)
        pr_auc = average_precision_score(y_test, proba)
        f1 = f1_score(y_test, pred, zero_division=0)
        from sklearn.metrics import precision_score, recall_score
        prec = precision_score(y_test, pred, zero_division=0)
        rec = recall_score(y_test, pred, zero_division=0)

        feat_imp = None
        if hasattr(model, "feature_importances_"):
            importances = model.feature_importances_
            feat_imp = dict(sorted(
                zip(feature_cols, importances), key=lambda x: x[1], reverse=True
            )[:15])

        return ModelResult(
            model_name=name, auc_roc=round(auc, 4), pr_auc=round(pr_auc, 4),
            f1=round(f1, 4), precision=round(prec, 4), recall=round(rec, 4),
            train_time_s=round(elapsed, 2), n_train=len(X_train), n_test=len(X_test),
            feature_importances=feat_imp,
            confusion_matrix=confusion_matrix(y_test, pred).tolist(),
        )

    def _run_isolation_forest(self, X_train, X_test, y_test) -> ModelResult:
        t0 = time.perf_counter()
        iso = IsolationForest(n_estimators=100, contamination=0.02, random_state=self.random_state, n_jobs=-1)
        iso.fit(X_train)
        elapsed = time.perf_counter() - t0
        scores = -iso.score_samples(X_test)
        scores_norm = (scores - scores.min()) / (scores.max() - scores.min())
        pred = (iso.predict(X_test) == -1).astype(int)
        auc = roc_auc_score(y_test, scores_norm)
        pr_auc = average_precision_score(y_test, scores_norm)
        f1 = f1_score(y_test, pred, zero_division=0)
        from sklearn.metrics import precision_score, recall_score
        return ModelResult(
            model_name="Isolation Forest (Unsupervised)",
            auc_roc=round(auc, 4), pr_auc=round(pr_auc, 4), f1=round(f1, 4),
            precision=round(precision_score(y_test, pred, zero_division=0), 4),
            recall=round(recall_score(y_test, pred, zero_division=0), 4),
            train_time_s=round(elapsed, 2), n_train=len(X_train), n_test=len(X_test),
        )

    def get_best_model(self) -> Optional[ModelResult]:
        if not self.results:
            return None
        return max(self.results, key=lambda r: r.auc_roc)

    def summary_df(self) -> pd.DataFrame:
        return pd.DataFrame([{
            "Model": r.model_name, "AUC-ROC": r.auc_roc, "PR-AUC": r.pr_auc,
            "F1": r.f1, "Precision": r.precision, "Recall": r.recall,
            "Train Time (s)": r.train_time_s,
        } for r in self.results]).sort_values("AUC-ROC", ascending=False)
