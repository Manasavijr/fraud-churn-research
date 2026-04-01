"""
Churn Prediction Pipeline.

Models: Logistic Regression, Random Forest, XGBoost + AE embeddings.
Representation learning integration: augment XGBoost with autoencoder embeddings.
"""
import logging
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import xgboost as xgb

logger = logging.getLogger(__name__)

EXCLUDE_COLS = {"customer_id", "churned"}


@dataclass
class ChurnModelResult:
    model_name: str
    auc_roc: float
    pr_auc: float
    f1: float
    precision: float
    recall: float
    train_time_s: float
    feature_importances: Optional[Dict[str, float]] = None
    uses_embeddings: bool = False


class ChurnPredictionPipeline:
    def __init__(self, test_size: float = 0.2, random_state: int = 42):
        self.test_size = test_size
        self.random_state = random_state
        self.results: List[ChurnModelResult] = []
        self.scaler = StandardScaler()

    def prepare_features(self, df: pd.DataFrame) -> Tuple:
        feature_cols = [c for c in df.columns if c not in EXCLUDE_COLS]
        X = df[feature_cols].fillna(0).astype(float)
        y = df["churned"].values
        return X, y, feature_cols

    def run(self, df: pd.DataFrame, sample_size: int = 200_000,
            embeddings: Optional[np.ndarray] = None) -> List[ChurnModelResult]:
        logger.info(f"Starting churn prediction on {len(df):,} rows")

        if len(df) > sample_size:
            df = df.sample(sample_size, random_state=self.random_state)

        X, y, feature_cols = self.prepare_features(df)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=self.test_size, random_state=self.random_state, stratify=y
        )

        X_train_sc = self.scaler.fit_transform(X_train)
        X_test_sc = self.scaler.transform(X_test)

        models = [
            ("Logistic Regression", LogisticRegression(
                class_weight="balanced", max_iter=500, C=1.0, random_state=self.random_state)),
            ("Random Forest", RandomForestClassifier(
                n_estimators=150, max_depth=10, class_weight="balanced",
                n_jobs=-1, random_state=self.random_state)),
            ("XGBoost", xgb.XGBClassifier(
                n_estimators=300, max_depth=6, learning_rate=0.05,
                scale_pos_weight=int((y_train == 0).sum() / max((y_train == 1).sum(), 1)),
                subsample=0.8, colsample_bytree=0.8,
                eval_metric="auc", random_state=self.random_state, verbosity=0)),
        ]

        for name, model in models:
            result = self._train_eval(name, model, X_train_sc, y_train,
                                      X_test_sc, y_test, feature_cols)
            self.results.append(result)
            logger.info(f"  {name}: AUC={result.auc_roc:.4f} F1={result.f1:.4f}")

        # XGBoost + Autoencoder embeddings
        if embeddings is not None and len(embeddings) == len(df):
            logger.info("Training XGBoost + Autoencoder embeddings...")
            n_test = int(len(embeddings) * self.test_size)
            emb_train = embeddings[n_test:]
            emb_test = embeddings[:n_test]
            X_aug_train = np.hstack([X_train_sc, emb_train[:len(X_train_sc)]])
            X_aug_test = np.hstack([X_test_sc, emb_test[:len(X_test_sc)]])
            aug_cols = feature_cols + [f"emb_{i}" for i in range(embeddings.shape[1])]
            xgb_aug = xgb.XGBClassifier(
                n_estimators=300, max_depth=6, learning_rate=0.05,
                subsample=0.8, colsample_bytree=0.8,
                eval_metric="auc", random_state=self.random_state, verbosity=0)
            result = self._train_eval("XGBoost + AE Embeddings", xgb_aug,
                                      X_aug_train, y_train, X_aug_test, y_test, aug_cols,
                                      uses_embeddings=True)
            self.results.append(result)
            logger.info(f"  XGBoost+AE: AUC={result.auc_roc:.4f} F1={result.f1:.4f}")

        return self.results

    def _train_eval(self, name, model, X_train, y_train, X_test, y_test,
                    feature_cols, uses_embeddings=False) -> ChurnModelResult:
        t0 = time.perf_counter()
        model.fit(X_train, y_train)
        elapsed = time.perf_counter() - t0
        proba = model.predict_proba(X_test)[:, 1]
        pred = (proba >= 0.5).astype(int)
        feat_imp = None
        if hasattr(model, "feature_importances_"):
            feat_imp = dict(sorted(
                zip(feature_cols, model.feature_importances_),
                key=lambda x: x[1], reverse=True)[:15])
        return ChurnModelResult(
            model_name=name,
            auc_roc=round(roc_auc_score(y_test, proba), 4),
            pr_auc=round(average_precision_score(y_test, proba), 4),
            f1=round(f1_score(y_test, pred, zero_division=0), 4),
            precision=round(precision_score(y_test, pred, zero_division=0), 4),
            recall=round(recall_score(y_test, pred, zero_division=0), 4),
            train_time_s=round(elapsed, 2),
            feature_importances=feat_imp,
            uses_embeddings=uses_embeddings,
        )

    def summary_df(self) -> pd.DataFrame:
        return pd.DataFrame([{
            "Model": r.model_name, "AUC-ROC": r.auc_roc, "PR-AUC": r.pr_auc,
            "F1": r.f1, "Precision": r.precision, "Recall": r.recall,
            "Uses Embeddings": r.uses_embeddings, "Train Time (s)": r.train_time_s,
        } for r in self.results]).sort_values("AUC-ROC", ascending=False)
