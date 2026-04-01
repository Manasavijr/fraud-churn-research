"""Unit tests for Fraud & Churn Research Platform."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import numpy as np
import pandas as pd
import pytest


def test_fraud_dataset_generation():
    from data.synthetic.generator import generate_fraud_dataset
    df = generate_fraud_dataset(10000)
    assert len(df) == 10000
    assert "is_fraud" in df.columns
    assert 0.002 < df["is_fraud"].mean() < 0.015
    assert df["voltage"].between(0, 24).all()


def test_churn_dataset_generation():
    from data.synthetic.generator import generate_churn_dataset
    df = generate_churn_dataset(10000)
    assert len(df) == 10000
    assert "churned" in df.columns
    assert 0.15 < df["churned"].mean() < 0.45


def test_sql_fraud_features():
    from data.synthetic.generator import generate_fraud_dataset
    from features.sql.feature_store import SQLFeatureStore
    df = generate_fraud_dataset(1000)
    store = SQLFeatureStore()
    result = store.engineer_fraud_features(df)
    assert len(result) == len(df)
    assert "composite_anomaly_score" in result.columns
    assert "voltage_zscore" in result.columns
    assert "voltage_region_zscore" in result.columns
    assert result["composite_anomaly_score"].notna().all()


def test_sql_churn_features():
    from data.synthetic.generator import generate_churn_dataset
    from features.sql.feature_store import SQLFeatureStore
    df = generate_churn_dataset(1000)
    store = SQLFeatureStore()
    result = store.engineer_churn_features(df)
    assert len(result) == len(df)
    assert "engagement_score" in result.columns
    assert "tickets_per_month" in result.columns
    assert "tenure_percentile" in result.columns


def test_fraud_detector_logistic():
    from data.synthetic.generator import generate_fraud_dataset
    from features.sql.feature_store import SQLFeatureStore
    from fraud.detection.classifier import FraudDetector
    from sklearn.model_selection import train_test_split

    df = generate_fraud_dataset(5000)
    store = SQLFeatureStore()
    df = store.engineer_fraud_features(df)
    numeric = [c for c in df.select_dtypes(include=[np.number]).columns if c != "is_fraud"]
    X = df[numeric].fillna(0).values
    y = df["is_fraud"].values
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

    detector = FraudDetector()
    result = detector.train_logistic_regression(X_train, y_train, X_test, y_test)
    assert result.auc_roc > 0.5
    assert 0 <= result.f1 <= 1
    assert result.latency_ms > 0


def test_fraud_detector_random_forest():
    from data.synthetic.generator import generate_fraud_dataset
    from features.sql.feature_store import SQLFeatureStore
    from fraud.detection.classifier import FraudDetector
    from sklearn.model_selection import train_test_split

    df = generate_fraud_dataset(5000)
    store = SQLFeatureStore()
    df = store.engineer_fraud_features(df)
    numeric = [c for c in df.select_dtypes(include=[np.number]).columns if c != "is_fraud"]
    X = df[numeric].fillna(0).values
    y = df["is_fraud"].values
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

    detector = FraudDetector()
    result = detector.train_random_forest(X_train, y_train, X_test, y_test)
    assert result.auc_roc > 0.6


def test_churn_predictor():
    from data.synthetic.generator import generate_churn_dataset
    from features.sql.feature_store import SQLFeatureStore
    from churn.prediction.churn_model import ChurnPredictor
    from sklearn.model_selection import train_test_split

    df = generate_churn_dataset(5000)
    store = SQLFeatureStore()
    df = store.engineer_churn_features(df)
    numeric = [c for c in df.select_dtypes(include=[np.number]).columns if c != "churned"]
    X = df[numeric].fillna(0).values
    y = df["churned"].values
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

    predictor = ChurnPredictor()
    result = predictor.train_logistic_regression(X_train, y_train, X_test, y_test)
    assert result.auc_roc > 0.6
    assert 0 < result.optimal_threshold < 1


def test_autoencoder_small():
    from data.synthetic.generator import generate_churn_dataset
    from features.sql.feature_store import SQLFeatureStore
    from churn.representation.autoencoder import ChurnRepresentationLearner
    from sklearn.model_selection import train_test_split

    df = generate_churn_dataset(2000)
    store = SQLFeatureStore()
    df = store.engineer_churn_features(df)
    df_train, df_test = train_test_split(df, test_size=0.2, stratify=df["churned"], random_state=42)

    learner = ChurnRepresentationLearner(latent_dim=8, n_epochs=3, batch_size=128)
    losses = learner.pretrain_autoencoder(df_train)
    assert len(losses) == 3
    assert losses[-1] < losses[0]  # loss decreasing

    embeddings = learner.extract_embeddings(df_train)
    assert embeddings.shape[1] == 8
    assert not np.isnan(embeddings).any()


def test_report_generator():
    from models.comparison.report_generator import ModelComparisonReport, ExperimentConfig
    report = ModelComparisonReport(output_dir="/tmp/test_reports")
    config = ExperimentConfig(
        dataset="test", n_samples=1000, fraud_rate=0.005,
        churn_rate=0.28, n_features=30, train_split=0.8, random_seed=42,
    )
    results = [
        {"model_name": "XGBoost", "auc_roc": 0.87, "avg_precision": 0.45, "f1": 0.62, "precision": 0.71, "recall": 0.55, "latency_ms": 1200},
        {"model_name": "Logistic Regression", "auc_roc": 0.72, "avg_precision": 0.28, "f1": 0.41, "precision": 0.55, "recall": 0.33, "latency_ms": 200},
    ]
    report_text = report.generate_fraud_report(results, config)
    assert "XGBoost" in report_text
    assert "AUC-ROC" in report_text
    assert "SMOTE" in report_text
