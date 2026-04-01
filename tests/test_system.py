"""Unit tests for Fraud & Churn Research Platform."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pandas as pd
import pytest


def test_fraud_data_generation():
    from data.generator import generate_fraud_dataset
    df = generate_fraud_dataset(n_rows=1000, fraud_rate=0.05, seed=42)
    assert len(df) == 1000
    assert "is_fraud" in df.columns
    assert df["is_fraud"].sum() > 0
    assert df["is_fraud"].mean() < 0.15


def test_churn_data_generation():
    from data.generator import generate_churn_dataset
    df = generate_churn_dataset(n_rows=1000, churn_rate=0.15, seed=42)
    assert len(df) == 1000
    assert "churned" in df.columns
    assert df["churned"].sum() > 0


def test_sql_fraud_features():
    from data.generator import generate_fraud_dataset
    from sql.feature_engineering import SQLFeatureEngineer
    df = generate_fraud_dataset(n_rows=500, seed=42)
    eng = SQLFeatureEngineer()
    result = eng.engineer_fraud_features(df)
    assert "composite_anomaly_score" in result.columns
    assert "ecu_avg_error_rate" in result.columns
    assert "proto_fraud_rate" in result.columns
    assert len(result) == len(df)


def test_sql_churn_features():
    from data.generator import generate_churn_dataset
    from sql.feature_engineering import SQLFeatureEngineer
    df = generate_churn_dataset(n_rows=500, seed=42)
    eng = SQLFeatureEngineer()
    result = eng.engineer_churn_features(df)
    assert "composite_churn_risk" in result.columns
    assert "charge_vs_segment" in result.columns
    assert "support_burden" in result.columns
    assert len(result) == len(df)


def test_fraud_pipeline():
    from data.generator import generate_fraud_dataset
    from sql.feature_engineering import SQLFeatureEngineer
    from fraud.detection.classifier import FraudDetectionPipeline
    df = generate_fraud_dataset(n_rows=2000, seed=42)
    eng = SQLFeatureEngineer()
    df_eng = eng.engineer_fraud_features(df)
    pipeline = FraudDetectionPipeline(use_smote=True)
    results = pipeline.run(df_eng, sample_size=2000)
    assert len(results) >= 3
    for r in results:
        assert 0.5 <= r.auc_roc <= 1.0
        assert r.f1 >= 0.0


def test_churn_pipeline():
    from data.generator import generate_churn_dataset
    from sql.feature_engineering import SQLFeatureEngineer
    from churn.prediction.classifier import ChurnPredictionPipeline
    df = generate_churn_dataset(n_rows=2000, seed=42)
    eng = SQLFeatureEngineer()
    df_eng = eng.engineer_churn_features(df)
    pipeline = ChurnPredictionPipeline()
    results = pipeline.run(df_eng, sample_size=2000)
    assert len(results) >= 3
    for r in results:
        assert 0.5 <= r.auc_roc <= 1.0


def test_autoencoder():
    from churn.representation.autoencoder import RepresentationLearner
    X = np.random.randn(500, 20).astype(np.float32)
    learner = RepresentationLearner(latent_dim=8, hidden_dims=[32, 16])
    result = learner.fit(X, n_epochs=3)
    assert result.final_train_loss > 0
    embeddings = learner.get_embeddings(X)
    assert embeddings.shape == (500, 8)
    errors = learner.get_reconstruction_errors(X)
    assert errors.shape == (500,)
    assert (errors >= 0).all()


def test_report_generation():
    from reports.model_comparison import generate_comparison_report
    import tempfile, os
    with tempfile.NamedTemporaryFile(suffix=".md", delete=False) as f:
        path = f.name
    report = generate_comparison_report([], [], output_path=path)
    assert "Fraud Detection" in report
    assert "Churn Prediction" in report
    os.unlink(path)
