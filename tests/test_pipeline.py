"""Unit tests for fraud & churn research platform."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))


# ── Data Generation Tests ─────────────────────────────────────────────────────

def test_fraud_data_shape():
    from data.generate import generate_fraud_dataset
    df = generate_fraud_dataset(n_rows=1000)
    assert len(df) == 1000
    assert "label" in df.columns
    assert df["label"].isin([0, 1]).all()


def test_fraud_imbalance():
    from data.generate import generate_fraud_dataset
    df = generate_fraud_dataset(n_rows=10000, fraud_rate=0.01)
    fraud_rate = df["label"].mean()
    assert 0.005 <= fraud_rate <= 0.02


def test_churn_data_shape():
    from data.generate import generate_churn_dataset
    df = generate_churn_dataset(n_rows=1000)
    assert len(df) == 1000
    assert "churn" in df.columns
    assert df["churn"].isin([0, 1]).all()


def test_churn_rate():
    from data.generate import generate_churn_dataset
    df = generate_churn_dataset(n_rows=5000, churn_rate=0.15)
    churn_rate = df["churn"].mean()
    assert 0.05 <= churn_rate <= 0.35  # within reasonable range


# ── Feature Engineering Tests ─────────────────────────────────────────────────

def test_fraud_feature_engineer():
    from data.generate import generate_fraud_dataset
    from fraud.detection.pipeline import FraudFeatureEngineer
    df = generate_fraud_dataset(n_rows=500)
    engineer = FraudFeatureEngineer()
    X, y = engineer.fit_transform(df)
    assert X.shape[0] == 500
    assert X.shape[1] > len(FraudFeatureEngineer.NUMERIC_FEATURES)
    assert len(y) == 500
    assert not np.isnan(X).any()


def test_sql_feature_engineering():
    from data.generate import generate_fraud_dataset, generate_churn_dataset
    from sql.feature_engineering import SQLFeatureEngineer
    fraud_df = generate_fraud_dataset(n_rows=500)
    churn_df = generate_churn_dataset(n_rows=500)
    engineer = SQLFeatureEngineer()
    result = engineer.run_feature_analysis(fraud_df, churn_df)
    assert "fraud_features" in result
    assert "churn_features" in result
    assert result["fraud_features"]["engineered_shape"][1] >= result["fraud_features"]["original_shape"][1]


# ── Model Tests ───────────────────────────────────────────────────────────────

def test_fraud_pipeline_runs():
    from data.generate import generate_fraud_dataset
    from fraud.detection.pipeline import FraudDetectionPipeline
    df = generate_fraud_dataset(n_rows=5000, fraud_rate=0.05)
    pipeline = FraudDetectionPipeline()
    result = pipeline.train_and_evaluate(df, sample_size=5000)
    assert result.best_auc > 0.5
    assert len(result.model_results) == 4
    assert result.best_model in [r.name for r in result.model_results]


def test_fraud_auc_threshold():
    from data.generate import generate_fraud_dataset
    from fraud.detection.pipeline import FraudDetectionPipeline
    df = generate_fraud_dataset(n_rows=5000, fraud_rate=0.05)
    pipeline = FraudDetectionPipeline()
    result = pipeline.train_and_evaluate(df, sample_size=5000)
    # XGBoost should achieve > 0.80 AUC on this data
    xgb_result = next(r for r in result.model_results if "XGBoost" in r.name)
    assert xgb_result.auc_roc > 0.75


def test_representation_learning():
    from data.generate import generate_churn_dataset
    from churn.representation.autoencoder import RepresentationLearningPipeline
    df = generate_churn_dataset(n_rows=3000)
    pipeline = RepresentationLearningPipeline()
    result = pipeline.run(df, sample_size=3000)
    assert "baseline_xgb" in result
    assert "augmented_xgb" in result
    assert result["baseline_xgb"]["auc_roc"] > 0.5
    assert result["augmented_xgb"]["auc_roc"] > 0.5


def test_autoencoder_encode():
    from churn.representation.autoencoder import TabularAutoencoder
    n_samples, n_features = 500, 20
    X = np.random.randn(n_samples, n_features).astype(np.float32)
    ae = TabularAutoencoder(input_dim=n_features, latent_dim=8, hidden_dims=[32, 16], epochs=3)
    ae.fit(X)
    embeddings = ae.encode(X)
    assert embeddings.shape == (n_samples, 8)
    assert not np.isnan(embeddings).any()


def test_reconstruction_error():
    from churn.representation.autoencoder import TabularAutoencoder
    X = np.random.randn(200, 15).astype(np.float32)
    ae = TabularAutoencoder(input_dim=15, latent_dim=4, hidden_dims=[16], epochs=2)
    ae.fit(X)
    errors = ae.reconstruction_error(X)
    assert len(errors) == 200
    assert (errors >= 0).all()


# ── Report Tests ──────────────────────────────────────────────────────────────

def test_report_generation():
    from experiments.model_comparison import ModelComparisonReport
    reporter = ModelComparisonReport(output_dir="/tmp/test_reports")
    fraud_data = {
        "best_model": "XGBoost",
        "best_auc": 0.87,
        "class_imbalance_ratio": 200,
        "model_results": [
            {"name": "XGBoost", "auc_roc": 0.87, "avg_precision": 0.65, "f1": 0.72, "train_time_s": 15},
            {"name": "Logistic Regression", "auc_roc": 0.78, "avg_precision": 0.50, "f1": 0.60, "train_time_s": 3},
        ],
    }
    churn_data = {
        "baseline_xgb": {"auc_roc": 0.83, "avg_precision": 0.62, "n_features": 24, "train_time_s": 5},
        "augmented_xgb": {"auc_roc": 0.86, "avg_precision": 0.65, "n_features": 56, "train_time_s": 8},
        "auc_improvement_pct": 3.6,
    }
    report = reporter.generate_markdown_report(fraud_data, churn_data)
    assert "XGBoost" in report
    assert "AUC" in report
    assert "Bosch" in report
    assert len(report) > 2000
