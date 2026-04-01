"""
Synthetic Dataset Generator.

Generates 1M+ row datasets for:
  - Fraud detection (highly imbalanced: 0.5% fraud rate, mimicking automotive/industrial sensor fraud)
  - Customer churn prediction (30% churn rate)

Features mirror real Bosch/automotive use cases:
  - ECU sensor readings, voltage anomalies, communication errors
  - Device lifecycle, maintenance events, warranty claims
"""
import hashlib
import logging
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Tuple

logger = logging.getLogger(__name__)
np.random.seed(42)


def generate_fraud_dataset(n_samples: int = 1_000_000) -> pd.DataFrame:
    """
    Generate synthetic fraud detection dataset.

    Mimics industrial/automotive anomaly detection:
    - ECU communication fraud (spoofed CAN messages)
    - Sensor reading manipulation
    - Warranty fraud patterns

    Fraud rate: ~0.5% (highly imbalanced)
    """
    logger.info(f"Generating fraud dataset: {n_samples:,} samples")
    n_fraud = int(n_samples * 0.005)
    n_normal = n_samples - n_fraud

    # Normal device behavior
    normal = pd.DataFrame({
        "device_id": [f"ECU_{i:08d}" for i in range(n_normal)],
        "voltage": np.random.normal(12.0, 0.3, n_normal),
        "current": np.random.normal(2.5, 0.4, n_normal),
        "temperature": np.random.normal(75.0, 8.0, n_normal),
        "can_error_rate": np.random.exponential(0.01, n_normal),
        "message_frequency": np.random.normal(100.0, 5.0, n_normal),
        "response_time_ms": np.random.normal(8.0, 1.5, n_normal),
        "checksum_failures": np.random.poisson(0.02, n_normal),
        "session_duration": np.random.exponential(300, n_normal),
        "firmware_version": np.random.choice([1, 2, 3, 4], n_normal, p=[0.1, 0.2, 0.3, 0.4]),
        "region": np.random.choice(["EU", "NA", "APAC", "LATAM"], n_normal, p=[0.4, 0.3, 0.2, 0.1]),
        "device_age_days": np.random.exponential(400, n_normal),
        "warranty_claims": np.random.poisson(0.1, n_normal),
        "maintenance_events": np.random.poisson(1.5, n_normal),
        "is_fraud": 0,
    })

    # Fraudulent behavior — anomalous patterns
    fraud = pd.DataFrame({
        "device_id": [f"ECU_F{i:08d}" for i in range(n_fraud)],
        "voltage": np.random.normal(12.0, 0.3, n_fraud) + np.random.choice([-2, 2], n_fraud) * np.random.exponential(1.5, n_fraud),
        "current": np.random.normal(2.5, 0.4, n_fraud) + np.random.exponential(2.0, n_fraud),
        "temperature": np.random.normal(75.0, 8.0, n_fraud) + np.random.exponential(20.0, n_fraud),
        "can_error_rate": np.random.exponential(0.15, n_fraud),
        "message_frequency": np.random.normal(100.0, 5.0, n_fraud) * np.random.choice([0.3, 2.5], n_fraud),
        "response_time_ms": np.random.normal(8.0, 1.5, n_fraud) + np.random.exponential(15.0, n_fraud),
        "checksum_failures": np.random.poisson(3.5, n_fraud),
        "session_duration": np.random.exponential(30, n_fraud),
        "firmware_version": np.random.choice([1, 2, 3, 4], n_fraud, p=[0.5, 0.3, 0.15, 0.05]),
        "region": np.random.choice(["EU", "NA", "APAC", "LATAM"], n_fraud, p=[0.3, 0.2, 0.3, 0.2]),
        "device_age_days": np.random.exponential(100, n_fraud),
        "warranty_claims": np.random.poisson(3.0, n_fraud),
        "maintenance_events": np.random.poisson(0.3, n_fraud),
        "is_fraud": 1,
    })

    df = pd.concat([normal, fraud], ignore_index=True).sample(frac=1, random_state=42).reset_index(drop=True)

    # Clip to realistic ranges
    df["voltage"] = df["voltage"].clip(0, 24)
    df["current"] = df["current"].clip(0, 20)
    df["temperature"] = df["temperature"].clip(0, 200)
    df["can_error_rate"] = df["can_error_rate"].clip(0, 1)
    df["response_time_ms"] = df["response_time_ms"].clip(0.1, 500)

    logger.info(f"  Fraud rate: {df['is_fraud'].mean():.4f} ({df['is_fraud'].sum():,} fraud cases)")
    return df


def generate_churn_dataset(n_samples: int = 1_000_000) -> pd.DataFrame:
    """
    Generate synthetic churn prediction dataset.

    Mimics B2B industrial customer churn (Bosch equipment/service contracts):
    - Device maintenance contracts
    - Service subscription renewals
    - Warranty extensions

    Churn rate: ~28%
    """
    logger.info(f"Generating churn dataset: {n_samples:,} samples")

    tenure = np.random.exponential(24, n_samples).clip(1, 120)
    contract_type = np.random.choice(["monthly", "annual", "multi_year"], n_samples, p=[0.3, 0.5, 0.2])

    # Churn probability based on features
    churn_prob = (
        0.05
        + 0.3 * (contract_type == "monthly").astype(float)
        + 0.15 * (np.random.uniform(0, 1, n_samples) < 0.3).astype(float)  # had support issues
        - 0.1 * np.clip(tenure / 60, 0, 1)
        + 0.2 * (np.random.uniform(0, 1, n_samples) < 0.2).astype(float)  # competitor offer
    ).clip(0.01, 0.95)

    churned = np.random.binomial(1, churn_prob)

    df = pd.DataFrame({
        "customer_id": [f"CUST_{i:08d}" for i in range(n_samples)],
        "tenure_months": tenure.astype(int),
        "contract_type": contract_type,
        "monthly_charges": np.random.normal(850, 200, n_samples).clip(200, 3000),
        "total_charges": tenure * np.random.normal(850, 200, n_samples).clip(200, 3000),
        "num_devices": np.random.poisson(4, n_samples).clip(1, 50),
        "support_tickets": np.random.poisson(1.5, n_samples).clip(0, 20),
        "last_service_days": np.random.exponential(45, n_samples).clip(0, 365),
        "nps_score": np.random.normal(35, 25, n_samples).clip(-100, 100),
        "product_line": np.random.choice(["PowerTools", "Automotive", "Industrial", "HVAC"], n_samples),
        "region": np.random.choice(["EU", "NA", "APAC", "LATAM"], n_samples, p=[0.4, 0.3, 0.2, 0.1]),
        "usage_rate": np.random.beta(2, 2, n_samples),
        "payment_delay_days": np.random.exponential(3, n_samples).clip(0, 60),
        "contract_value": np.random.lognormal(9, 1, n_samples).clip(1000, 500000),
        "churned": churned,
    })

    logger.info(f"  Churn rate: {df['churned'].mean():.4f} ({df['churned'].sum():,} churned)")
    return df


def save_datasets(output_dir: str = "data/synthetic", n_samples: int = 1_000_000):
    """Generate and save both datasets."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    fraud_df = generate_fraud_dataset(n_samples)
    fraud_path = out / "fraud_dataset.parquet"
    fraud_df.to_parquet(fraud_path, index=False)
    logger.info(f"Saved fraud dataset: {fraud_path} ({len(fraud_df):,} rows)")

    churn_df = generate_churn_dataset(n_samples)
    churn_path = out / "churn_dataset.parquet"
    churn_df.to_parquet(churn_path, index=False)
    logger.info(f"Saved churn dataset: {churn_path} ({len(churn_df):,} rows)")

    return fraud_path, churn_path


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    save_datasets()
