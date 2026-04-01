"""
Synthetic Data Generator for Fraud & Churn Research.

Generates realistic 1M+ row datasets for:
  - Fraud detection: automotive/embedded system anomalies (Bosch-framing)
    sensor readings, CAN bus errors, ECU fault codes, network anomalies
  - Customer churn: telecom-style churn with behavioral features

Both datasets contain meaningful signal for ML research.
"""
import hashlib
import logging
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def generate_fraud_dataset(n_rows: int = 1_000_000, fraud_rate: float = 0.02,
                            seed: int = 42, output_path: str = None) -> pd.DataFrame:
    """
    Generate synthetic automotive/embedded system fraud/anomaly dataset.

    Features mirror Bosch-style ECU telemetry:
      - Sensor readings (voltage, temperature, frequency, current)
      - CAN bus metrics (error rate, message frequency, latency)
      - ECU fault codes and diagnostic flags
      - Network anomaly indicators
      - Transaction/event metadata

    Fraud label: anomalous/malicious events (sensor spoofing, CAN injection,
    firmware tampering) — 2% prevalence (highly imbalanced).
    """
    rng = np.random.default_rng(seed)
    logger.info(f"Generating {n_rows:,} fraud detection rows ({fraud_rate*100:.1f}% fraud rate)...")
    t0 = time.perf_counter()

    n_fraud = int(n_rows * fraud_rate)
    n_normal = n_rows - n_fraud

    def normal_data(n):
        return {
            # ECU sensor readings — normal operating ranges
            "voltage_v": rng.normal(12.0, 0.5, n).clip(10.0, 15.0),
            "temperature_c": rng.normal(85.0, 10.0, n).clip(20.0, 120.0),
            "current_a": rng.normal(5.0, 1.0, n).clip(0.5, 12.0),
            "frequency_hz": rng.normal(500.0, 20.0, n).clip(400.0, 620.0),
            "pressure_kpa": rng.normal(101.3, 5.0, n).clip(80.0, 130.0),
            # CAN bus metrics
            "can_error_rate": rng.beta(1, 50, n),  # mostly near 0
            "can_msg_freq": rng.normal(1000.0, 50.0, n).clip(800.0, 1200.0),
            "can_latency_ms": rng.exponential(2.0, n).clip(0.1, 20.0),
            "can_bus_load_pct": rng.normal(40.0, 8.0, n).clip(5.0, 80.0),
            # ECU diagnostic flags
            "fault_code_count": rng.poisson(0.1, n),
            "ecu_reset_count": rng.poisson(0.05, n),
            "checksum_errors": rng.poisson(0.02, n),
            "auth_failures": rng.poisson(0.01, n),
            # Network/communication
            "packet_loss_pct": rng.beta(1, 100, n) * 100,
            "retry_count": rng.poisson(0.3, n),
            "session_duration_s": rng.exponential(300.0, n).clip(1.0, 3600.0),
            "bytes_transferred": rng.lognormal(10.0, 1.0, n),
            # Categorical
            "ecu_id": rng.integers(1, 32, n),
            "protocol": rng.choice([0, 1, 2, 3], n, p=[0.5, 0.3, 0.15, 0.05]),
            "firmware_version": rng.choice([100, 110, 120, 130], n, p=[0.1, 0.2, 0.4, 0.3]),
            "time_of_day": rng.integers(0, 24, n),
            "day_of_week": rng.integers(0, 7, n),
        }

    def fraud_data(n):
        d = normal_data(n)
        # Inject anomalous patterns
        # Sensor spoofing: voltage/temp out of range
        spoof_mask = rng.random(n) < 0.4
        d["voltage_v"][spoof_mask] = rng.choice([8.5, 9.0, 14.8, 15.5], spoof_mask.sum())
        d["temperature_c"][spoof_mask] = rng.uniform(130, 180, spoof_mask.sum())
        # CAN bus injection: high error rates
        can_mask = rng.random(n) < 0.5
        d["can_error_rate"][can_mask] = rng.uniform(0.1, 0.8, can_mask.sum())
        d["can_latency_ms"][can_mask] = rng.uniform(50, 500, can_mask.sum())
        # Authentication failures
        auth_mask = rng.random(n) < 0.6
        d["auth_failures"][auth_mask] = rng.integers(5, 50, auth_mask.sum())
        d["checksum_errors"][auth_mask] = rng.integers(3, 30, auth_mask.sum())
        # Unusual network behavior
        net_mask = rng.random(n) < 0.45
        d["bytes_transferred"][net_mask] = rng.lognormal(14.0, 2.0, net_mask.sum())
        d["packet_loss_pct"][net_mask] = rng.uniform(10, 60, net_mask.sum())
        fault_mask = rng.random(n) < 0.7
        d["fault_code_count"][fault_mask] = rng.integers(3, 20, fault_mask.sum())
        return d

    normal = pd.DataFrame(normal_data(n_normal))
    normal["is_fraud"] = 0

    fraud = pd.DataFrame(fraud_data(n_fraud))
    fraud["is_fraud"] = 1

    df = pd.concat([normal, fraud], ignore_index=True)
    df = df.sample(frac=1, random_state=seed).reset_index(drop=True)
    df.insert(0, "event_id", [f"EVT{i:08d}" for i in range(len(df))])
    df["timestamp"] = pd.date_range("2023-01-01", periods=len(df), freq="1s")

    elapsed = time.perf_counter() - t0
    logger.info(f"Generated {len(df):,} rows in {elapsed:.1f}s | Fraud: {df['is_fraud'].sum():,} ({df['is_fraud'].mean()*100:.2f}%)")

    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(output_path, index=False)
        logger.info(f"Saved to {output_path}")

    return df


def generate_churn_dataset(n_rows: int = 500_000, churn_rate: float = 0.15,
                            seed: int = 42, output_path: str = None) -> pd.DataFrame:
    """
    Generate synthetic customer churn dataset.

    Features: usage patterns, contract details, support interactions,
    billing history, demographic proxies.
    Churn label: customer left within 30 days.
    """
    rng = np.random.default_rng(seed + 1)
    logger.info(f"Generating {n_rows:,} churn rows ({churn_rate*100:.1f}% churn rate)...")
    t0 = time.perf_counter()

    n_churn = int(n_rows * churn_rate)
    n_stay = n_rows - n_churn

    def stay_data(n):
        return {
            "tenure_months": rng.integers(6, 120, n),
            "monthly_charge": rng.normal(55.0, 15.0, n).clip(20.0, 120.0),
            "total_charges": rng.lognormal(7.5, 0.8, n),
            "num_products": rng.integers(1, 6, n),
            "support_calls_6m": rng.poisson(0.8, n),
            "support_escalations": rng.poisson(0.1, n),
            "avg_monthly_usage": rng.normal(200.0, 50.0, n).clip(10.0, 500.0),
            "usage_trend_3m": rng.normal(0.05, 0.1, n),  # positive = growing
            "payment_delays_12m": rng.poisson(0.2, n),
            "contract_type": rng.choice([0, 1, 2], n, p=[0.3, 0.4, 0.3]),  # monthly/annual/2yr
            "has_paperless": rng.integers(0, 2, n),
            "has_auto_pay": rng.integers(0, 2, n),
            "nps_score": rng.integers(6, 11, n),
            "days_since_login": rng.exponential(3.0, n).clip(0, 30).astype(int),
            "feature_adoption_score": rng.beta(5, 2, n),
            "referral_count": rng.poisson(0.5, n),
            "discount_active": rng.integers(0, 2, n),
            "region": rng.integers(0, 8, n),
            "segment": rng.choice([0, 1, 2, 3], n, p=[0.4, 0.3, 0.2, 0.1]),
        }

    def churn_data(n):
        d = stay_data(n)
        # Churn signals: short tenure, high charges, low usage, bad NPS
        short_mask = rng.random(n) < 0.6
        d["tenure_months"][short_mask] = rng.integers(1, 12, short_mask.sum())
        high_charge = rng.random(n) < 0.5
        d["monthly_charge"][high_charge] = rng.normal(80.0, 20.0, high_charge.sum()).clip(60.0, 150.0)
        d["support_calls_6m"] = (d["support_calls_6m"] + rng.poisson(2.0, n)).clip(0, 20)
        d["support_escalations"] = (d["support_escalations"] + rng.poisson(1.0, n)).clip(0, 10)
        d["nps_score"] = rng.integers(0, 7, n)
        d["usage_trend_3m"] = rng.normal(-0.15, 0.1, n)  # declining usage
        d["days_since_login"] = rng.integers(10, 90, n)
        d["feature_adoption_score"] = rng.beta(2, 5, n)
        d["payment_delays_12m"] = (d["payment_delays_12m"] + rng.poisson(1.5, n)).clip(0, 10)
        d["contract_type"] = rng.choice([0, 1, 2], n, p=[0.7, 0.25, 0.05])  # mostly monthly
        return d

    stay = pd.DataFrame(stay_data(n_stay))
    stay["churned"] = 0

    churn = pd.DataFrame(churn_data(n_churn))
    churn["churned"] = 1

    df = pd.concat([stay, churn], ignore_index=True)
    df = df.sample(frac=1, random_state=seed).reset_index(drop=True)
    df.insert(0, "customer_id", [f"CUST{i:08d}" for i in range(len(df))])

    elapsed = time.perf_counter() - t0
    logger.info(f"Generated {len(df):,} rows in {elapsed:.1f}s | Churn: {df['churned'].sum():,} ({df['churned'].mean()*100:.2f}%)")

    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(output_path, index=False)
        logger.info(f"Saved to {output_path}")

    return df
