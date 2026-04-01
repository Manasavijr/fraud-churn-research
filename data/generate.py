"""
Synthetic Data Generator.

Generates two production-scale datasets:
  1. Fraud Detection: ECU/sensor anomaly events (Bosch automotive framing)
     - 1M+ rows, 30 features, ~0.5% fraud rate (highly imbalanced)
  2. Churn Prediction: Connected vehicle / telematics customer data
     - 500K rows, 45 features, ~15% churn rate

Both datasets mirror real-world imbalance and feature distributions
found in automotive/industrial ML applications.
"""
import logging
import numpy as np
import pandas as pd
from pathlib import Path

logger = logging.getLogger(__name__)


def generate_fraud_dataset(n_rows: int = 1_000_000, fraud_rate: float = 0.005,
                           random_state: int = 42) -> pd.DataFrame:
    """
    Generate synthetic automotive ECU fraud/anomaly detection dataset.

    Features mirror embedded system telemetry:
    - Sensor readings (voltage, temperature, frequency)
    - Communication patterns (CAN bus, OBD-II)
    - Behavioral features (timing, sequence anomalies)
    - Network features (message rate, payload size)
    """
    np.random.seed(random_state)
    n_fraud = int(n_rows * fraud_rate)
    n_normal = n_rows - n_fraud

    def make_normal(n):
        return {
            # Sensor features
            "voltage_v": np.random.normal(12.0, 0.3, n),
            "temperature_c": np.random.normal(85.0, 5.0, n),
            "frequency_hz": np.random.normal(100.0, 2.0, n),
            "pressure_bar": np.random.normal(2.5, 0.1, n),
            "current_a": np.random.normal(5.0, 0.5, n),
            # CAN bus features
            "can_message_rate": np.random.normal(500, 20, n),
            "can_payload_size": np.random.randint(1, 9, n).astype(float),
            "can_error_count": np.random.poisson(0.1, n).astype(float),
            "can_bus_load_pct": np.random.normal(40, 5, n),
            "can_arbitration_id": np.random.randint(0, 2048, n).astype(float),
            # Timing features
            "response_time_ms": np.random.exponential(10, n),
            "inter_arrival_ms": np.random.exponential(2, n),
            "sequence_gap": np.random.poisson(0.05, n).astype(float),
            "clock_drift_us": np.random.normal(0, 5, n),
            # Behavioral features
            "session_duration_s": np.random.exponential(300, n),
            "command_count": np.random.poisson(50, n).astype(float),
            "unique_commands": np.random.randint(5, 25, n).astype(float),
            "retry_count": np.random.poisson(0.2, n).astype(float),
            "error_rate": np.random.beta(1, 50, n),
            # ECU identity features
            "ecu_id": np.random.randint(1, 20, n).astype(float),
            "firmware_version": np.random.randint(100, 120, n).astype(float),
            "diagnostic_code_count": np.random.poisson(0.3, n).astype(float),
            # Aggregated window features
            "rolling_mean_voltage": np.random.normal(12.0, 0.2, n),
            "rolling_std_voltage": np.random.exponential(0.1, n),
            "rolling_mean_temp": np.random.normal(85.0, 3.0, n),
            "rolling_max_error": np.random.poisson(0.1, n).astype(float),
            # Network features
            "network_latency_ms": np.random.exponential(5, n),
            "packet_loss_rate": np.random.beta(1, 100, n),
            "bandwidth_mbps": np.random.normal(100, 10, n),
            # Time features
            "hour_of_day": np.random.randint(0, 24, n).astype(float),
            "is_weekend": np.random.binomial(1, 0.28, n).astype(float),
        }

    def make_fraud(n):
        d = make_normal(n)
        # Fraud patterns: voltage spikes, timing anomalies, high error rates
        d["voltage_v"] = np.random.choice(
            [np.random.normal(12.0, 0.3, n), np.random.normal(15.0, 1.5, n)],
            p=[0.3, 0.7]
        ) if n > 0 else d["voltage_v"]
        d["can_error_count"] = np.random.poisson(5, n).astype(float)
        d["response_time_ms"] = np.random.exponential(100, n)
        d["error_rate"] = np.random.beta(5, 10, n)
        d["sequence_gap"] = np.random.poisson(3, n).astype(float)
        d["retry_count"] = np.random.poisson(5, n).astype(float)
        d["diagnostic_code_count"] = np.random.poisson(8, n).astype(float)
        d["packet_loss_rate"] = np.random.beta(5, 20, n)
        return d

    normal_data = make_normal(n_normal)
    fraud_data = make_fraud(n_fraud)

    normal_df = pd.DataFrame(normal_data)
    normal_df["label"] = 0

    fraud_df = pd.DataFrame(fraud_data)
    fraud_df["label"] = 1

    df = pd.concat([normal_df, fraud_df], ignore_index=True)
    df = df.sample(frac=1, random_state=random_state).reset_index(drop=True)
    df["event_id"] = range(len(df))
    df["timestamp"] = pd.date_range("2023-01-01", periods=len(df), freq="1s")

    logger.info(f"Generated fraud dataset: {len(df):,} rows, {df['label'].mean()*100:.2f}% fraud rate")
    return df


def generate_churn_dataset(n_rows: int = 500_000, churn_rate: float = 0.15,
                           random_state: int = 42) -> pd.DataFrame:
    """
    Generate synthetic connected vehicle / telematics customer churn dataset.

    Features mirror automotive subscription/service data:
    - Usage patterns (driving behavior, service usage)
    - Contract features (tenure, plan type, billing)
    - Engagement features (app usage, support calls)
    - Vehicle features (age, model, diagnostics)
    """
    np.random.seed(random_state)
    n = n_rows

    df = pd.DataFrame({
        # Contract features
        "tenure_months": np.random.exponential(24, n).clip(1, 120).astype(int),
        "contract_type": np.random.choice(["monthly", "annual", "biannual"], n, p=[0.5, 0.35, 0.15]),
        "monthly_charge": np.random.normal(45, 15, n).clip(10, 150),
        "total_charges": np.random.exponential(1000, n).clip(10, 10000),
        "payment_method": np.random.choice(["auto_pay", "manual", "invoice"], n, p=[0.6, 0.3, 0.1]),
        "num_products": np.random.randint(1, 6, n),
        # Usage features
        "monthly_km_driven": np.random.normal(1500, 500, n).clip(0),
        "app_sessions_monthly": np.random.poisson(15, n),
        "api_calls_monthly": np.random.poisson(200, n),
        "feature_adoption_rate": np.random.beta(2, 3, n),
        "last_login_days_ago": np.random.exponential(7, n).clip(0, 365),
        # Support features
        "support_calls_6m": np.random.poisson(1, n),
        "support_tickets_open": np.random.poisson(0.2, n),
        "nps_score": np.random.randint(0, 11, n),
        "csat_score": np.random.normal(4.0, 1.0, n).clip(1, 5),
        # Vehicle features
        "vehicle_age_years": np.random.exponential(4, n).clip(0, 15),
        "vehicle_model_year": np.random.randint(2010, 2025, n),
        "diagnostic_events_6m": np.random.poisson(2, n),
        "recall_pending": np.random.binomial(1, 0.05, n),
        # Behavioral aggregates
        "days_since_last_service": np.random.exponential(90, n).clip(0, 730),
        "avg_trip_duration_min": np.random.normal(25, 10, n).clip(1),
        "night_driving_pct": np.random.beta(2, 8, n),
        "highway_pct": np.random.beta(3, 4, n),
        "idle_time_pct": np.random.beta(1, 5, n),
        # Engagement scores (derived)
        "engagement_score": np.random.beta(3, 3, n),
        "health_score": np.random.beta(4, 2, n),
        "risk_score": np.random.beta(2, 5, n),
        # Demographics
        "region": np.random.choice(["north", "south", "east", "west", "central"], n),
        "segment": np.random.choice(["consumer", "fleet", "enterprise"], n, p=[0.6, 0.3, 0.1]),
        "years_with_brand": np.random.exponential(3, n).clip(0, 20),
    })

    # Generate churn label with realistic correlations
    churn_prob = (
        0.3 * (df["tenure_months"] < 6).astype(float) +
        0.2 * (df["last_login_days_ago"] > 30).astype(float) +
        0.2 * (df["support_calls_6m"] > 3).astype(float) +
        0.15 * (df["nps_score"] < 5).astype(float) +
        0.1 * (df["contract_type"] == "monthly").astype(float) +
        0.05 * df["risk_score"]
    )
    churn_prob = (churn_prob / churn_prob.max() * churn_rate * 2).clip(0, 1)
    df["churn"] = np.random.binomial(1, churn_prob).astype(int)

    # Adjust to target churn rate
    actual_rate = df["churn"].mean()
    if actual_rate < churn_rate * 0.8:
        extra_churn_idx = df[df["churn"] == 0].sample(
            int((churn_rate - actual_rate) * n), random_state=random_state
        ).index
        df.loc[extra_churn_idx, "churn"] = 1

    df["customer_id"] = range(len(df))
    logger.info(f"Generated churn dataset: {len(df):,} rows, {df['churn'].mean()*100:.2f}% churn rate")
    return df


def save_datasets(output_dir: str = "data/raw"):
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    logger.info("Generating fraud dataset (1M rows)...")
    fraud_df = generate_fraud_dataset(n_rows=1_000_000)
    fraud_df.to_parquet(f"{output_dir}/fraud_dataset.parquet", index=False)
    logger.info(f"Saved fraud dataset: {fraud_df.shape}")

    logger.info("Generating churn dataset (500K rows)...")
    churn_df = generate_churn_dataset(n_rows=500_000)
    churn_df.to_parquet(f"{output_dir}/churn_dataset.parquet", index=False)
    logger.info(f"Saved churn dataset: {churn_df.shape}")
    return fraud_df, churn_df


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    save_datasets()
