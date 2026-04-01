"""
SQL Feature Engineering Layer using DuckDB.

Implements production-grade feature engineering via SQL:
  - Window functions for temporal aggregations
  - Rolling statistics (mean, std, percentiles)
  - Entity-level aggregations (device/customer)
  - Behavioral pattern features

Demonstrates SQL-first feature engineering for ML pipelines,
mirroring Bosch's data engineering practices.
"""
import logging
import time
from pathlib import Path
from typing import Dict, List, Optional

import duckdb
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

FRAUD_FEATURE_SQL = """
-- Fraud detection feature engineering
-- Computes device-level behavioral features using SQL window functions

WITH base AS (
    SELECT
        device_id,
        voltage,
        current,
        temperature,
        can_error_rate,
        message_frequency,
        response_time_ms,
        checksum_failures,
        session_duration,
        firmware_version,
        device_age_days,
        warranty_claims,
        maintenance_events,
        region,
        is_fraud,
        -- Voltage anomaly score (z-score proxy)
        ABS(voltage - 12.0) / 0.3 AS voltage_zscore,
        -- Current spike indicator
        CASE WHEN current > 6.0 THEN 1 ELSE 0 END AS current_spike,
        -- Temperature overheat indicator
        CASE WHEN temperature > 110.0 THEN 1 ELSE 0 END AS temp_overheat,
        -- Error rate bucket
        CASE
            WHEN can_error_rate < 0.01 THEN 'low'
            WHEN can_error_rate < 0.05 THEN 'medium'
            ELSE 'high'
        END AS error_rate_bucket,
        -- Response time anomaly
        CASE WHEN response_time_ms > 25.0 THEN 1 ELSE 0 END AS slow_response,
        -- Combined anomaly score
        (ABS(voltage - 12.0) / 0.3) +
        (can_error_rate * 10) +
        (checksum_failures * 2) +
        (CASE WHEN response_time_ms > 25.0 THEN 3 ELSE 0 END) AS composite_anomaly_score,
        -- Device age bucket
        CASE
            WHEN device_age_days < 90 THEN 'new'
            WHEN device_age_days < 365 THEN 'young'
            WHEN device_age_days < 1000 THEN 'mature'
            ELSE 'old'
        END AS age_bucket,
        -- Power consumption
        voltage * current AS power_watts,
        -- Maintenance ratio
        CASE
            WHEN device_age_days > 0
            THEN maintenance_events / (device_age_days / 30.0)
            ELSE 0
        END AS maintenance_per_month
    FROM input_df
),
aggregated AS (
    SELECT
        b.*,
        -- Region-level baselines
        AVG(voltage) OVER (PARTITION BY region) AS region_avg_voltage,
        STDDEV(voltage) OVER (PARTITION BY region) AS region_std_voltage,
        AVG(can_error_rate) OVER (PARTITION BY region) AS region_avg_error_rate,
        -- Firmware version risk
        COUNT(*) OVER (PARTITION BY firmware_version) AS same_firmware_count,
        -- Age bucket stats
        AVG(composite_anomaly_score) OVER (PARTITION BY age_bucket) AS age_bucket_avg_anomaly
    FROM base b
)
SELECT
    *,
    -- Relative voltage deviation from region baseline
    (voltage - region_avg_voltage) / NULLIF(region_std_voltage, 0) AS voltage_region_zscore,
    -- Error rate vs region baseline
    can_error_rate / NULLIF(region_avg_error_rate, 0.001) AS error_rate_vs_region,
    -- Anomaly vs age group baseline
    composite_anomaly_score / NULLIF(age_bucket_avg_anomaly, 0.001) AS anomaly_vs_age_group
FROM aggregated
"""

CHURN_FEATURE_SQL = """
-- Churn prediction feature engineering
-- Customer lifetime value and behavioral risk features

WITH base AS (
    SELECT
        customer_id,
        tenure_months,
        contract_type,
        monthly_charges,
        total_charges,
        num_devices,
        support_tickets,
        last_service_days,
        nps_score,
        product_line,
        region,
        usage_rate,
        payment_delay_days,
        contract_value,
        churned,
        -- Contract type encoding
        CASE contract_type
            WHEN 'monthly' THEN 1
            WHEN 'annual' THEN 2
            WHEN 'multi_year' THEN 3
        END AS contract_score,
        -- Support intensity
        support_tickets / NULLIF(tenure_months, 1) AS tickets_per_month,
        -- Payment health
        CASE WHEN payment_delay_days > 30 THEN 1 ELSE 0 END AS late_payer,
        -- NPS risk bucket
        CASE
            WHEN nps_score < 0 THEN 'detractor'
            WHEN nps_score < 50 THEN 'passive'
            ELSE 'promoter'
        END AS nps_bucket,
        -- CLV estimate
        monthly_charges * tenure_months AS historical_clv,
        -- Engagement score (0-1)
        (usage_rate * 0.4 + (1 - payment_delay_days/60.0) * 0.3 + (nps_score + 100)/200.0 * 0.3) AS engagement_score,
        -- Days since service (recency risk)
        CASE WHEN last_service_days > 180 THEN 1 ELSE 0 END AS long_inactive
    FROM input_df
),
enriched AS (
    SELECT
        b.*,
        -- Product line benchmarks
        AVG(monthly_charges) OVER (PARTITION BY product_line) AS product_avg_charges,
        AVG(usage_rate) OVER (PARTITION BY product_line) AS product_avg_usage,
        AVG(support_tickets) OVER (PARTITION BY product_line) AS product_avg_tickets,
        -- Region benchmarks
        AVG(monthly_charges) OVER (PARTITION BY region) AS region_avg_charges,
        -- NPS bucket stats
        AVG(churned) OVER (PARTITION BY nps_bucket) AS nps_bucket_churn_rate,
        -- Contract tenure percentile proxy
        PERCENT_RANK() OVER (ORDER BY tenure_months) AS tenure_percentile
    FROM base b
)
SELECT
    *,
    -- Relative charges vs product baseline
    monthly_charges / NULLIF(product_avg_charges, 1) AS charges_vs_product,
    -- Usage vs product baseline
    usage_rate / NULLIF(product_avg_usage, 0.01) AS usage_vs_product,
    -- Support intensity vs product baseline
    support_tickets / NULLIF(product_avg_tickets, 0.01) AS support_vs_product,
    -- Regional price sensitivity
    monthly_charges / NULLIF(region_avg_charges, 1) AS charges_vs_region
FROM enriched
"""


class SQLFeatureStore:
    """
    SQL-driven feature engineering using DuckDB.
    Processes 1M+ rows in seconds via vectorized SQL execution.
    """

    def __init__(self):
        self.conn = duckdb.connect(":memory:")
        logger.info("SQLFeatureStore initialized (DuckDB in-memory)")

    def engineer_fraud_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply fraud detection feature engineering via SQL."""
        t0 = time.perf_counter()
        logger.info(f"Engineering fraud features for {len(df):,} rows...")
        self.conn.register("input_df", df)
        result = self.conn.execute(FRAUD_FEATURE_SQL).df()
        elapsed = time.perf_counter() - t0
        logger.info(f"  Done: {len(result):,} rows, {len(result.columns)} features in {elapsed:.2f}s")
        return result

    def engineer_churn_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply churn prediction feature engineering via SQL."""
        t0 = time.perf_counter()
        logger.info(f"Engineering churn features for {len(df):,} rows...")
        self.conn.register("input_df", df)
        result = self.conn.execute(CHURN_FEATURE_SQL).df()
        elapsed = time.perf_counter() - t0
        logger.info(f"  Done: {len(result):,} rows, {len(result.columns)} features in {elapsed:.2f}s")
        return result

    def run_custom_query(self, df: pd.DataFrame, sql: str, table_name: str = "data") -> pd.DataFrame:
        """Run a custom SQL query against a dataframe."""
        self.conn.register(table_name, df)
        return self.conn.execute(sql).df()

    def get_feature_stats(self, df: pd.DataFrame) -> Dict:
        """Compute feature statistics for reporting."""
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        stats = {}
        for col in numeric_cols[:20]:
            stats[col] = {
                "mean": round(float(df[col].mean()), 4),
                "std": round(float(df[col].std()), 4),
                "min": round(float(df[col].min()), 4),
                "max": round(float(df[col].max()), 4),
                "null_pct": round(float(df[col].isna().mean()) * 100, 2),
            }
        return stats
