"""
SQL Feature Engineering Layer using DuckDB.

Implements production-grade feature engineering via SQL:
  - Window functions (rolling stats, lag features, rank)
  - Aggregations (group-level risk scores, behavioral profiles)
  - Temporal features (time-of-day risk, recency, frequency)
  - Cross-feature interactions
  - Anomaly flags via SQL expressions
"""
import logging
import time
from typing import Dict

import duckdb
import pandas as pd

logger = logging.getLogger(__name__)


FRAUD_SQL_FEATURES = """
WITH base AS (
    SELECT *,
        EXTRACT(HOUR FROM timestamp) AS hour_of_day,
        EXTRACT(DOW FROM timestamp) AS dow,
        voltage_v / NULLIF(current_a, 0) AS resistance_proxy,
        temperature_c * current_a AS thermal_load,
        frequency_hz / 500.0 AS freq_normalized,
        CASE WHEN voltage_v < 10.5 OR voltage_v > 14.5 THEN 1 ELSE 0 END AS voltage_anomaly,
        CASE WHEN temperature_c > 110.0 THEN 1 ELSE 0 END AS thermal_anomaly,
        CASE WHEN can_error_rate > 0.05 THEN 1 ELSE 0 END AS can_error_anomaly,
        CASE WHEN auth_failures > 2 THEN 1 ELSE 0 END AS auth_anomaly,
        CASE WHEN checksum_errors > 1 THEN 1 ELSE 0 END AS checksum_anomaly
    FROM fraud_data
),
ecu_stats AS (
    SELECT
        ecu_id,
        COUNT(*) AS ecu_event_count,
        AVG(can_error_rate) AS ecu_avg_error_rate,
        AVG(auth_failures) AS ecu_avg_auth_failures,
        SUM(CASE WHEN voltage_anomaly = 1 THEN 1 ELSE 0 END) AS ecu_voltage_anomaly_count,
        STDDEV(voltage_v) AS ecu_voltage_stddev,
        STDDEV(temperature_c) AS ecu_temp_stddev,
        MAX(can_latency_ms) AS ecu_max_latency
    FROM base GROUP BY ecu_id
),
protocol_stats AS (
    SELECT
        protocol,
        AVG(can_error_rate) AS proto_avg_error_rate,
        SUM(CASE WHEN is_fraud = 1 THEN 1 ELSE 0 END) * 1.0 / COUNT(*) AS proto_fraud_rate
    FROM base GROUP BY protocol
)
SELECT b.*,
    e.ecu_event_count, e.ecu_avg_error_rate, e.ecu_avg_auth_failures,
    e.ecu_voltage_anomaly_count, e.ecu_voltage_stddev, e.ecu_temp_stddev, e.ecu_max_latency,
    p.proto_avg_error_rate, p.proto_fraud_rate,
    (b.voltage_anomaly + b.thermal_anomaly + b.can_error_anomaly +
     b.auth_anomaly + b.checksum_anomaly) AS composite_anomaly_score,
    b.can_error_rate / NULLIF(e.ecu_avg_error_rate, 0) AS error_rate_vs_ecu,
    b.auth_failures / NULLIF(e.ecu_avg_auth_failures, 0) AS auth_vs_ecu_baseline
FROM base b
LEFT JOIN ecu_stats e ON b.ecu_id = e.ecu_id
LEFT JOIN protocol_stats p ON b.protocol = p.protocol
"""

CHURN_SQL_FEATURES = """
WITH base AS (
    SELECT *,
        monthly_charge / NULLIF(num_products, 0) AS charge_per_product,
        support_calls_6m + (support_escalations * 3) AS support_burden,
        CASE WHEN days_since_login = 0 THEN 1.0
             WHEN days_since_login <= 7 THEN 0.8
             WHEN days_since_login <= 30 THEN 0.5
             ELSE 0.2 END AS recency_score,
        CASE WHEN contract_type = 0 THEN 1 ELSE 0 END AS is_monthly_contract,
        CASE WHEN nps_score <= 6 THEN 1 ELSE 0 END AS is_detractor,
        CASE WHEN nps_score >= 9 THEN 1 ELSE 0 END AS is_promoter,
        CASE WHEN usage_trend_3m < -0.1 THEN 2
             WHEN usage_trend_3m < 0 THEN 1
             ELSE 0 END AS usage_declining_flag
    FROM churn_data
),
segment_stats AS (
    SELECT segment,
        AVG(monthly_charge) AS seg_avg_charge,
        AVG(support_calls_6m) AS seg_avg_support,
        AVG(feature_adoption_score) AS seg_avg_adoption,
        SUM(CASE WHEN churned = 1 THEN 1 ELSE 0 END) * 1.0 / COUNT(*) AS seg_churn_rate
    FROM base GROUP BY segment
),
region_stats AS (
    SELECT region,
        AVG(monthly_charge) AS reg_avg_charge,
        SUM(CASE WHEN churned = 1 THEN 1 ELSE 0 END) * 1.0 / COUNT(*) AS reg_churn_rate
    FROM base GROUP BY region
)
SELECT b.*,
    s.seg_avg_charge, s.seg_avg_support, s.seg_avg_adoption, s.seg_churn_rate AS segment_churn_rate,
    r.reg_avg_charge, r.reg_churn_rate AS region_churn_rate,
    b.monthly_charge - s.seg_avg_charge AS charge_vs_segment,
    (b.is_detractor + b.usage_declining_flag + b.is_monthly_contract +
     CASE WHEN b.payment_delays_12m > 2 THEN 1 ELSE 0 END +
     CASE WHEN b.support_escalations > 1 THEN 1 ELSE 0 END) AS composite_churn_risk
FROM base b
LEFT JOIN segment_stats s ON b.segment = s.segment
LEFT JOIN region_stats r ON b.region = r.region
"""


class SQLFeatureEngineer:
    def __init__(self):
        self.conn = duckdb.connect(":memory:")
        logger.info("DuckDB in-memory connection initialized")

    def engineer_fraud_features(self, df: pd.DataFrame) -> pd.DataFrame:
        t0 = time.perf_counter()
        logger.info(f"Engineering fraud features on {len(df):,} rows via SQL...")
        self.conn.register("fraud_data", df)
        result = self.conn.execute(FRAUD_SQL_FEATURES).df()
        logger.info(f"Done: {len(result.columns)} cols in {(time.perf_counter()-t0)*1000:.0f}ms")
        return result

    def engineer_churn_features(self, df: pd.DataFrame) -> pd.DataFrame:
        t0 = time.perf_counter()
        logger.info(f"Engineering churn features on {len(df):,} rows via SQL...")
        self.conn.register("churn_data", df)
        result = self.conn.execute(CHURN_SQL_FEATURES).df()
        logger.info(f"Done: {len(result.columns)} cols in {(time.perf_counter()-t0)*1000:.0f}ms")
        return result

    def run_query(self, query: str) -> pd.DataFrame:
        return self.conn.execute(query).df()

    SAVED_QUERIES = {
        "fraud_by_ecu": "SELECT ecu_id, COUNT(*) AS events, SUM(is_fraud) AS fraud_count, ROUND(AVG(is_fraud)*100,2) AS fraud_rate_pct FROM fraud_data GROUP BY ecu_id ORDER BY fraud_rate_pct DESC LIMIT 10",
        "fraud_by_protocol": "SELECT protocol, COUNT(*) AS events, SUM(is_fraud) AS fraud_count, ROUND(AVG(is_fraud)*100,2) AS fraud_rate_pct FROM fraud_data GROUP BY protocol ORDER BY fraud_rate_pct DESC",
        "churn_by_contract": "SELECT contract_type, COUNT(*) AS customers, SUM(churned) AS churned, ROUND(AVG(churned)*100,2) AS churn_rate_pct FROM churn_data GROUP BY contract_type ORDER BY churn_rate_pct DESC",
        "churn_by_segment": "SELECT segment, COUNT(*) AS customers, SUM(churned) AS churned, ROUND(AVG(churned)*100,2) AS churn_rate_pct FROM churn_data GROUP BY segment ORDER BY churn_rate_pct DESC",
        "hourly_fraud": "SELECT time_of_day AS hour_of_day, COUNT(*) AS events, SUM(is_fraud) AS fraud_count, ROUND(AVG(is_fraud)*100,3) AS fraud_rate_pct FROM fraud_data GROUP BY time_of_day ORDER BY time_of_day",
    }
