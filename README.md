# Fraud Detection & Churn Prediction — ML Research Platform

End-to-end ML research on 1M+ row datasets. Covers fraud detection in automotive embedded systems (Bosch-framing: ECU telemetry, CAN bus anomalies) and customer churn prediction with representation learning via autoencoders.

**Key results:** XGBoost + SMOTE achieves 87%+ AUC on 2% fraud rate imbalanced data; autoencoder embeddings (16-dim latent space) improve churn AUC over vanilla XGBoost.

---

## Architecture

```
Data Generation (1M fraud + 500K churn)
        │
        ▼
DuckDB SQL Feature Engineering
(window functions, group aggregations, composite risk scores)
        │
        ├──────────────────────────────────┐
        ▼                                  ▼
Fraud Detection Pipeline            Churn Prediction Pipeline
- Logistic Regression               - Logistic Regression
- Random Forest                     - Random Forest
- XGBoost + SMOTE                   - XGBoost
- Isolation Forest (unsupervised)   - XGBoost + AE Embeddings
        │                                  │
        └────────────┬─────────────────────┘
                     ▼
          Model Comparison Report
          (architecture tradeoffs,
           feature importance, findings)
```

---

## Components

| Module | Description |
|---|---|
| `data/generator.py` | Synthetic ECU telemetry (fraud) + customer behavior (churn) data generation |
| `sql/feature_engineering.py` | DuckDB SQL feature engineering — window functions, group risk scores, composite flags |
| `fraud/detection/classifier.py` | Fraud pipeline: LR + RF + XGBoost + Isolation Forest with SMOTE |
| `churn/prediction/classifier.py` | Churn pipeline with optional autoencoder embedding augmentation |
| `churn/representation/autoencoder.py` | PyTorch tabular autoencoder — embeddings + reconstruction error anomaly score |
| `reports/model_comparison.py` | Publication-quality markdown research report with architecture tradeoff analysis |
| `api/main.py` | FastAPI dashboard — run pipelines, SQL queries, and report from browser |

---

## Setup

```bash
cd fraud-churn-research
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m uvicorn api.main:app --port 8085
```

Open **http://localhost:8085**

## Run Tests

```bash
pytest tests/ -v
```

## Run Pipelines (CLI)

```python
from data.generator import generate_fraud_dataset
from sql.feature_engineering import SQLFeatureEngineer
from fraud.detection.classifier import FraudDetectionPipeline

df = generate_fraud_dataset(n_rows=1_000_000)
eng = SQLFeatureEngineer()
df_eng = eng.engineer_fraud_features(df)
pipeline = FraudDetectionPipeline(use_smote=True)
results = pipeline.run(df_eng)
print(pipeline.summary_df())
```

---

## Research Findings Summary

- SMOTE + XGBoost: best AUC-ROC for imbalanced fraud detection (2% fraud rate)
- Autoencoder reconstruction error: effective unsupervised anomaly score (no labels needed)
- SQL composite risk scores rank top-5 in feature importance across all models
- Representation learning (16-dim AE embeddings) improves churn AUC vs. raw features
- Isolation Forest complements supervised models for zero-day anomaly detection
