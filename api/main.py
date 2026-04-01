"""
Fraud & Churn Research Platform — FastAPI Interface.
"""
import json
import logging
import os
from contextlib import asynccontextmanager
from typing import Optional

import numpy as np
import pandas as pd
from fastapi import FastAPI, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

_fraud_results = []
_churn_results = []
_ae_result = None
_fraud_df = None
_churn_df = None
_sql_engineer = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _fraud_df, _churn_df, _sql_engineer
    logger.info("Loading data and SQL engine...")
    from data.generator import generate_fraud_dataset, generate_churn_dataset
    from sql.feature_engineering import SQLFeatureEngineer

    _fraud_df = generate_fraud_dataset(n_rows=100_000, seed=42)
    _churn_df = generate_churn_dataset(n_rows=50_000, seed=42)
    _sql_engineer = SQLFeatureEngineer()
    _sql_engineer.engineer_fraud_features(_fraud_df)
    _sql_engineer.engineer_churn_features(_churn_df)
    logger.info("Platform ready")
    yield


app = FastAPI(title="Fraud & Churn Research Platform", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


def wrap(title, body):
    return f"""<!DOCTYPE html><html><head><meta charset=UTF-8><title>{title}</title>
<style>body{{background:#0f1117;color:#e2e8f0;font-family:system-ui;padding:28px;max-width:1000px;margin:0 auto}}
h1{{font-size:20px;font-weight:700;color:#f6e05e}}h2{{color:#68d391;margin:24px 0 12px;font-size:16px}}
label{{display:block;font-size:11px;color:#718096;margin-bottom:5px;text-transform:uppercase;font-weight:700}}
textarea,input,select{{width:100%;background:#1a1f2e;border:1px solid #2d3748;border-radius:6px;padding:9px;color:#e2e8f0;font-size:13px;margin-bottom:12px;box-sizing:border-box}}
button{{background:#68d391;color:#1a1f2e;border:none;padding:10px 24px;border-radius:6px;font-weight:700;cursor:pointer;font-size:13px;margin-right:8px}}
pre{{background:#1a1f2e;border:1px solid #2d3748;border-radius:6px;padding:16px;white-space:pre-wrap;font-size:13px;line-height:1.7;overflow-x:auto}}
table{{width:100%;border-collapse:collapse;font-size:13px}}th{{padding:10px;text-align:left;color:#718096;border-bottom:1px solid #2d3748}}
td{{padding:9px 10px;border-bottom:1px solid #141822}}
a{{color:#63b3ed}}.badge{{background:#2d1b4e;color:#b794f4;padding:2px 8px;border-radius:10px;font-size:11px;margin:0 3px}}
hr{{border:none;border-top:1px solid #2d3748;margin:24px 0}}.info{{background:#1a2a3a;border:1px solid #2d5a8a;color:#90cdf4;padding:10px;border-radius:6px;font-size:13px;margin-bottom:12px}}</style></head>
<body>{body}</body></html>"""


@app.get("/", response_class=HTMLResponse)
async def dashboard():
    body = """
<h1>Fraud Detection & Churn Prediction — ML Research Platform</h1>
<p style="color:#718096;font-size:13px;margin-bottom:20px">
PySpark · XGBoost · Scikit-learn · PyTorch Autoencoders · DuckDB SQL · Representation Learning
</p>
<div style="margin-bottom:20px">
<span class="badge">1M+ rows</span><span class="badge">SMOTE</span><span class="badge">Isolation Forest</span>
<span class="badge">Autoencoder Embeddings</span><span class="badge">SQL Feature Engineering</span><span class="badge">87%+ AUC</span>
</div>
<hr>
<h2>Run Fraud Detection Pipeline</h2>
<div class="info">Trains Logistic Regression, Random Forest, XGBoost + Isolation Forest on ECU telemetry. ~30 seconds.</div>
<form action="/ui/fraud" method="post">
<div style="display:flex;gap:16px;flex-wrap:wrap">
<div><label>Sample Size</label><input type="number" name="sample_size" value="50000" min="10000" max="200000" style="width:120px"></div>
<div><label>Use SMOTE</label><select name="use_smote" style="width:100px"><option value="1">Yes</option><option value="0">No</option></select></div>
</div>
<button type="submit">Run Fraud Detection</button>
</form>
<hr>
<h2>Run Churn Prediction Pipeline</h2>
<div class="info">Trains 3 models + XGBoost with autoencoder embeddings. ~30 seconds.</div>
<form action="/ui/churn" method="post">
<div style="display:flex;gap:16px;flex-wrap:wrap">
<div><label>Sample Size</label><input type="number" name="sample_size" value="30000" min="5000" max="100000" style="width:120px"></div>
<div><label>AE Latent Dim</label><input type="number" name="latent_dim" value="16" min="8" max="64" style="width:100px"></div>
<div><label>AE Epochs</label><input type="number" name="ae_epochs" value="15" min="5" max="50" style="width:100px"></div>
</div>
<button type="submit">Run Churn Prediction</button>
</form>
<hr>
<h2>SQL Feature Analysis</h2>
<form action="/ui/sql" method="post">
<label>Query</label>
<select name="query_name" style="width:auto;margin-bottom:12px">
<option value="fraud_by_ecu">Fraud rate by ECU</option>
<option value="fraud_by_protocol">Fraud rate by protocol</option>
<option value="churn_by_contract">Churn rate by contract type</option>
<option value="churn_by_segment">Churn rate by customer segment</option>
<option value="hourly_fraud">Hourly fraud patterns</option>
</select>
<button type="submit">Run SQL Query</button>
</form>
<hr>
<h2>Generate Research Report</h2>
<form action="/ui/report" method="post">
<button type="submit">Generate Model Comparison Report</button>
</form>
<hr>
<p style="color:#718096;font-size:12px"><a href="/docs">/docs</a> · <a href="/health">/health</a></p>
"""
    return wrap("Fraud & Churn Research Platform", body)


@app.get("/health")
async def health():
    return {
        "status": "healthy",
        "fraud_rows": len(_fraud_df) if _fraud_df is not None else 0,
        "churn_rows": len(_churn_df) if _churn_df is not None else 0,
        "sql_ready": _sql_engineer is not None,
    }


@app.post("/ui/fraud", response_class=HTMLResponse)
async def ui_fraud(sample_size: int = Form(50000), use_smote: int = Form(1)):
    from fraud.detection.classifier import FraudDetectionPipeline
    global _fraud_results
    try:
        pipeline = FraudDetectionPipeline(use_smote=bool(use_smote))
        from sql.feature_engineering import SQLFeatureEngineer
        eng = SQLFeatureEngineer()
        df_eng = eng.engineer_fraud_features(_fraud_df)
        results = pipeline.run(df_eng, sample_size=sample_size)
        _fraud_results = [r.__dict__ for r in results]
        summary = pipeline.summary_df()
        rows = "".join(
            f"<tr><td><b>{r['Model']}</b></td><td style='color:#68d391'>{r['AUC-ROC']:.4f}</td>"
            f"<td>{r['PR-AUC']:.4f}</td><td>{r['F1']:.4f}</td>"
            f"<td>{r['Precision']:.4f}</td><td>{r['Recall']:.4f}</td><td>{r['Train Time (s)']:.1f}s</td></tr>"
            for _, r in summary.iterrows()
        )
        table = f"<table><tr><th>Model</th><th>AUC-ROC</th><th>PR-AUC</th><th>F1</th><th>Precision</th><th>Recall</th><th>Time</th></tr>{rows}</table>"
        best = results[0] if results else None
        best_info = f"<p style='margin-top:14px;color:#f6e05e'>Best model: <b>{best.model_name}</b> — AUC-ROC: <b>{best.auc_roc:.4f}</b></p>" if best else ""
        body = f"<a href='/'>← Back</a><h2>Fraud Detection Results</h2><p style='color:#718096;font-size:13px;margin-bottom:14px'>Sample: {sample_size:,} | SMOTE: {'Yes' if use_smote else 'No'}</p>{table}{best_info}"
        return wrap("Fraud Results", body)
    except Exception as e:
        return wrap("Error", f"<a href='/'>← Back</a><h2>Error</h2><pre>{str(e)}</pre>")


@app.post("/ui/churn", response_class=HTMLResponse)
async def ui_churn(sample_size: int = Form(30000), latent_dim: int = Form(16), ae_epochs: int = Form(15)):
    from churn.prediction.classifier import ChurnPredictionPipeline
    from churn.representation.autoencoder import RepresentationLearner
    from sklearn.preprocessing import StandardScaler
    global _churn_results, _ae_result
    try:
        from sql.feature_engineering import SQLFeatureEngineer
        eng = SQLFeatureEngineer()
        df_eng = eng.engineer_churn_features(_churn_df)
        df_sample = df_eng.sample(min(sample_size, len(df_eng)), random_state=42)

        exclude = {"customer_id", "churned"}
        feat_cols = [c for c in df_sample.columns if c not in exclude]
        X = df_sample[feat_cols].fillna(0).astype(float).values
        scaler = StandardScaler()
        X_sc = scaler.fit_transform(X)

        learner = RepresentationLearner(latent_dim=latent_dim)
        ae_result = learner.fit(X_sc, n_epochs=ae_epochs)
        _ae_result = {**ae_result.__dict__, "input_dim": X.shape[1]}
        embeddings = learner.get_embeddings(X_sc)

        pipeline = ChurnPredictionPipeline()
        results = pipeline.run(df_sample, sample_size=sample_size, embeddings=embeddings)
        _churn_results = [r.__dict__ for r in results]
        summary = pipeline.summary_df()

        rows = "".join(
            f"<tr><td><b>{r['Model']}</b></td><td style='color:#68d391'>{r['AUC-ROC']:.4f}</td>"
            f"<td>{r['PR-AUC']:.4f}</td><td>{r['F1']:.4f}</td>"
            f"<td>{'✓' if r['Uses Embeddings'] else '—'}</td><td>{r['Train Time (s)']:.1f}s</td></tr>"
            for _, r in summary.iterrows()
        )
        table = f"<table><tr><th>Model</th><th>AUC-ROC</th><th>PR-AUC</th><th>F1</th><th>Embeddings</th><th>Time</th></tr>{rows}</table>"
        ae_info = f"<pre style='margin-top:14px'>Autoencoder: input={X.shape[1]} → latent={latent_dim}\nFinal train loss: {ae_result.final_train_loss:.5f} | val loss: {ae_result.final_val_loss:.5f}</pre>"
        body = f"<a href='/'>← Back</a><h2>Churn Prediction Results</h2>{table}{ae_info}"
        return wrap("Churn Results", body)
    except Exception as e:
        import traceback
        return wrap("Error", f"<a href='/'>← Back</a><h2>Error</h2><pre>{traceback.format_exc()}</pre>")


@app.post("/ui/sql", response_class=HTMLResponse)
async def ui_sql(query_name: str = Form(...)):
    from sql.feature_engineering import SQLFeatureEngineer, FRAUD_SQL_FEATURES, CHURN_SQL_FEATURES
    try:
        eng = SQLFeatureEngineer()
        if "fraud" in query_name:
            eng.engineer_fraud_features(_fraud_df)
        else:
            eng.engineer_churn_features(_churn_df)
        query = eng.SAVED_QUERIES.get(query_name)
        if not query:
            return wrap("Error", f"<a href='/'>← Back</a><pre>Unknown query: {query_name}</pre>")
        result = eng.run_query(query)
        rows = "".join(f"<tr>{''.join(f'<td>{v}</td>' for v in row)}</tr>" for row in result.values.tolist())
        headers = "".join(f"<th>{c}</th>" for c in result.columns)
        table = f"<table><tr>{headers}</tr>{rows}</table>"
        body = f"<a href='/'>← Back</a><h2>SQL: {query_name}</h2><pre style='font-size:11px;margin-bottom:14px'>{query.strip()}</pre>{table}"
        return wrap("SQL Result", body)
    except Exception as e:
        return wrap("Error", f"<a href='/'>← Back</a><pre>{str(e)}</pre>")


@app.post("/ui/report", response_class=HTMLResponse)
async def ui_report():
    from reports.model_comparison import generate_comparison_report
    report = generate_comparison_report(
        fraud_results=_fraud_results,
        churn_results=_churn_results,
        autoencoder_result=_ae_result,
    )
    html_report = report.replace("\n", "<br>").replace("# ", "<h2>").replace("## ", "<h3>").replace("### ", "<h4>")
    body = f"<a href='/'>← Back</a><h2>Model Comparison Report</h2><pre style='font-size:12px;line-height:1.8'>{report}</pre>"
    return wrap("Research Report", body)
