# CommerceIQ — End-to-End Big Data, Real-Time Streaming & Margin-Aware AI

An open-source, runnable reference architecture demonstrating how **Modern Big Data Lakehouses, Real-Time Event Streaming, and Machine Learning Decision Engines** work together—from raw dirty event logs to live executive decision intelligence.

![AWS Big Data & Real-Time ML Reference Architecture](docs/aws_bigdata_architecture.svg)

---

## Why Big Data + AI Belong Together

Most tutorials teach Machine Learning on tiny, pre-cleaned CSV spreadsheets. In production engineering, **80% of the challenge happens before and after `model.fit()`**:

1. **Messy Multi-Source Ingestion (Bronze Layer)**: Real clickstreams arrive as high-velocity JSON logs containing network-retry duplicates, missing (`null`) browser durations, and clock-sync anomalies alongside relational customer tables.
2. **Columnar Lakehouse Storage (`Parquet` / `Apache Iceberg` vs. Legacy Hadoop `HDFS`)**: Converting row-based NDJSON (`49.92 MB`) into ZSTD-compressed columnar **Apache Parquet (`3.31 MB`)** shrinks storage by **15.1×** and accelerates analytical SQL queries by **15.8×** (`37.8 ms` → `2.4 ms`). In modern AWS cloud architectures, **Amazon S3 + Parquet/Iceberg** replaces legacy Hadoop HDFS by decoupling storage from compute.
3. **Dual-Path Compute (Hot Stream vs. Batch ETL)**:
   - **Hot Path (`<25ms` SLA — Apache Kafka + Apache Flink)**: Events are partitioned deterministically (`user_id % 4`) so each shopper's clicks stay strictly ordered while stateful sliding windows update basket velocity in memory.
   - **Batch / Lakehouse Path (Apache Spark / DuckDB / Athena)**: Deduplicates historical logs via SQL window functions, imputes missing values, joins customer profiles, and curates clean feature tables for BI and ML retraining.
4. **Margin-Aware AI Decisioning (Expected Net Revenue, Not Just Raw Accuracy)**:
   - Blanket 10% discount coupons erode profit margin when given to VIP customers who were already going to buy at full price.
   - Our online scoring engine compares **Expected Net Revenue** ($\text{Probability} \times \text{Net Order Value}$) *with* vs. *without* a promotion—approving a 10% offer on persuadable carts (`+$22.12` net expected revenue lift) while holding full price on high-intent VIP carts (saving `$19.06` in unnecessary margin loss).

---

## Multi-Model Governance Benchmark (49,528 Holdout Sessions)

| Model Architecture | Role | ROC-AUC | Accuracy | Brier Calibration Error ↓ | Empty-Cart Leakage | Artifact Size |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Gradient Boosted Trees (`HistGBDT`)** | **Champion** | **0.9240** | **84.54%** | **0.1015** | **0.00%** | **487 KB** |
| **Random Forest (`75` Trees)** | Challenger | 0.9227 | 84.36% | 0.1024 | 0.00% | 39.0 MB (`80×` larger) |
| **Logistic Regression (`L2` Linear)** | Baseline | 0.9216 | 84.31% | 0.1041 | 1.68% | 4.7 KB |

---

## Quick Start (Run Locally in 30 Seconds)

```bash
# 1. Create a Python 3.11+ virtual environment and install dependencies
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

# 2. Build the 255k-row pipeline, run the 3-model ML benchmark & automated test suite,
#    and launch the CommerceIQ Web Suite at http://127.0.0.1:8050:
.venv/bin/python run_pipeline.py --serve
```

Or run individual stages step by step:

```bash
.venv/bin/python 01_collect_data.py               # Stage 1: Collect/generate 10k users + 255k messy NDJSON logs
.venv/bin/python 02_process_bigdata.py            # Stage 2: DuckDB SQL cleaning, feature engineering & Parquet benchmark
.venv/bin/python 03_train_ai_model.py             # Stage 3: Train Gradient Boosted purchase predictor
.venv/bin/python 07_stream_engine.py --events 20  # Stage 5: Live 4-partition Kafka + Flink + AI terminal stream
.venv/bin/python 08_benchmark_models.py           # Stage 6: Out-of-sample ROC, calibration & governance benchmark
.venv/bin/python run_pipeline.py --test-only      # Run automated QA, margin guardrail & streaming SLA unit tests
```

---

## Repository Modules & AWS Cloud Mapping

| Module | Local Role | Enterprise AWS Equivalent |
| :--- | :--- | :--- |
| `01_collect_data.py` | Raw multi-source CSV + NDJSON event generation | Web/Mobile SDKs → **Amazon API Gateway** & **AWS DMS** |
| `02_process_bigdata.py` | Deduplication, null imputation, joins & ZSTD Parquet | **Amazon EMR (Apache Spark)** + **Amazon S3 (Parquet / Iceberg)** |
| `03_train_ai_model.py` | Gradient Boosted ML training & holdout evaluation | **Amazon SageMaker Training & Model Registry** |
| `04_real_api_collector_example.py` | Live public JSON API ingestion (Open-Meteo) | Scheduled API Ingestion (**AWS Lambda / EventBridge**) |
| `05_use_saved_model.py` | Standalone `.joblib` model loading & single-row scoring | Microservice Model Loader |
| `06_dashboard_app.py` | **CommerceIQ** 6-tab Executive BI, Simulator & SQL Suite | **Amazon QuickSight** + **Amazon Athena / Redshift** |
| `07_stream_engine.py` | Partitioned stream (`user_id % 4`) + sliding session windows | **Amazon MSK (Apache Kafka)** + **Managed Apache Flink** + **DynamoDB** |
| `08_benchmark_models.py` | Multi-model ROC-AUC, Brier calibration & leakage audit | **SageMaker Experiments & Model Monitor** |
| `docs/aws_bigdata_architecture.svg` | Collision-verified AWS Reference Architecture blueprint | AWS Well-Architected Analytics & ML Blueprint |
| `tests/test_pipeline.py` | Automated data quality, margin logic & SLA verification | CI/CD Data & ML Quality Gates |
