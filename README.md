# CommerceIQ — End-to-End Big Data, Real-Time Streaming & Margin-Aware AI

[![Big Data & ML Governance CI](https://github.com/MuyleangIng/commerceiq-bigdata-ai/actions/workflows/ci.yml/badge.svg)](https://github.com/MuyleangIng/commerceiq-bigdata-ai/actions/workflows/ci.yml)
![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-1d4ed8)
![DuckDB + Parquet](https://img.shields.io/badge/Lakehouse-DuckDB%20%2B%20Parquet-047857)
![Kafka + Flink Pattern](https://img.shields.io/badge/Streaming-Kafka%20%2B%20Flink%20(%3C25ms)-d97706)
![ROC-AUC 0.9240](https://img.shields.io/badge/HistGBDT%20ROC--AUC-0.9240-0d9488)
[![License: MIT](https://img.shields.io/badge/License-MIT-334155.svg)](LICENSE)

An open-source, runnable reference architecture demonstrating how **Modern Big Data Lakehouses, Real-Time Event Streaming, and Machine Learning Decision Engines** work together—from raw dirty event logs to live executive revenue & margin intelligence.

![Figure 1 — AWS Big Data & Real-Time ML Reference Architecture](docs/aws_bigdata_architecture.svg)

---

## 1. Medallion Data Lakehouse & Columnar Parquet Benchmark

Most AI tutorials start with a tiny, pre-cleaned CSV file. In real systems, **80% of the engineering happens before and after `model.fit()`**:

- **Messy Multi-Source Ingestion (Bronze Layer)**: Real clickstreams arrive as high-velocity JSON logs containing network-retry duplicates (`5,000`), missing (`null`) browser durations (`7,678`), and negative clock-sync anomalies (`2,412`) alongside relational customer tables (`10,000` profiles).
- **Columnar Storage (`Parquet` / `Apache Iceberg` vs. Legacy Hadoop `HDFS`)**: Cleaning `255,000` raw NDJSON events (`49.92 MB`) with DuckDB SQL into ZSTD-compressed **Apache Parquet (`3.31 MB`)** cuts storage & cloud scan costs by **15.1× (`93.4%`)** and accelerates analytical SQL aggregations by **15.8×** (`37.8 ms` → `2.4 ms`).
- **Dual-Path Compute (Hot Stream vs. Batch ETL)**:
  - **Hot Path (`<25ms` SLA — Apache Kafka + Apache Flink)**: Events route deterministically to partitions (`user_id % 4`) while stateful sliding windows update basket velocity in memory.
  - **Batch Lakehouse Path (Apache Spark / DuckDB / Athena)**: Deduplicates historical logs via SQL window functions, imputes missing values, joins customer profiles, and curates Gold feature tables.

![Figure 2 — Big Data Medallion Lakehouse & Columnar Parquet Benchmark](docs/figures/fig2_bigdata_lakehouse_benchmark.svg)

---

## 2. Multi-Model ML Governance & Margin-Aware Promotion Economics

Blanket `10%` discount coupons erode gross margin when issued to high-intent VIP shoppers who were already going to buy at full price. Instead of optimizing raw coupon volume, CommerceIQ optimizes **Expected Session Revenue** ($\text{Probability} \times \text{Net Order Value}$):

- **Persuadable Mid-Cart (`$180`, 4 Items)** → **Approve 10% Promo** (`52.8%` → `72.4%` buy probability, **`+$22.12`** net expected revenue gain).
- **High-Intent VIP Cart (`$260`, 6 Items)** → **Hold Full Price** (prevents **`-$19.06`** in unnecessary margin loss).

![Figure 3 — Multi-Model ML Governance Audit & Margin-Aware Promotion Economics](docs/figures/fig3_ai_margin_and_governance.svg)

| Model Architecture | Role | ROC-AUC | Accuracy | Brier Calibration Error ↓ | Empty-Cart Leakage | Artifact Size |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Gradient Boosted Trees (`HistGBDT`)** | **Champion** | **0.9240** | **84.54%** | **0.1015** | **0.00%** | **487 KB** |
| **Random Forest (`75` Trees)** | Challenger | 0.9227 | 84.36% | 0.1024 | 0.00% | 39.0 MB (`80×` larger) |
| **Logistic Regression (`L2` Linear)** | Baseline | 0.9216 | 84.31% | 0.1041 | 1.68% | 4.7 KB |

---

## 3. Quick Start (Run Locally in 30 Seconds)

```bash
# 1. Create a Python 3.11+ virtual environment and install dependencies
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

# 2. Build the 255k-row pipeline, run the 3-model ML benchmark & automated test suite,
#    and launch the 6-tab CommerceIQ Web Suite at http://127.0.0.1:8050:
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

## 4. Repository Modules & AWS Cloud Mapping

| Module | Local Role | Enterprise AWS Equivalent |
| :--- | :--- | :--- |
| `01_collect_data.py` | Raw multi-source CSV + NDJSON event generation | Web/Mobile SDKs → **Amazon API Gateway** & **AWS DMS** |
| `02_process_bigdata.py` | Deduplication, null imputation, joins & ZSTD Parquet | **Amazon EMR (Apache Spark)** + **Amazon S3 (Parquet / Iceberg)** |
| `03_train_ai_model.py` | Gradient Boosted ML training & holdout evaluation | **Amazon SageMaker Training & Model Registry** |
| `04_real_api_collector_example.py` | Live public JSON API ingestion (Open-Meteo) | Scheduled API Ingestion (**AWS Lambda / EventBridge**) |
| `05_use_saved_model.py` | Standalone `.joblib` model loading & single-row scoring | Microservice Model Loader |
| `06_dashboard_app.py` | **CommerceIQ** 6-tab Executive BI, Stream, Simulator & SQL Suite | **Amazon QuickSight** + **Amazon Athena / Redshift** |
| `07_stream_engine.py` | Partitioned stream (`user_id % 4`) + sliding session windows | **Amazon MSK (Apache Kafka)** + **Managed Apache Flink** + **DynamoDB** |
| `08_benchmark_models.py` | Multi-model ROC-AUC, Brier calibration & leakage audit | **SageMaker Experiments & Model Monitor** |
| `docs/aws_bigdata_architecture.svg` | Collision-verified AWS Reference Architecture blueprint | AWS Well-Architected Analytics & ML Blueprint |
| `tests/test_pipeline.py` | Automated data quality, margin logic & SLA verification | CI/CD Data & ML Quality Gates (`.github/workflows/ci.yml`) |

---

## License

Released under the [MIT License](LICENSE).
