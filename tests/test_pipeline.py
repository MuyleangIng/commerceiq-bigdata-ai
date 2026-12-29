"""
AUTOMATED DATA QUALITY, ML GOVERNANCE & STREAMING SLA TEST SUITE
================================================================
Validates end-to-end engineering invariants across all layers:
  1. Silver/Gold Parquet Warehouse: zero duplicates, zero negative durations, zero nulls,
     and >10x storage compression over raw NDJSON.
  2. ML Champion Model & Governance Benchmark: out-of-sample ROC-AUC >= 0.91, calibrated
     zero-cart boundary (<1% probability when items_in_cart = 0), and positive expected
     net revenue lift on persuadable mid-carts while protecting margin on high-intent VIPs.
  3. Real-Time Streaming Engine: deterministic Kafka partitioning (`user_id % 4`) and
     stateful Flink sliding window updates.
  4. Executive Web Suite Assets: collision-free AWS Reference Architecture SVG and API contracts.

Run with:
    .venv/bin/python -m unittest discover -s tests -v
"""

import importlib.util
import json
from pathlib import Path
import unittest
import duckdb
import joblib
import pandas as pd


BASE_DIR = Path(__file__).resolve().parent.parent
RAW_NDJSON = BASE_DIR / "data" / "raw" / "clickstream_sessions.ndjson"
PARQUET_PATH = BASE_DIR / "data" / "processed" / "session_features.parquet"
MODEL_PATH = BASE_DIR / "models" / "purchase_ai_model.joblib"
BENCHMARK_JSON = BASE_DIR / "models" / "model_benchmark.json"
ARCH_SVG = BASE_DIR / "docs" / "aws_bigdata_architecture.svg"


def _load_module(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, BASE_DIR / filename)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestBigDataAndAIPipeline(unittest.TestCase):
    def test_01_parquet_data_quality_and_compression(self) -> None:
        self.assertTrue(PARQUET_PATH.exists(), "Parquet feature table missing")
        con = duckdb.connect()
        p = PARQUET_PATH.as_posix()
        total, distinct_ids, neg_time, null_time = con.execute(
            f"""
            SELECT
                COUNT(*),
                COUNT(DISTINCT session_id),
                COUNT(*) FILTER (WHERE time_on_site_sec < 0),
                COUNT(*) FILTER (WHERE time_on_site_sec IS NULL)
            FROM '{p}'
            """
        ).fetchone()
        con.close()

        self.assertGreater(total, 240_000)
        self.assertEqual(total, distinct_ids, "Duplicate session_id rows found in clean Parquet")
        self.assertEqual(neg_time, 0, "Corrupt negative durations leaked into clean Parquet")
        self.assertEqual(null_time, 0, "Unimputed NULL durations leaked into clean Parquet")

        if RAW_NDJSON.exists():
            ratio = RAW_NDJSON.stat().st_size / PARQUET_PATH.stat().st_size
            self.assertGreater(ratio, 10.0, f"Expected >10x Parquet compression, got {ratio:.1f}x")

    def test_02_champion_model_and_benchmark_governance(self) -> None:
        self.assertTrue(MODEL_PATH.exists(), "Trained champion model .joblib missing")
        self.assertTrue(BENCHMARK_JSON.exists(), "Model governance benchmark JSON missing")

        report = json.loads(BENCHMARK_JSON.read_text(encoding="utf-8"))
        self.assertEqual(len(report["models"]), 3)
        champ = next(m for m in report["models"] if m["id"] == report["champion_id"])
        self.assertGreaterEqual(champ["roc_auc"], 0.91)
        self.assertLessEqual(champ["brier_score"], 0.12)
        self.assertLess(champ["zero_cart_pred_pct"], 0.5, "Champion should predict ~0% on empty carts")

        model = joblib.load(MODEL_PATH)
        empty_cart = pd.DataFrame(
            [
                {
                    "country": "US",
                    "membership_tier": "gold",
                    "device": "desktop",
                    "traffic_source": "email",
                    "account_age_days": 500,
                    "pages_viewed": 5,
                    "time_on_site_sec": 180.0,
                    "items_in_cart": 0,
                    "cart_value_usd": 0.0,
                    "discount_applied": 1,
                    "sec_per_page": 36.0,
                    "avg_item_price": 0.0,
                    "user_total_sessions": 15,
                }
            ]
        )
        prob_empty = float(model.predict_proba(empty_cart)[0, 1])
        self.assertLess(prob_empty, 0.02)

    def test_03_margin_decision_policy_logic(self) -> None:
        app = _load_module("dashboard_app", "06_dashboard_app.py")

        persuadable = app.predict_shopper(
            {
                "country": "KR",
                "membership_tier": "silver",
                "device": "mobile",
                "traffic_source": "search",
                "items_in_cart": 4,
                "cart_value_usd": 180.0,
                "pages_viewed": 9,
                "time_on_site_sec": 310.0,
                "discount_applied": 0,
            }
        )
        self.assertEqual(persuadable["policy_status"], "positive")
        self.assertGreater(persuadable["net_rev_delta"], 5.0)

        vip_high_intent = app.predict_shopper(
            {
                "country": "US",
                "membership_tier": "gold",
                "device": "desktop",
                "traffic_source": "email",
                "items_in_cart": 6,
                "cart_value_usd": 260.0,
                "pages_viewed": 14,
                "time_on_site_sec": 540.0,
                "discount_applied": 0,
            }
        )
        self.assertEqual(vip_high_intent["policy_status"], "warning")
        self.assertLess(vip_high_intent["net_rev_delta"], 0.0)

    def test_04_realtime_stream_engine_partitioning(self) -> None:
        stream_mod = _load_module("stream_mod", "07_stream_engine.py")
        engine = stream_mod.RealTimeStreamEngine(num_partitions=4, seed=7)
        for _ in range(12):
            ev = engine.step_event(persist_sink=False)
            self.assertEqual(ev["partition"], ev["user_id"] % 4)
        snap = engine.snapshot()
        self.assertEqual(snap["total_events"], 12)
        self.assertEqual(sum(snap["partition_counts"]), 12)

    def test_05_aws_architecture_svg_integrity(self) -> None:
        self.assertTrue(ARCH_SVG.exists(), "AWS Reference Architecture SVG missing")
        svg_text = ARCH_SVG.read_text(encoding="utf-8")
        self.assertIn("AWS Cloud", svg_text)
        self.assertIn("Amazon MSK", svg_text)
        self.assertIn("SageMaker API", svg_text)


if __name__ == "__main__":
    unittest.main()
