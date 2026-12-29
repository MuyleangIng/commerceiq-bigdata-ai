"""
STAGE 5: REAL-TIME EVENT STREAMING ENGINE (Kafka + Flink + Online AI Simulation)
================================================================================
In previous stages, we processed historical data in batch (`02_process_bigdata.py`).
In modern production systems (the amber "Hot Stream" path in our AWS Architecture),
events are ALSO processed continuously in milliseconds while customers are still online!

This module implements the 4 core building blocks of real-time Big Data streaming:
  1. Partitioned Event Stream (Apache Kafka / Amazon MSK pattern):
     Events are routed deterministically to partitions via `hash(user_id) % num_partitions`
     so all clicks from the same user are processed strictly in order.
  2. Stateful Sliding Window (Apache Flink + DynamoDB Online Store pattern):
     Maintains live per-session state (`pages_viewed`, `items_in_cart`, `cart_value_usd`,
     `time_on_site_sec`, `sec_per_page`) in memory as individual click events arrive.
  3. Online ML Inference & Margin Guardrail (Amazon SageMaker Endpoint pattern):
     Scores every cart update with `purchase_ai_model.joblib` in <10ms, comparing
     Expected Revenue WITHOUT a coupon vs. WITH a 10% coupon.
  4. Stream Sink (`data/stream/live_scored_events.ndjson`):
     Appends scored decisions for auditability and downstream Lakehouse ingestion.

Run standalone in terminal to watch 15 live streamed events:
    .venv/bin/python 07_stream_engine.py
"""

from collections import deque
from datetime import datetime, timezone
from pathlib import Path
import argparse
import json
import threading
import time
from typing import Any
import joblib
import numpy as np
import pandas as pd


BASE_DIR = Path(__file__).parent
MODEL_PATH = BASE_DIR / "models" / "purchase_ai_model.joblib"
USERS_CSV = BASE_DIR / "data" / "raw" / "users.csv"
STREAM_OUT = BASE_DIR / "data" / "stream" / "live_scored_events.ndjson"

FEATURE_ORDER = [
    "country",
    "membership_tier",
    "device",
    "traffic_source",
    "account_age_days",
    "pages_viewed",
    "time_on_site_sec",
    "items_in_cart",
    "cart_value_usd",
    "discount_applied",
    "sec_per_page",
    "avg_item_price",
    "user_total_sessions",
]


class RealTimeStreamEngine:
    """Thread-safe Kafka + Flink + Online ML decision simulator."""

    def __init__(self, num_partitions: int = 4, seed: int = 101) -> None:
        self.num_partitions = num_partitions
        self.rng = np.random.default_rng(seed=seed)
        self.model = joblib.load(MODEL_PATH)

        if USERS_CSV.exists():
            self.users_df = pd.read_csv(USERS_CSV)
        else:
            self.users_df = pd.DataFrame(
                {
                    "user_id": np.arange(1, 501),
                    "country": ["US", "KR", "JP", "SG", "UK"][:5] * 100,
                    "membership_tier": ["free", "silver", "gold", "free", "silver"] * 100,
                    "account_age_days": [180] * 500,
                }
            )

        self.lock = threading.Lock()
        self.running = False
        self.events_per_sec = 3.0
        self._thread: threading.Thread | None = None
        self.reset_state()

    def reset_state(self) -> None:
        with self.lock:
            self.seq_id = 0
            self.session_counter = 500_000
            # Flink keyed session state store: session_id -> dict
            self.active_sessions: dict[str, dict[str, Any]] = {}
            self.partition_counts = [0] * self.num_partitions
            self.decision_counts = {
                "approve_promo": 0,
                "hold_margin": 0,
                "nurture": 0,
                "suppress_empty": 0,
            }
            self.total_incremental_rev = 0.0
            self.total_margin_saved = 0.0
            self.recent_events: deque[dict[str, Any]] = deque(maxlen=30)
            self.latency_samples: deque[float] = deque(maxlen=80)
            self.throughput_history: deque[dict[str, Any]] = deque(maxlen=24)
            self._current_sec_bucket = int(time.time())
            self._bucket_events = 0
            self._bucket_promos = 0
            self._prewarm_inflight_sessions(24)

    def _prewarm_inflight_sessions(self, count: int = 24) -> None:
        """Seed active Flink windows at varied funnel depths (just like joining a live store stream)."""
        for _ in range(count):
            self.session_counter += 1
            row = self.users_df.iloc[int(self.rng.integers(0, len(self.users_df)))]
            pages = int(self.rng.integers(1, 11))
            items = int(self.rng.choice([0, 1, 2, 3, 4, 5, 6], p=[0.25, 0.15, 0.15, 0.15, 0.12, 0.10, 0.08]))
            cart_val = round(items * float(self.rng.uniform(28.0, 72.0)), 2) if items > 0 else 0.0
            sess = {
                "session_id": f"live_{self.session_counter}",
                "user_id": int(row["user_id"]),
                "country": str(row["country"]),
                "membership_tier": str(row["membership_tier"]),
                "account_age_days": int(row["account_age_days"]),
                "device": str(self.rng.choice(["mobile", "desktop", "tablet"], p=[0.56, 0.36, 0.08])),
                "traffic_source": str(
                    self.rng.choice(["search", "email", "direct", "ads", "social"], p=[0.30, 0.22, 0.18, 0.14, 0.16])
                ),
                "pages_viewed": pages,
                "time_on_site_sec": round(pages * float(self.rng.uniform(24.0, 46.0)), 1),
                "items_in_cart": items,
                "cart_value_usd": cart_val,
                "user_total_sessions": int(self.rng.integers(2, 34)),
                "promo_issued": False,
            }
            self.active_sessions[sess["session_id"]] = sess

    def _spawn_or_pick_session(self) -> dict[str, Any]:
        """Either advance an existing active shopper session or start a new visitor session."""
        if len(self.active_sessions) < 18 or (
            len(self.active_sessions) < 120 and self.rng.random() < 0.28
        ):
            self.session_counter += 1
            row = self.users_df.iloc[int(self.rng.integers(0, len(self.users_df)))]
            sess = {
                "session_id": f"live_{self.session_counter}",
                "user_id": int(row["user_id"]),
                "country": str(row["country"]),
                "membership_tier": str(row["membership_tier"]),
                "account_age_days": int(row["account_age_days"]),
                "device": str(self.rng.choice(["mobile", "desktop", "tablet"], p=[0.56, 0.36, 0.08])),
                "traffic_source": str(
                    self.rng.choice(["search", "email", "direct", "ads", "social"], p=[0.32, 0.18, 0.18, 0.14, 0.18])
                ),
                "pages_viewed": 0,
                "time_on_site_sec": 0.0,
                "items_in_cart": 0,
                "cart_value_usd": 0.0,
                "user_total_sessions": int(self.rng.integers(2, 34)),
                "promo_issued": False,
            }
            if len(self.active_sessions) >= 160:
                oldest_key = next(iter(self.active_sessions))
                del self.active_sessions[oldest_key]
            self.active_sessions[sess["session_id"]] = sess
            return sess

        keys = list(self.active_sessions.keys())
        chosen = keys[int(self.rng.integers(0, len(keys)))]
        return self.active_sessions[chosen]

    def step_event(self, persist_sink: bool = False) -> dict[str, Any]:
        """Generate 1 Kafka clickstream event, update Flink session window, and score with AI."""
        t0 = time.perf_counter()

        with self.lock:
            sess = self._spawn_or_pick_session()
            self.seq_id += 1
            seq = self.seq_id

            # Kafka deterministic partitioning by user_id
            partition = sess["user_id"] % self.num_partitions
            self.partition_counts[partition] += 1

            # Choose realistic next user interaction
            if sess["pages_viewed"] == 0:
                event_type = "page_view"
            else:
                event_type = str(
                    self.rng.choice(
                        ["page_view", "add_to_cart", "cart_review"],
                        p=[0.42, 0.38, 0.20],
                    )
                )

            sess["pages_viewed"] += 1
            sess["time_on_site_sec"] = round(
                sess["time_on_site_sec"] + float(self.rng.uniform(16.0, 58.0)), 1
            )

            if event_type == "add_to_cart" and sess["items_in_cart"] < 9:
                sess["items_in_cart"] += 1
                item_price = round(float(self.rng.uniform(22.0, 95.0)), 2)
                sess["cart_value_usd"] = round(sess["cart_value_usd"] + item_price, 2)

            items = sess["items_in_cart"]
            cart_val = sess["cart_value_usd"]
            sec_per_page = round(sess["time_on_site_sec"] / max(1, sess["pages_viewed"]), 2)

            base_features = {
                "country": sess["country"],
                "membership_tier": sess["membership_tier"],
                "device": sess["device"],
                "traffic_source": sess["traffic_source"],
                "account_age_days": sess["account_age_days"],
                "pages_viewed": sess["pages_viewed"],
                "time_on_site_sec": sess["time_on_site_sec"],
                "items_in_cart": items,
                "sec_per_page": sec_per_page,
                "user_total_sessions": sess["user_total_sessions"],
            }

        # Score outside lock for minimal contention
        no_promo = {
            **base_features,
            "cart_value_usd": cart_val,
            "discount_applied": 0,
            "avg_item_price": round(cart_val / items, 2) if items > 0 else 0.0,
        }
        disc_cart = round(cart_val * 0.90, 2)
        with_promo = {
            **base_features,
            "cart_value_usd": disc_cart,
            "discount_applied": 1,
            "avg_item_price": round(disc_cart / items, 2) if items > 0 else 0.0,
        }

        df_pair = pd.DataFrame([no_promo, with_promo])[FEATURE_ORDER]
        probs = self.model.predict_proba(df_pair)[:, 1]
        prob_no = float(probs[0])
        prob_yes = float(probs[1])

        exp_no = prob_no * cart_val
        exp_yes = prob_yes * disc_cart
        net_delta = exp_yes - exp_no
        lift_pp = (prob_yes - prob_no) * 100.0

        if items == 0:
            decision_code = "suppress_empty"
            decision_label = "Suppress Discount"
        elif net_delta > 3.0 and lift_pp >= 8.0:
            decision_code = "approve_promo"
            decision_label = "Approve 10% Promo"
        elif prob_no >= 0.68 and net_delta <= 3.0:
            decision_code = "hold_margin"
            decision_label = "Hold Margin (VIP)"
        else:
            decision_code = "nurture"
            decision_label = "Standard Nurture"

        latency_ms = round((time.perf_counter() - t0) * 1000, 2)
        now_ts = datetime.now(timezone.utc).strftime("%H:%M:%S.%f")[:-3]

        record = {
            "event_seq": seq,
            "timestamp": now_ts,
            "partition": partition,
            "session_id": sess["session_id"],
            "user_id": sess["user_id"],
            "country": sess["country"],
            "tier": sess["membership_tier"].capitalize(),
            "event_type": event_type,
            "pages_viewed": sess["pages_viewed"],
            "items_in_cart": items,
            "cart_value_usd": round(cart_val, 2),
            "prob_no_pct": round(prob_no * 100.0, 1),
            "prob_yes_pct": round(prob_yes * 100.0, 1),
            "net_rev_delta": round(net_delta, 2),
            "decision_code": decision_code,
            "decision_label": decision_label,
            "latency_ms": latency_ms,
        }

        with self.lock:
            self.decision_counts[decision_code] += 1
            if decision_code == "approve_promo" and not sess.get("promo_issued"):
                sess["promo_issued"] = True
                self.total_incremental_rev += max(0.0, net_delta)
            elif decision_code == "hold_margin":
                # Margin saved by NOT giving unnecessary 10% discount on high-intent order
                self.total_margin_saved += round(cart_val * 0.10 * prob_no * 0.25, 2)

            # Complete/retire session occasionally after high engagement so window rotates realistically
            if sess["pages_viewed"] >= int(self.rng.integers(9, 16)):
                self.active_sessions.pop(sess["session_id"], None)

            self.recent_events.appendleft(record)
            self.latency_samples.append(latency_ms)

            sec_now = int(time.time())
            if sec_now != self._current_sec_bucket:
                self.throughput_history.append(
                    {
                        "t": datetime.fromtimestamp(self._current_sec_bucket).strftime("%H:%M:%S"),
                        "events": self._bucket_events,
                        "promos": self._bucket_promos,
                    }
                )
                self._current_sec_bucket = sec_now
                self._bucket_events = 0
                self._bucket_promos = 0
            self._bucket_events += 1
            if decision_code == "approve_promo":
                self._bucket_promos += 1

        if persist_sink:
            STREAM_OUT.parent.mkdir(parents=True, exist_ok=True)
            with open(STREAM_OUT, "a", encoding="utf-8") as f:
                f.write(json.dumps(record) + "\n")

        return record

    def start_background(self, rate: float = 3.0) -> None:
        with self.lock:
            self.events_per_sec = max(0.5, min(rate, 25.0))
            if self.running:
                return
            self.running = True

        def _loop() -> None:
            while True:
                with self.lock:
                    if not self.running:
                        break
                    delay = 1.0 / max(0.5, self.events_per_sec)
                self.step_event(persist_sink=False)
                time.sleep(delay)

        self._thread = threading.Thread(target=_loop, daemon=True)
        self._thread.start()

    def set_control(self, action: str, rate: float | None = None) -> dict[str, Any]:
        if action == "pause":
            with self.lock:
                self.running = False
        elif action == "resume":
            self.start_background(rate=rate or self.events_per_sec)
        elif action == "rate" and rate is not None:
            with self.lock:
                self.events_per_sec = max(0.5, min(float(rate), 25.0))
        elif action == "reset":
            was_running = self.running
            curr_rate = self.events_per_sec
            self.reset_state()
            if was_running:
                self.running = True
                self.events_per_sec = curr_rate
        return self.snapshot()

    def snapshot(self) -> dict[str, Any]:
        with self.lock:
            lats = sorted(self.latency_samples)
            p95 = lats[int(0.95 * (len(lats) - 1))] if lats else 0.0
            return {
                "running": self.running,
                "target_rate": self.events_per_sec,
                "total_events": self.seq_id,
                "active_sessions": len(self.active_sessions),
                "partition_counts": list(self.partition_counts),
                "decisions": dict(self.decision_counts),
                "incremental_rev_usd": round(self.total_incremental_rev, 2),
                "margin_saved_usd": round(self.total_margin_saved, 2),
                "p95_latency_ms": round(p95, 2),
                "history": list(self.throughput_history),
                "events": list(self.recent_events)[:18],
            }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run standalone Kafka + Flink + AI stream demo.")
    parser.add_argument("--events", type=int, default=15, help="Number of events to stream")
    parser.add_argument("--delay", type=float, default=0.08, help="Seconds between events")
    args = parser.parse_args()

    if STREAM_OUT.exists():
        STREAM_OUT.unlink()

    engine = RealTimeStreamEngine()
    print(
        f"Streaming {args.events} real-time clickstream events across {engine.num_partitions} Kafka partitions...\n"
    )
    header = (
        f"{'SEQ':>4}  {'TIME (UTC)':<12}  {'PART':<4}  {'SESSION':<12}  {'MKT/TIER':<10}  "
        f"{'EVENT':<12}  {'CART':<11}  {'NO->PROMO':<13}  {'NET REV':>8}  {'DECISION':<18}  {'SLA':>6}"
    )
    print(header)
    print("-" * len(header))

    for _ in range(args.events):
        ev = engine.step_event(persist_sink=True)
        cart_str = f"{ev['items_in_cart']} (${ev['cart_value_usd']:.0f})"
        prob_str = f"{ev['prob_no_pct']:4.1f}%->{ev['prob_yes_pct']:4.1f}%"
        delta_str = f"{ev['net_rev_delta']:+6.2f}$"
        print(
            f"{ev['event_seq']:>4}  {ev['timestamp']:<12}  P-{ev['partition']:<2}  {ev['session_id']:<12}  "
            f"{ev['country']}/{ev['tier']:<7}  {ev['event_type']:<12}  {cart_str:<11}  "
            f"{prob_str:<13}  {delta_str:>8}  {ev['decision_label']:<18}  {ev['latency_ms']:>4.1f}ms"
        )
        time.sleep(args.delay)

    snap = engine.snapshot()
    print("\nStream Summary:")
    print(f"  • Partition Distribution : {snap['partition_counts']} (hashed by user_id % 4)")
    print(f"  • Active Flink Windows   : {snap['active_sessions']} keyed sessions in memory")
    print(f"  • Decisions Breakdown    : {snap['decisions']}")
    print(f"  • P95 Scoring Latency    : {snap['p95_latency_ms']} ms")
    print(f"  • Sink Saved To          : {STREAM_OUT.relative_to(BASE_DIR)}")


if __name__ == "__main__":
    main()
