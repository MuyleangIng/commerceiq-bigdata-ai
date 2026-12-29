"""
STAGE 4: EXECUTIVE ANALYTICS & CONVERSION INTELLIGENCE SUITE
============================================================
Serves an enterprise-grade web application backed by DuckDB (247,638 Parquet rows)
and the trained Gradient Boosted model (`models/purchase_ai_model.joblib`).

Endpoints:
  - GET  /              -> Executive Analytics & Conversion Intelligence UI
  - GET  /api/overview  -> Live KPIs, revenue metrics, channel/tier/market breakdowns
  - POST /api/predict   -> Conversion probability & expected net revenue margin analysis
  - POST /api/sql       -> Read-only SQL workbench over the `sessions` Parquet table

Run with:
    .venv/bin/python 06_dashboard_app.py
"""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import importlib.util
import json
from pathlib import Path
import time
from typing import Any
import duckdb
import joblib
import pandas as pd


BASE_DIR = Path(__file__).parent
_stream_spec = importlib.util.spec_from_file_location("stream_engine", BASE_DIR / "07_stream_engine.py")
_stream_mod = importlib.util.module_from_spec(_stream_spec)
assert _stream_spec is not None and _stream_spec.loader is not None
_stream_spec.loader.exec_module(_stream_mod)
STREAM_ENGINE = _stream_mod.RealTimeStreamEngine()
for _ in range(18):
    STREAM_ENGINE.step_event(persist_sink=False)
RAW_SESSIONS = BASE_DIR / "data" / "raw" / "clickstream_sessions.ndjson"
PARQUET_PATH = BASE_DIR / "data" / "processed" / "session_features.parquet"
MODEL_PATH = BASE_DIR / "models" / "purchase_ai_model.joblib"
BENCHMARK_PATH = BASE_DIR / "models" / "model_benchmark.json"
HOST = "127.0.0.1"
PORT = 8050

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

AI_MODEL = joblib.load(MODEL_PATH)


def get_bigdata_overview() -> dict[str, Any]:
    """Query live executive metrics across all 247k+ verified Parquet sessions."""
    t0 = time.perf_counter()
    con = duckdb.connect()
    p = PARQUET_PATH.as_posix()

    kpis = con.execute(
        f"""
        SELECT
            COUNT(*) AS clean_rows,
            COUNT(DISTINCT user_id) AS unique_users,
            ROUND(100.0 * AVG(purchased), 2) AS conversion_pct,
            ROUND(SUM(CASE WHEN purchased = 1 THEN cart_value_usd ELSE 0 END), 0) AS total_revenue_usd,
            ROUND(AVG(CASE WHEN purchased = 1 THEN cart_value_usd END), 2) AS avg_order_value_usd,
            ROUND(AVG(time_on_site_sec), 0) AS avg_time_sec,
            SUM(purchased) AS total_orders
        FROM '{p}'
        """
    ).fetchone()

    by_tier = con.execute(
        f"""
        SELECT
            UPPER(SUBSTR(membership_tier, 1, 1)) || SUBSTR(membership_tier, 2) AS label,
            COUNT(*) AS sessions,
            SUM(purchased) AS orders,
            ROUND(100.0 * AVG(purchased), 2) AS conversion_pct,
            ROUND(SUM(CASE WHEN purchased = 1 THEN cart_value_usd ELSE 0 END), 0) AS revenue_usd
        FROM '{p}'
        GROUP BY membership_tier
        ORDER BY conversion_pct DESC
        """
    ).fetchdf().to_dict(orient="records")

    by_source = con.execute(
        f"""
        SELECT
            CASE traffic_source
                WHEN 'email' THEN 'Email Lifecycle'
                WHEN 'direct' THEN 'Direct Traffic'
                WHEN 'search' THEN 'Organic Search'
                WHEN 'ads' THEN 'Paid Acquisition'
                WHEN 'social' THEN 'Social Channels'
                ELSE traffic_source
            END AS label,
            COUNT(*) AS sessions,
            SUM(purchased) AS orders,
            ROUND(100.0 * AVG(purchased), 2) AS conversion_pct,
            ROUND(SUM(CASE WHEN purchased = 1 THEN cart_value_usd ELSE 0 END), 0) AS revenue_usd
        FROM '{p}'
        GROUP BY traffic_source
        ORDER BY conversion_pct DESC
        """
    ).fetchdf().to_dict(orient="records")

    by_cart = con.execute(
        f"""
        SELECT
            CAST(items_in_cart AS INTEGER) AS items,
            COUNT(*) AS sessions,
            ROUND(100.0 * AVG(purchased), 2) AS conversion_pct
        FROM '{p}'
        GROUP BY items_in_cart
        ORDER BY items_in_cart ASC
        """
    ).fetchdf().to_dict(orient="records")

    by_country = con.execute(
        f"""
        SELECT
            country,
            COUNT(*) AS sessions,
            COUNT(DISTINCT user_id) AS customers,
            SUM(purchased) AS orders,
            ROUND(100.0 * AVG(purchased), 2) AS conversion_pct,
            ROUND(AVG(CASE WHEN purchased = 1 THEN cart_value_usd END), 2) AS aov_usd,
            ROUND(SUM(CASE WHEN purchased = 1 THEN cart_value_usd ELSE 0 END), 0) AS revenue_usd
        FROM '{p}'
        GROUP BY country
        ORDER BY revenue_usd DESC
        """
    ).fetchdf().to_dict(orient="records")

    by_device = con.execute(
        f"""
        SELECT
            UPPER(SUBSTR(device, 1, 1)) || SUBSTR(device, 2) AS label,
            COUNT(*) AS sessions,
            ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 1) AS share_pct,
            ROUND(100.0 * AVG(purchased), 2) AS conversion_pct
        FROM '{p}'
        GROUP BY device
        ORDER BY sessions DESC
        """
    ).fetchdf().to_dict(orient="records")

    con.close()
    query_ms = round((time.perf_counter() - t0) * 1000, 1)

    raw_mb = round(RAW_SESSIONS.stat().st_size / (1024 * 1024), 2) if RAW_SESSIONS.exists() else 49.92
    parquet_mb = round(PARQUET_PATH.stat().st_size / (1024 * 1024), 2)

    return {
        "kpis": {
            "clean_rows": int(kpis[0]),
            "unique_users": int(kpis[1]),
            "conversion_pct": float(kpis[2]),
            "total_revenue_usd": float(kpis[3]),
            "avg_order_value_usd": float(kpis[4]),
            "avg_time_sec": int(kpis[5]),
            "total_orders": int(kpis[6]),
            "raw_mb": raw_mb,
            "parquet_mb": parquet_mb,
            "compression_ratio": round(raw_mb / max(parquet_mb, 0.01), 1),
            "query_ms": query_ms,
        },
        "by_tier": by_tier,
        "by_source": by_source,
        "by_cart": by_cart,
        "by_country": by_country,
        "by_device": by_device,
    }


def predict_shopper(payload: dict[str, Any]) -> dict[str, Any]:
    """Evaluate conversion probability and expected net revenue with vs. without a 10% promotion."""
    t0 = time.perf_counter()
    pages_viewed = max(1, int(payload.get("pages_viewed", 8)))
    time_on_site_sec = max(5.0, float(payload.get("time_on_site_sec", 280.0)))
    items_in_cart = max(0, int(payload.get("items_in_cart", 4)))
    cart_value_usd = 0.0 if items_in_cart == 0 else max(10.0, float(payload.get("cart_value_usd", 180.0)))
    discount_applied = 1 if int(payload.get("discount_applied", 0)) == 1 else 0

    base = {
        "country": str(payload.get("country", "KR")),
        "membership_tier": str(payload.get("membership_tier", "silver")),
        "device": str(payload.get("device", "mobile")),
        "traffic_source": str(payload.get("traffic_source", "search")),
        "account_age_days": max(1, int(payload.get("account_age_days", 320))),
        "pages_viewed": pages_viewed,
        "time_on_site_sec": time_on_site_sec,
        "items_in_cart": items_in_cart,
        "sec_per_page": round(time_on_site_sec / pages_viewed, 2),
        "user_total_sessions": max(1, int(payload.get("user_total_sessions", 14))),
    }

    no_promo = {
        **base,
        "cart_value_usd": round(cart_value_usd, 2),
        "discount_applied": 0,
        "avg_item_price": round(cart_value_usd / items_in_cart, 2) if items_in_cart > 0 else 0.0,
    }
    discounted_cart = round(cart_value_usd * 0.90, 2)
    with_promo = {
        **base,
        "cart_value_usd": discounted_cart,
        "discount_applied": 1,
        "avg_item_price": round(discounted_cart / items_in_cart, 2) if items_in_cart > 0 else 0.0,
    }

    df_pair = pd.DataFrame([no_promo, with_promo])[FEATURE_ORDER]
    probs = AI_MODEL.predict_proba(df_pair)[:, 1]
    prob_no = float(probs[0])
    prob_yes = float(probs[1])

    exp_rev_no = prob_no * cart_value_usd
    exp_rev_yes = prob_yes * discounted_cart
    net_rev_delta = exp_rev_yes - exp_rev_no

    selected_prob = (prob_yes if discount_applied == 1 else prob_no) * 100.0
    lift_pp = (prob_yes - prob_no) * 100.0

    if items_in_cart == 0:
        policy_title = "No Active Basket — Suppress Discount"
        policy_detail = "Session has zero items in cart. Surface relevant product recommendations rather than issuing promotional margin."
        policy_status = "neutral"
    elif net_rev_delta > 3.0 and lift_pp >= 8.0:
        policy_title = "Approve 10% Targeted Promotion"
        policy_detail = (
            f"Promotion lifts conversion by +{lift_pp:.1f} percentage points and increases expected session revenue "
            f"by +${net_rev_delta:.2f} (${exp_rev_no:.2f} -> ${exp_rev_yes:.2f})."
        )
        policy_status = "positive"
    elif prob_no >= 0.70 and net_rev_delta <= 3.0:
        policy_title = "Hold Promotion — Protect Gross Margin"
        policy_detail = (
            f"Baseline purchase likelihood is already high ({prob_no * 100:.1f}%). Issuing a 10% discount would "
            f"change expected revenue by ${net_rev_delta:+.2f}; preserve full price."
        )
        policy_status = "warning"
    else:
        policy_title = "Standard Nurture — Defer Promotion"
        policy_detail = (
            f"Expected revenue gain from discounting is modest (${net_rev_delta:+.2f}). Use low-cost cart reminder "
            f"messaging before offering margin concessions."
        )
        policy_status = "neutral"

    infer_ms = round((time.perf_counter() - t0) * 1000, 2)
    return {
        "selected_prob": round(selected_prob, 1),
        "prob_no_coupon": round(prob_no * 100.0, 1),
        "prob_with_coupon": round(prob_yes * 100.0, 1),
        "coupon_lift": round(lift_pp, 1),
        "exp_rev_no": round(exp_rev_no, 2),
        "exp_rev_yes": round(exp_rev_yes, 2),
        "net_rev_delta": round(net_rev_delta, 2),
        "policy_title": policy_title,
        "policy_detail": policy_detail,
        "policy_status": policy_status,
        "engineered": {
            "sec_per_page": base["sec_per_page"],
            "avg_item_price": with_promo["avg_item_price"] if discount_applied else no_promo["avg_item_price"],
        },
        "infer_ms": infer_ms,
    }


def run_readonly_sql(sql_query: str) -> dict[str, Any]:
    """Execute a read-only analytical query over the Parquet `sessions` view."""
    cleaned = sql_query.strip().rstrip(";")
    first_word = cleaned.split()[0].upper() if cleaned.split() else ""
    if first_word not in ("SELECT", "WITH", "DESCRIBE", "SUMMARIZE"):
        raise ValueError("Only read-only SELECT, WITH, DESCRIBE, or SUMMARIZE statements are permitted.")

    t0 = time.perf_counter()
    con = duckdb.connect()
    con.execute(f"CREATE VIEW sessions AS SELECT * FROM '{PARQUET_PATH.as_posix()}'")
    df = con.execute(f"SELECT * FROM ({cleaned}) LIMIT 50").fetchdf()
    con.close()
    elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
    return {
        "columns": list(df.columns),
        "rows": df.astype(object).where(pd.notnull(df), None).values.tolist(),
        "row_count": len(df),
        "elapsed_ms": elapsed_ms,
    }


DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>CommerceIQ — Conversion & Revenue Intelligence</title>
<style>
  :root {
    --canvas: #f8fafc;
    --surface: #ffffff;
    --surface-subtle: #f1f5f9;
    --border: #e2e8f0;
    --border-strong: #cbd5e1;
    --ink: #0f172a;
    --ink-secondary: #475569;
    --ink-muted: #64748b;
    --brand: #1d4ed8;
    --brand-soft: #eff6ff;
    --brand-border: #bfdbfe;
    --emerald: #047857;
    --emerald-bg: #ecfdf5;
    --emerald-border: #a7f3d0;
    --amber: #b45309;
    --amber-bg: #fffbeb;
    --amber-border: #fde68a;
    --danger: #b91c1c;
  }

  * { box-sizing: border-box; margin: 0; padding: 0; }

  body {
    font-family: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
    background-color: var(--canvas);
    color: var(--ink);
    font-size: 14px;
    line-height: 1.5;
    -webkit-font-smoothing: antialiased;
    font-variant-numeric: tabular-nums;
  }

  /* Top Enterprise Two-Tier Navbar (Responsive across 320px -> 2560px) */
  .topbar {
    background: var(--surface);
    border-bottom: 1px solid var(--border);
    position: sticky;
    top: 0;
    z-index: 30;
  }
  .topbar-brand-row {
    max-width: 1320px;
    margin: 0 auto;
    padding: 10px 28px;
    min-height: 52px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 16px;
  }
  .brand {
    display: flex;
    align-items: center;
    gap: 10px;
    min-width: 0;
    white-space: nowrap;
  }
  .brand-mark {
    width: 28px;
    height: 28px;
    border-radius: 6px;
    background: var(--ink);
    color: #fff;
    font-weight: 700;
    font-size: 13px;
    display: flex;
    align-items: center;
    justify-content: center;
    letter-spacing: -0.03em;
    flex-shrink: 0;
  }
  .brand-name {
    font-weight: 600;
    font-size: 15px;
    letter-spacing: -0.01em;
    color: var(--ink);
  }
  .brand-divider {
    color: var(--border-strong);
    font-weight: 300;
  }
  .brand-context {
    color: var(--ink-muted);
    font-size: 13px;
    overflow: hidden;
    text-overflow: ellipsis;
  }

  .topbar-nav-row {
    border-top: 1px solid var(--surface-subtle);
    background: var(--surface);
  }
  .nav-tabs {
    max-width: 1320px;
    margin: 0 auto;
    padding: 0 28px;
    display: flex;
    gap: 22px;
    align-items: center;
    overflow-x: auto;
    scrollbar-width: none;
    -webkit-overflow-scrolling: touch;
  }
  .nav-tabs::-webkit-scrollbar { display: none; }
  .nav-tab {
    background: transparent;
    border: none;
    border-bottom: 2px solid transparent;
    color: var(--ink-secondary);
    font-size: 13px;
    font-weight: 500;
    padding: 10px 2px;
    cursor: pointer;
    white-space: nowrap;
    flex-shrink: 0;
    transition: color 0.12s, border-color 0.12s;
  }
  .nav-tab:hover {
    color: var(--ink);
    border-bottom-color: var(--border-strong);
  }
  .nav-tab.active {
    color: var(--brand);
    border-bottom-color: var(--brand);
    font-weight: 600;
  }

  .status-meta {
    display: flex;
    align-items: center;
    gap: 14px;
    font-size: 12px;
    color: var(--ink-muted);
    white-space: nowrap;
    flex-shrink: 0;
  }
  .status-badge {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 4px 10px;
    border-radius: 999px;
    background: var(--emerald-bg);
    border: 1px solid var(--emerald-border);
    color: var(--emerald);
    font-weight: 500;
  }
  .status-dot {
    width: 6px;
    height: 6px;
    border-radius: 50%;
    background: var(--emerald);
  }

  /* Layout Shell */
  .page {
    max-width: 1320px;
    margin: 0 auto;
    padding: 28px;
  }
  .page-header {
    display: flex;
    justify-content: space-between;
    align-items: flex-end;
    flex-wrap: wrap;
    gap: 16px;
    margin-bottom: 22px;
  }
  .page-header h1 {
    font-size: 20px;
    font-weight: 600;
    letter-spacing: -0.02em;
    color: var(--ink);
  }
  .page-header p {
    color: var(--ink-muted);
    font-size: 13px;
    margin-top: 3px;
  }
  .meta-chip {
    font-size: 12px;
    color: var(--ink-secondary);
    background: var(--surface);
    border: 1px solid var(--border);
    padding: 6px 12px;
    border-radius: 6px;
  }

  .view-section { display: none; }
  .view-section.active { display: block; }

  /* KPI Strip */
  .kpi-grid {
    display: grid;
    grid-template-columns: repeat(5, minmax(0, 1fr));
    gap: 14px;
    margin-bottom: 20px;
  }
  @media (max-width: 1180px) { .kpi-grid { grid-template-columns: repeat(3, minmax(0, 1fr)); } }
  @media (max-width: 768px)  { .kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
  @media (max-width: 480px)  { .kpi-grid { grid-template-columns: 1fr; } }

  .panel {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 18px 20px;
  }
  .kpi-title {
    font-size: 12px;
    font-weight: 500;
    color: var(--ink-muted);
    margin-bottom: 8px;
  }
  .kpi-figure {
    font-size: 24px;
    font-weight: 600;
    letter-spacing: -0.02em;
    color: var(--ink);
    line-height: 1.2;
  }
  .kpi-foot {
    margin-top: 8px;
    font-size: 12px;
    color: var(--ink-muted);
    display: flex;
    align-items: center;
    gap: 6px;
  }
  .tag-pos {
    color: var(--emerald);
    background: var(--emerald-bg);
    padding: 1px 6px;
    border-radius: 4px;
    font-weight: 600;
    font-size: 11px;
  }

  /* Grids */
  .grid-2 {
    display: grid;
    grid-template-columns: 1.25fr 1fr;
    gap: 16px;
    margin-bottom: 16px;
  }
  .grid-equal {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 16px;
    margin-bottom: 16px;
  }
  @media (max-width: 960px) {
    .grid-2, .grid-equal { grid-template-columns: 1fr; }
  }

  .panel-head {
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    flex-wrap: wrap;
    gap: 8px 16px;
    margin-bottom: 16px;
    padding-bottom: 12px;
    border-bottom: 1px solid var(--surface-subtle);
  }
  .panel-title {
    font-size: 14px;
    font-weight: 600;
    color: var(--ink);
  }
  .panel-subtitle {
    font-size: 12px;
    color: var(--ink-muted);
  }

  /* Horizontal Metric Bars */
  .metric-rows { display: flex; flex-direction: column; gap: 12px; }
  .metric-row {
    display: grid;
    grid-template-columns: 140px 1fr 64px 86px;
    align-items: center;
    gap: 12px;
    font-size: 13px;
  }
  .metric-name { font-weight: 500; color: var(--ink); }
  .metric-track {
    height: 8px;
    background: var(--surface-subtle);
    border-radius: 4px;
    overflow: hidden;
  }
  .metric-bar {
    height: 100%;
    background: var(--brand);
    border-radius: 4px;
  }
  .metric-bar.slate { background: #334155; }
  .metric-rate { text-align: right; font-weight: 600; color: var(--ink); }
  .metric-vol { text-align: right; font-size: 12px; color: var(--ink-muted); }

  /* Tables */
  .table-container { overflow-x: auto; }
  table { width: 100%; border-collapse: collapse; font-size: 13px; }
  th {
    text-align: left;
    font-size: 11px;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    color: var(--ink-muted);
    padding: 10px 12px;
    background: var(--surface-subtle);
    border-bottom: 1px solid var(--border);
  }
  th.num, td.num { text-align: right; }
  td {
    padding: 10px 12px;
    border-bottom: 1px solid var(--border);
    color: var(--ink-secondary);
  }
  td.strong { color: var(--ink); font-weight: 600; }
  tr:last-child td { border-bottom: none; }
  tr:hover td { background: #fafcff; }

  /* Simulator View */
  .sim-layout {
    display: grid;
    grid-template-columns: 440px 1fr;
    gap: 20px;
    align-items: start;
  }
  @media (max-width: 980px) { .sim-layout { grid-template-columns: 1fr; } }

  .scenario-bar {
    display: flex;
    gap: 8px;
    flex-wrap: wrap;
    margin-bottom: 16px;
  }
  .btn {
    background: var(--surface);
    border: 1px solid var(--border-strong);
    color: var(--ink-secondary);
    padding: 7px 12px;
    border-radius: 6px;
    font-size: 12px;
    font-weight: 500;
    cursor: pointer;
    transition: all 0.12s;
  }
  .btn:hover {
    border-color: var(--ink-secondary);
    color: var(--ink);
    background: var(--surface-subtle);
  }
  .btn-primary {
    background: var(--brand);
    border-color: var(--brand);
    color: #fff;
  }
  .btn-primary:hover {
    background: #1e40af;
    border-color: #1e40af;
    color: #fff;
  }

  .form-grid {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 14px;
  }
  .field { display: flex; flex-direction: column; gap: 5px; }
  .field.full { grid-column: 1 / -1; }
  .field label {
    font-size: 12px;
    font-weight: 500;
    color: var(--ink-secondary);
    display: flex;
    justify-content: space-between;
  }
  .field label span { color: var(--ink); font-weight: 600; }
  select {
    background: var(--surface);
    border: 1px solid var(--border-strong);
    border-radius: 6px;
    padding: 7px 10px;
    font-size: 13px;
    color: var(--ink);
    outline: none;
  }
  select:focus { border-color: var(--brand); }
  input[type="range"] { width: 100%; accent-color: var(--brand); cursor: pointer; }

  .promo-switch {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 12px 14px;
    background: var(--surface-subtle);
    border: 1px solid var(--border);
    border-radius: 6px;
    margin-top: 4px;
  }
  .promo-switch-title { font-size: 13px; font-weight: 600; color: var(--ink); }
  .promo-switch-sub { font-size: 12px; color: var(--ink-muted); }

  .decision-banner {
    padding: 16px 18px;
    border-radius: 8px;
    border: 1px solid var(--border);
    background: var(--surface-subtle);
    margin-bottom: 18px;
  }
  .decision-banner.positive {
    background: var(--emerald-bg);
    border-color: var(--emerald-border);
  }
  .decision-banner.warning {
    background: var(--amber-bg);
    border-color: var(--amber-border);
  }
  .decision-eyebrow {
    font-size: 11px;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: var(--ink-muted);
    margin-bottom: 4px;
  }
  .decision-banner.positive .decision-eyebrow { color: var(--emerald); }
  .decision-banner.warning .decision-eyebrow { color: var(--amber); }
  .decision-title { font-size: 16px; font-weight: 600; color: var(--ink); margin-bottom: 4px; }
  .decision-detail { font-size: 13px; color: var(--ink-secondary); }

  .comparison-cards {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 14px;
    margin-bottom: 18px;
  }
  @media (max-width: 720px) { .comparison-cards { grid-template-columns: 1fr; } }
  .comp-card {
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 16px;
    background: var(--surface);
  }
  .comp-card.highlight {
    border-color: var(--brand-border);
    background: var(--brand-soft);
  }
  .comp-label { font-size: 12px; color: var(--ink-muted); font-weight: 500; }
  .comp-main { font-size: 26px; font-weight: 600; color: var(--ink); margin: 6px 0 4px; letter-spacing: -0.02em; }
  .comp-sub { font-size: 12px; color: var(--ink-secondary); }

  .progress-wrap {
    margin: 14px 0 6px;
  }
  .progress-track {
    height: 10px;
    background: var(--surface-subtle);
    border-radius: 999px;
    overflow: hidden;
  }
  .progress-fill {
    height: 100%;
    background: var(--brand);
    transition: width 0.2s ease;
  }

  /* SQL Workbench */
  .sql-editor {
    width: 100%;
    min-height: 110px;
    font-family: "SFMono-Regular", Consolas, "Liberation Mono", Menlo, monospace;
    font-size: 13px;
    line-height: 1.55;
    color: var(--ink);
    background: var(--surface-subtle);
    border: 1px solid var(--border-strong);
    border-radius: 6px;
    padding: 12px 14px;
    margin-bottom: 12px;
    resize: vertical;
    outline: none;
  }
  .sql-editor:focus { border-color: var(--brand); background: var(--surface); }
  .error-msg { color: var(--danger); font-size: 13px; margin-top: 10px; font-weight: 500; }

  .pillars-grid {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 16px;
    margin-top: 16px;
  }
  @media (max-width: 960px) { .pillars-grid { grid-template-columns: 1fr; } }

  /* Stream Status Badges */
  .badge-pill {
    display: inline-block;
    padding: 2px 8px;
    border-radius: 999px;
    font-size: 11px;
    font-weight: 600;
    white-space: nowrap;
  }
  .badge-approve { background: var(--emerald-bg); color: var(--emerald); border: 1px solid var(--emerald-border); }
  .badge-hold    { background: var(--amber-bg); color: var(--amber); border: 1px solid var(--amber-border); }
  .badge-nurture { background: var(--brand-soft); color: var(--brand); border: 1px solid var(--brand-border); }
  .badge-neutral { background: var(--surface-subtle); color: var(--ink-muted); border: 1px solid var(--border); }

  .part-grid {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 10px;
    margin-top: 14px;
  }
  @media (max-width: 640px) { .part-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
  .part-box {
    background: var(--surface-subtle);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 10px 12px;
  }
  .part-title { font-size: 11px; font-weight: 600; color: var(--ink-muted); text-transform: uppercase; }
  .part-val { font-size: 16px; font-weight: 600; color: var(--ink); margin-top: 2px; }

  @media (max-width: 768px) {
    #nav-latency { display: none; }
  }
  @media (max-width: 640px) {
    .topbar-brand-row, .nav-tabs, .page { padding-left: 16px; padding-right: 16px; }
    .page { padding-top: 20px; padding-bottom: 24px; }
    .brand-divider, .brand-context { display: none; }
    .form-grid { grid-template-columns: 1fr; }
    .metric-row { grid-template-columns: 112px 1fr 56px; }
    .metric-vol { display: none; }
  }
</style>
</head>
<body>

<header class="topbar">
  <div class="topbar-brand-row">
    <div class="brand">
      <div class="brand-mark">IQ</div>
      <span class="brand-name">CommerceIQ</span>
      <span class="brand-divider">/</span>
      <span class="brand-context">Conversion &amp; Revenue Intelligence</span>
    </div>

    <div class="status-meta">
      <span id="nav-latency">Query Engine: -- ms</span>
      <span class="status-badge"><span class="status-dot"></span>Pipeline Active</span>
    </div>
  </div>

  <div class="topbar-nav-row">
    <nav class="nav-tabs" aria-label="Primary Workspace Navigation">
      <button class="nav-tab active" onclick="switchTab('overview', this)">Executive Overview</button>
      <button class="nav-tab" onclick="switchTab('stream', this)" style="display:inline-flex;align-items:center;gap:7px;">
        <span id="tab-stream-dot" style="width:7px;height:7px;border-radius:50%;background:var(--emerald);display:inline-block;"></span>Live Stream Monitor
      </button>
      <button class="nav-tab" onclick="switchTab('simulator', this)">Conversion &amp; Margin Simulator</button>
      <button class="nav-tab" onclick="switchTab('governance', this)">Model Governance</button>
      <button class="nav-tab" onclick="switchTab('explorer', this)">SQL Data Workbench</button>
      <button class="nav-tab" onclick="switchTab('architecture', this)">AWS Reference Architecture</button>
    </nav>
  </div>
</header>

<main class="page">

  <!-- ==================== TAB 1: EXECUTIVE OVERVIEW ==================== -->
  <section id="view-overview" class="view-section active">
    <div class="page-header">
      <div>
        <h1>Executive Performance Overview</h1>
        <p>Verified session telemetry across 10,000 customer accounts processed via DuckDB columnar storage.</p>
      </div>
      <div class="meta-chip" id="storage-chip">Dataset: Parquet Columnar Store</div>
    </div>

    <div class="kpi-grid">
      <div class="panel">
        <div class="kpi-title">Verified Sessions</div>
        <div class="kpi-figure" id="kpi-sessions">--</div>
        <div class="kpi-foot"><span class="tag-pos">97.1% Clean</span> Filtered 7,362 raw anomalies</div>
      </div>
      <div class="panel">
        <div class="kpi-title">Session Conversion Rate</div>
        <div class="kpi-figure" id="kpi-conv">--</div>
        <div class="kpi-foot" id="kpi-orders">-- completed orders</div>
      </div>
      <div class="panel">
        <div class="kpi-title">Gross Merchandise Revenue</div>
        <div class="kpi-figure" id="kpi-rev">--</div>
        <div class="kpi-foot" id="kpi-aov">Avg. Order Value: --</div>
      </div>
      <div class="panel">
        <div class="kpi-title">Storage Efficiency</div>
        <div class="kpi-figure" id="kpi-comp">--</div>
        <div class="kpi-foot" id="kpi-comp-detail">49.9 MB raw JSON &rarr; 3.3 MB Parquet</div>
      </div>
      <div class="panel">
        <div class="kpi-title">Predictive Model ROC-AUC</div>
        <div class="kpi-figure">0.924</div>
        <div class="kpi-foot"><span class="tag-pos">84.5% Acc</span> Out-of-sample holdout (49.5k)</div>
      </div>
    </div>

    <div class="grid-2">
      <!-- SVG Vertical Column Chart: Conversion by Basket Size -->
      <div class="panel">
        <div class="panel-head">
          <div>
            <div class="panel-title">Conversion Rate by Basket Depth</div>
            <div class="panel-subtitle">Purchase completion likelihood across items added to cart (primary model driver)</div>
          </div>
          <span class="panel-subtitle">Items 0 – 8</span>
        </div>
        <div id="svg-cart-chart" style="width:100%; height:235px;"></div>
      </div>

      <!-- Channel Performance -->
      <div class="panel">
        <div class="panel-head">
          <div>
            <div class="panel-title">Acquisition Channel Efficiency</div>
            <div class="panel-subtitle">Conversion rate &amp; attributed revenue</div>
          </div>
        </div>
        <div class="metric-rows" id="list-channels"></div>
      </div>
    </div>

    <div class="grid-2">
      <!-- Regional Table -->
      <div class="panel">
        <div class="panel-head">
          <div>
            <div class="panel-title">Regional Market Performance</div>
            <div class="panel-subtitle">Session volume, conversion rate, average order value, and gross revenue by market</div>
          </div>
        </div>
        <div class="table-container">
          <table id="country-table">
            <thead>
              <tr>
                <th>Market</th>
                <th class="num">Customers</th>
                <th class="num">Sessions</th>
                <th class="num">Orders</th>
                <th class="num">Conv. Rate</th>
                <th class="num">Avg. Order</th>
                <th class="num">Gross Revenue</th>
              </tr>
            </thead>
            <tbody></tbody>
          </table>
        </div>
      </div>

      <!-- Tier + Device Breakdown -->
      <div class="panel">
        <div class="panel-head">
          <div>
            <div class="panel-title">Customer Membership &amp; Platform Split</div>
            <div class="panel-subtitle">Conversion stratification across loyalty tiers and client devices</div>
          </div>
        </div>
        <div style="margin-bottom: 18px;">
          <div style="font-size:12px; font-weight:600; color:var(--ink-muted); margin-bottom:10px;">LOYALTY TIERS</div>
          <div class="metric-rows" id="list-tiers"></div>
        </div>
        <div style="padding-top: 14px; border-top: 1px solid var(--surface-subtle);">
          <div style="font-size:12px; font-weight:600; color:var(--ink-muted); margin-bottom:10px;">CLIENT PLATFORM</div>
          <div class="metric-rows" id="list-devices"></div>
        </div>
      </div>
    </div>
  </section>

  <!-- ==================== TAB: LIVE STREAM MONITOR (KAFKA + FLINK + AI) ==================== -->
  <section id="view-stream" class="view-section">
    <div class="page-header">
      <div>
        <h1>Real-Time Event Stream &amp; AI Margin Guardrail</h1>
        <p>Live partitioned event bus (4 Kafka partitions) feeding stateful Flink session windows and real-time net-revenue promotion scoring.</p>
      </div>
      <div style="display:flex; align-items:center; gap:8px; flex-wrap:wrap;">
        <select id="stream-rate-sel" onchange="setStreamRate(this.value)" style="padding:6px 10px; font-size:12px;">
          <option value="2">Traffic: Standard (2/sec)</option>
          <option value="3" selected>Traffic: Active (3/sec)</option>
          <option value="8">Traffic: Peak Load (8/sec)</option>
          <option value="15">Traffic: Flash Sale (15/sec)</option>
        </select>
        <button class="btn btn-primary" id="btn-stream-toggle" onclick="toggleStreamRun()">Pause Stream</button>
        <button class="btn" onclick="controlStream('reset')">Reset Counters</button>
      </div>
    </div>

    <div class="kpi-grid">
      <div class="panel">
        <div class="kpi-title">Ingested Stream Events</div>
        <div class="kpi-figure" id="st-total">0</div>
        <div class="kpi-foot" id="st-rate-foot">4 active Kafka partitions</div>
      </div>
      <div class="panel">
        <div class="kpi-title">Active Flink Windows</div>
        <div class="kpi-figure" id="st-windows">0</div>
        <div class="kpi-foot">In-memory keyed customer sessions</div>
      </div>
      <div class="panel">
        <div class="kpi-title">Targeted Promos Approved</div>
        <div class="kpi-figure" id="st-promos">0</div>
        <div class="kpi-foot"><span class="tag-pos" id="st-inc-rev">+$0.00</span> Incremental expected rev.</div>
      </div>
      <div class="panel">
        <div class="kpi-title">VIP Gross Margin Held</div>
        <div class="kpi-figure" id="st-held">0</div>
        <div class="kpi-foot" id="st-saved">Protected: $0.00 margin</div>
      </div>
      <div class="panel">
        <div class="kpi-title">Online Scoring SLA (P95)</div>
        <div class="kpi-figure" id="st-lat">-- ms</div>
        <div class="kpi-foot"><span class="tag-pos">&lt;25ms Target</span> End-to-end window + ML</div>
      </div>
    </div>

    <div class="grid-2">
      <div class="panel">
        <div class="panel-head">
          <div>
            <div class="panel-title">Rolling Stream Throughput &amp; Kafka Partition Balance</div>
            <div class="panel-subtitle">Events processed per second (blue) vs. targeted promotions approved (emerald), plus partition distribution (`user_id % 4`)</div>
          </div>
          <span class="panel-subtitle" id="st-state-label">Streaming Live</span>
        </div>
        <div id="svg-stream-chart" style="width:100%; height:145px;"></div>
        <div class="part-grid" id="st-partitions">
          <div class="part-box"><div class="part-title">Partition P-0</div><div class="part-val">0</div></div>
          <div class="part-box"><div class="part-title">Partition P-1</div><div class="part-val">0</div></div>
          <div class="part-box"><div class="part-title">Partition P-2</div><div class="part-val">0</div></div>
          <div class="part-box"><div class="part-title">Partition P-3</div><div class="part-val">0</div></div>
        </div>
      </div>

      <div class="panel">
        <div class="panel-head">
          <div>
            <div class="panel-title">Real-Time Commercial Policy Split</div>
            <div class="panel-subtitle">Live distribution of automated promotion &amp; margin protection decisions</div>
          </div>
        </div>
        <div class="metric-rows" id="st-decisions-bars" style="margin-top:8px;"></div>
        <div style="margin-top:20px; padding-top:14px; border-top:1px solid var(--surface-subtle); font-size:12px; color:var(--ink-muted); line-height:1.55;">
          <strong style="color:var(--ink);">How Stateful Streaming Works:</strong> Each raw event updates the shopper's sliding window state (`pages_viewed`, `items_in_cart`, `sec_per_page`) in memory before invoking the Gradient Boosted model to compare full-price vs. 10%-discounted expected revenue.
        </div>
      </div>
    </div>

    <div class="panel">
      <div class="panel-head">
        <div>
          <div class="panel-title">Live Scored Clickstream Feed</div>
          <div class="panel-subtitle">Most recent 16 events across partitions with real-time expected net revenue impact</div>
        </div>
        <span class="panel-subtitle">Auto-refresh: 1.0s</span>
      </div>
      <div class="table-container">
        <table id="st-feed-table">
          <thead>
            <tr>
              <th>Seq</th>
              <th>Time (UTC)</th>
              <th>Part.</th>
              <th>Session</th>
              <th>Market / Tier</th>
              <th>Event</th>
              <th class="num">Window Basket</th>
              <th class="num">Base &rarr; Promo</th>
              <th class="num">Net Rev. Impact</th>
              <th>Commercial Policy</th>
              <th class="num">Latency</th>
            </tr>
          </thead>
          <tbody></tbody>
        </table>
      </div>
    </div>
  </section>

  <!-- ==================== TAB 2: CONVERSION & MARGIN SIMULATOR ==================== -->
  <section id="view-simulator" class="view-section">
    <div class="page-header">
      <div>
        <h1>Conversion &amp; Promotional Margin Simulator</h1>
        <p>Evaluate real-time purchase probability and net expected revenue impact before issuing a 10% discount.</p>
      </div>
      <div class="meta-chip" id="sim-latency-chip">Model Inference: -- ms</div>
    </div>

    <div class="sim-layout">
      <!-- Left Form -->
      <div class="panel">
        <div class="panel-head">
          <div class="panel-title">Session Parameters</div>
          <span class="panel-subtitle">Real-time scoring</span>
        </div>

        <div class="scenario-bar">
          <button class="btn" onclick="loadProfile('browse')">Browsing Visitor</button>
          <button class="btn" onclick="loadProfile('persuadable')">Persuadable Mid-Cart ($180)</button>
          <button class="btn" onclick="loadProfile('high_intent')">High-Intent Gold Member</button>
        </div>

        <div class="form-grid">
          <div class="field">
            <label>Loyalty Segment</label>
            <select id="membership_tier" onchange="scoreSession()">
              <option value="free">Standard (Free)</option>
              <option value="silver" selected>Silver Member</option>
              <option value="gold">Gold Member</option>
            </select>
          </div>
          <div class="field">
            <label>Acquisition Channel</label>
            <select id="traffic_source" onchange="scoreSession()">
              <option value="search" selected>Organic Search</option>
              <option value="email">Email Lifecycle</option>
              <option value="direct">Direct Traffic</option>
              <option value="ads">Paid Acquisition</option>
              <option value="social">Social Channels</option>
            </select>
          </div>
          <div class="field">
            <label>Platform</label>
            <select id="device" onchange="scoreSession()">
              <option value="mobile" selected>Mobile Web / App</option>
              <option value="desktop">Desktop Browser</option>
              <option value="tablet">Tablet</option>
            </select>
          </div>
          <div class="field">
            <label>Market</label>
            <select id="country" onchange="scoreSession()">
              <option value="US">United States (US)</option>
              <option value="KR" selected>South Korea (KR)</option>
              <option value="JP">Japan (JP)</option>
              <option value="SG">Singapore (SG)</option>
              <option value="UK">United Kingdom (UK)</option>
              <option value="DE">Germany (DE)</option>
            </select>
          </div>

          <div class="field">
            <label>Basket Size <span id="lbl-items">4 items</span></label>
            <input type="range" id="items_in_cart" min="0" max="10" value="4"
                   oninput="updateLabel('items_in_cart','lbl-items','',' items'); scoreSession()" />
          </div>
          <div class="field">
            <label>Order Subtotal <span id="lbl-cart">$180</span></label>
            <input type="range" id="cart_value_usd" min="20" max="800" step="10" value="180"
                   oninput="updateLabel('cart_value_usd','lbl-cart','$',''); scoreSession()" />
          </div>

          <div class="field">
            <label>Pages Viewed <span id="lbl-pages">9 pages</span></label>
            <input type="range" id="pages_viewed" min="1" max="30" value="9"
                   oninput="updateLabel('pages_viewed','lbl-pages','',' pages'); scoreSession()" />
          </div>
          <div class="field">
            <label>Session Duration <span id="lbl-time">310 sec</span></label>
            <input type="range" id="time_on_site_sec" min="15" max="1200" step="15" value="310"
                   oninput="updateLabel('time_on_site_sec','lbl-time','',' sec'); scoreSession()" />
          </div>

          <div class="field full">
            <div class="promo-switch">
              <div>
                <div class="promo-switch-title">Simulate 10% Promotional Offer</div>
                <div class="promo-switch-sub">Applies a 10% price concession to evaluate incremental conversion lift</div>
              </div>
              <input type="checkbox" id="discount_applied" onchange="scoreSession()"
                     style="width:18px; height:18px; accent-color:var(--brand); cursor:pointer;" />
            </div>
          </div>
        </div>
      </div>

      <!-- Right Evaluation Output -->
      <div class="panel">
        <div class="panel-head">
          <div>
            <div class="panel-title">Model Decision &amp; Expected Revenue Analysis</div>
            <div class="panel-subtitle">Compares expected session value (Conversion Probability &times; Net Basket Value)</div>
          </div>
        </div>

        <div id="policy-banner" class="decision-banner">
          <div class="decision-eyebrow">Recommended Commercial Action</div>
          <div class="decision-title" id="policy-title">Evaluating...</div>
          <div class="decision-detail" id="policy-detail">--</div>
        </div>

        <div class="comparison-cards">
          <div class="comp-card" id="card-baseline">
            <div class="comp-label">Baseline (Full Price)</div>
            <div class="comp-main" id="out-prob-no">--%</div>
            <div class="comp-sub" id="out-rev-no">Expected Value: $--</div>
          </div>
          <div class="comp-card" id="card-promo">
            <div class="comp-label">With 10% Promotion</div>
            <div class="comp-main" id="out-prob-yes">--%</div>
            <div class="comp-sub" id="out-rev-yes">Expected Value: $--</div>
          </div>
          <div class="comp-card">
            <div class="comp-label">Net Promotion Impact</div>
            <div class="comp-main" id="out-lift">+0.0 pp</div>
            <div class="comp-sub" id="out-rev-delta">Net Expected Rev: $0.00</div>
          </div>
        </div>

        <div style="border-top: 1px solid var(--border); padding-top: 16px;">
          <div style="display:flex; justify-content:space-between; font-size:13px; font-weight:500;">
            <span>Active Scenario Conversion Likelihood</span>
            <span id="out-active-prob" style="font-weight:700; color:var(--brand);">--%</span>
          </div>
          <div class="progress-wrap">
            <div class="progress-track"><div class="progress-fill" id="out-bar" style="width:0%"></div></div>
          </div>
          <div style="display:flex; justify-content:space-between; font-size:12px; color:var(--ink-muted); margin-top:8px;">
            <span id="out-engineered">Derived telemetry: --</span>
            <span>Model: Gradient Boosted Trees (118 estimators)</span>
          </div>
        </div>
      </div>
    </div>
  </section>

  <!-- ==================== TAB 3: SQL DATA WORKBENCH ==================== -->
  <section id="view-explorer" class="view-section">
    <div class="page-header">
      <div>
        <h1>SQL Analytical Workbench</h1>
        <p>Run ad-hoc read-only DuckDB queries directly against the 247,638-row Parquet warehouse (table: <code>sessions</code>).</p>
      </div>
      <div style="display:flex; gap:8px;">
        <button class="btn" onclick="exportCsv()">Export Result CSV</button>
      </div>
    </div>

    <div class="panel">
      <div class="scenario-bar">
        <button class="btn" onclick="loadSqlPreset(0)">Market &amp; Platform Matrix</button>
        <button class="btn" onclick="loadSqlPreset(1)">Promotional Lift Cohort Summary</button>
        <button class="btn" onclick="loadSqlPreset(2)">Top High-Value Completed Orders</button>
        <button class="btn" onclick="loadSqlPreset(3)">Inspect Engineered Feature Schema</button>
      </div>

      <textarea id="sql-box" class="sql-editor" spellcheck="false"></textarea>

      <div style="display:flex; align-items:center; justify-content:space-between; flex-wrap:wrap; gap:12px;">
        <button class="btn btn-primary" onclick="runQuery()">Execute Query</button>
        <span id="sql-stats" style="font-size:12px; color:var(--ink-muted);"></span>
      </div>
      <div id="sql-err" class="error-msg"></div>

      <div class="table-container" id="sql-grid" style="margin-top:16px;"></div>
    </div>
  </section>

  <!-- ==================== TAB 4: AWS REFERENCE ARCHITECTURE ==================== -->
  <section id="view-architecture" class="view-section">
    <div class="page-header">
      <div>
        <h1>Enterprise AWS Big Data &amp; ML Reference Architecture</h1>
        <p>Production blueprint mapping real-time streaming (Kafka/Flink), S3 Medallion Lakehouse (Parquet/Iceberg), Spark/Hadoop, and SageMaker AI.</p>
      </div>
      <div style="display:flex; gap:8px; flex-wrap:wrap;">
        <button class="btn btn-primary" id="arch-btn-all" onclick="filterArch('all')">Full Architecture</button>
        <button class="btn" id="arch-btn-hot" onclick="filterArch('hot')">Hot Stream (&lt;25ms SLA)</button>
        <button class="btn" id="arch-btn-warm" onclick="filterArch('warm')">Batch Lakehouse &amp; ML</button>
        <a class="btn" href="/architecture.svg" download="aws_bigdata_architecture.svg" style="text-decoration:none;">Download SVG</a>
      </div>
    </div>

    <div class="panel" style="margin-bottom:16px;">
      <div style="width:100%; overflow-x:auto;">
        <!-- __AWS_ARCH_SVG__ -->
      </div>
    </div>

    <!-- Interactive Service Detail Box -->
    <div class="panel" style="margin-bottom:16px;">
      <div class="panel-head">
        <div>
          <div style="font-size:11px; font-weight:700; color:var(--brand); letter-spacing:0.05em;" id="svc-cat">EVENT STREAMING BACKBONE (CLICK ANY COMPONENT ABOVE)</div>
          <div class="panel-title" style="font-size:16px; margin-top:2px;" id="svc-title">Amazon MSK (Managed Apache Kafka)</div>
        </div>
        <span class="meta-chip" id="svc-local">Local Mapping: data/raw/clickstream_sessions.ndjson</span>
      </div>
      <div style="display:grid; grid-template-columns:repeat(auto-fit, minmax(260px, 1fr)); gap:18px; font-size:13px; color:var(--ink-secondary);">
        <div>
          <div style="font-weight:600; color:var(--ink); margin-bottom:4px;">What It Means &amp; Core Power</div>
          <p id="svc-meaning">Apache Kafka is a distributed, fault-tolerant event streaming log. Apps publish events at millions of messages/sec (&lt;10ms latency) without overwhelming databases.</p>
        </div>
        <div>
          <div style="font-weight:600; color:var(--ink); margin-bottom:4px;">When to Use vs. Not Use</div>
          <p id="svc-when">Use when multiple live systems (real-time coupon AI, fraud detection, and S3 archival) must consume the same live event feed independently. Do not use Kafka for SQL queries.</p>
        </div>
        <div>
          <div style="font-weight:600; color:var(--ink); margin-bottom:4px;">Throughput &amp; SLA Profile</div>
          <p id="svc-sla">Throughput: 100K – 10M+ events/sec &middot; Latency: 5–15 ms &middot; Hot retention: 24h–7d before S3 tiering.</p>
        </div>
      </div>
    </div>

    <!-- Framework Comparison Matrix -->
    <div class="panel">
      <div class="panel-head">
        <div>
          <div class="panel-title">Enterprise Big Data &amp; AI Framework Decision Matrix</div>
          <div class="panel-subtitle">How Hadoop, Kafka, Flink, Spark, Iceberg, DuckDB/Athena, and SageMaker fit together by business use case</div>
        </div>
      </div>
      <div class="table-container">
        <table>
          <thead>
            <tr>
              <th>Framework</th>
              <th>AWS Managed Equivalent</th>
              <th>Architectural Role</th>
              <th>Typical Latency</th>
              <th>Target Use Case &amp; Modern Engineering Verdict</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td class="strong">Hadoop (HDFS + MapReduce)</td>
              <td>Amazon EMR (Legacy) &rarr; S3</td>
              <td>1st-Gen Distributed Disk &amp; Batch</td>
              <td>Hours</td>
              <td>Legacy on-premise clusters. In modern AWS cloud design, <strong>Amazon S3 replaces HDFS</strong> (80% lower cost, decoupled compute) and <strong>Spark replaces MapReduce</strong>.</td>
            </tr>
            <tr>
              <td class="strong">Apache Kafka</td>
              <td>Amazon MSK / Kinesis</td>
              <td>Real-Time Event Transport Bus</td>
              <td>5 – 20 ms</td>
              <td>High-volume clickstreams, payment events, IoT telemetry, and microservice decoupling where events fan out to both live AI and S3 data lakes.</td>
            </tr>
            <tr>
              <td class="strong">Apache Flink</td>
              <td>Managed Apache Flink</td>
              <td>Stateful Stream Computation</td>
              <td>10 – 100 ms</td>
              <td>Live sliding-window metrics (e.g., 5-minute cart velocity or instant fraud blocking) computed while the user is still active on the page.</td>
            </tr>
            <tr>
              <td class="strong">Apache Spark</td>
              <td>Amazon EMR / AWS Glue</td>
              <td>Distributed In-Memory Batch &amp; ETL</td>
              <td>Seconds – Mins</td>
              <td>Deduplicating, cleaning, and joining 100 GB to Multi-Petabyte datasets across worker clusters to build Silver &amp; Gold Parquet tables.</td>
            </tr>
            <tr>
              <td class="strong">Parquet + Apache Iceberg</td>
              <td>Amazon S3 Lakehouse</td>
              <td>Columnar ACID Table Storage</td>
              <td>Storage Layer</td>
              <td>Universal open table standard: 15x smaller than JSON/CSV, schema evolution, ACID transactions, shared across Spark, Athena, DuckDB, and SageMaker.</td>
            </tr>
            <tr>
              <td class="strong">DuckDB / Trino</td>
              <td>Amazon Athena / Redshift</td>
              <td>Vectorized Analytical SQL</td>
              <td>3 ms – 3 sec</td>
              <td><strong>DuckDB</strong> excels on single-node datasets (&lt;100 GB, 2.4ms locally); <strong>Athena &amp; Redshift</strong> scale distributed SQL across Multi-TB S3 data lakes for executive BI.</td>
            </tr>
            <tr>
              <td class="strong">Gradient Boosted Trees / DL</td>
              <td>Amazon SageMaker AI</td>
              <td>ML Training &amp; Real-Time Serving</td>
              <td>&lt;15 ms API</td>
              <td>Trains predictive models on S3 Gold Parquet tables and serves auto-scaling HTTPS inference endpoints for margin-aware promotion &amp; conversion scoring.</td>
            </tr>
          </tbody>
        </table>
      </div>
    </div>

    <!-- Production Readiness & Governance Pillars -->
    <div class="pillars-grid">
      <div class="panel">
        <div style="font-size:11px; font-weight:700; color:var(--brand); letter-spacing:0.05em; margin-bottom:6px;">PILLAR 1 &middot; DATA GOVERNANCE &amp; SECURITY</div>
        <div class="panel-title" style="margin-bottom:6px;">Schema Contracts &amp; PII Access Control</div>
        <p style="font-size:13px; color:var(--ink-secondary);">Enforce event schemas at ingestion via <strong>AWS Glue Schema Registry</strong>, encrypt S3 Parquet partitions with <strong>AWS KMS</strong>, and govern column-level PII access across analysts and ML jobs with <strong>AWS Lake Formation</strong>.</p>
      </div>
      <div class="panel">
        <div style="font-size:11px; font-weight:700; color:var(--emerald); letter-spacing:0.05em; margin-bottom:6px;">PILLAR 2 &middot; MLOPS &amp; CAUSAL GUARDRAILS</div>
        <div class="panel-title" style="margin-bottom:6px;">Drift Detection &amp; 10% Holdout Experimentation</div>
        <p style="font-size:13px; color:var(--ink-secondary);">Reserve a randomized <strong>10% control cohort</strong> to measure true net revenue incrementality, while <strong>SageMaker Model Monitor</strong> tracks feature distribution drift and triggers automated weekly retraining on S3 Gold.</p>
      </div>
      <div class="panel">
        <div style="font-size:11px; font-weight:700; color:var(--amber); letter-spacing:0.05em; margin-bottom:6px;">PILLAR 3 &middot; CLOUD FINOPS &amp; COST EFFICIENCY</div>
        <div class="panel-title" style="margin-bottom:6px;">Storage Tiering &amp; Spot Compute Economics</div>
        <p style="font-size:13px; color:var(--ink-secondary);">ZSTD Parquet compression (<strong>15.1x reduction</strong>) cuts Athena per-TB scan costs by ~93%. Pair <strong>EMR Spot Instances</strong> for batch ETL with <strong>S3 Intelligent-Tiering</strong> to archive cold Bronze logs automatically.</p>
      </div>
    </div>
  </section>

  <!-- ==================== TAB: MODEL GOVERNANCE & BENCHMARK ==================== -->
  <section id="view-governance" class="view-section">
    <div class="page-header">
      <div>
        <h1>ML Model Governance, Calibration &amp; Selection Audit</h1>
        <p>Out-of-sample evaluation across 49,528 unseen holdout sessions comparing linear, bagged-tree, and gradient-boosted architectures.</p>
      </div>
      <div class="meta-chip" id="gov-audit-ts">Holdout Split: 80% Train / 20% Test (Stratified)</div>
    </div>

    <div class="decision-banner positive" style="margin-bottom:18px;">
      <div class="decision-eyebrow">Production Promotion Verdict &middot; Champion Model Selected</div>
      <div class="decision-title">Histogram Gradient Boosted Trees (HistGBDT) Approved for Real-Time Serving</div>
      <div class="decision-detail">
        Achieves highest holdout discrimination (<strong>0.9240 ROC-AUC</strong>), lowest probability calibration error (<strong>0.1015 Brier score</strong>—essential for Expected Dollar Revenue calculations), <strong>0.00% empty-cart probability leakage</strong> (vs. 1.68% on Logistic Regression), and an <strong>80x smaller memory footprint</strong> than Random Forest (487 KB vs. 39.0 MB).
      </div>
    </div>

    <div class="panel" style="margin-bottom:16px;">
      <div class="panel-head">
        <div>
          <div class="panel-title">Candidate Architecture Benchmark Matrix</div>
          <div class="panel-subtitle">Evaluated on identical 198,110-row training set and 49,528-row unseen test set</div>
        </div>
      </div>
      <div class="table-container">
        <table id="gov-models-table">
          <thead>
            <tr>
              <th>Model Architecture</th>
              <th>Governance Role</th>
              <th class="num">ROC-AUC</th>
              <th class="num">Accuracy</th>
              <th class="num">F1 Score</th>
              <th class="num">Brier Error &darr;</th>
              <th class="num">Empty-Cart Leak</th>
              <th class="num">Train Time</th>
              <th class="num">Artifact Size</th>
            </tr>
          </thead>
          <tbody></tbody>
        </table>
      </div>
    </div>

    <div class="grid-equal">
      <div class="panel">
        <div class="panel-head">
          <div>
            <div class="panel-title">Out-of-Sample ROC Curve Comparison</div>
            <div class="panel-subtitle">True Positive Rate vs. False Positive Rate on 49,528 unseen sessions</div>
          </div>
          <span class="panel-subtitle">AUC: 0.924 vs 0.923 vs 0.922</span>
        </div>
        <div id="svg-roc-chart" style="width:100%; height:260px;"></div>
      </div>

      <div class="panel">
        <div class="panel-head">
          <div>
            <div class="panel-title">Probability Calibration Reliability Curve</div>
            <div class="panel-subtitle">Predicted probability vs. actual observed conversion rate (45&deg; dashed = ideal calibration)</div>
          </div>
          <span class="panel-subtitle">10 Uniform Bins</span>
        </div>
        <div id="svg-cal-chart" style="width:100%; height:260px;"></div>
      </div>
    </div>

    <div class="panel">
      <div class="panel-head">
        <div>
          <div class="panel-title">Champion Permutation Feature Importance</div>
          <div class="panel-subtitle">Mean accuracy drop when each feature is randomly shuffled on holdout data</div>
        </div>
      </div>
      <div class="metric-rows" id="gov-feat-bars"></div>
    </div>
  </section>

</main>

<script>
const MARKET_NAMES = {
  US: 'United States', KR: 'South Korea', JP: 'Japan',
  SG: 'Singapore', UK: 'United Kingdom', DE: 'Germany'
};

const SQL_TEMPLATES = [
`SELECT country AS market,
       device AS platform,
       COUNT(*) AS sessions,
       SUM(purchased) AS orders,
       ROUND(100.0 * AVG(purchased), 2) AS conversion_pct,
       ROUND(AVG(CASE WHEN purchased = 1 THEN cart_value_usd END), 2) AS avg_order_usd
FROM sessions
GROUP BY country, device
ORDER BY conversion_pct DESC
LIMIT 18`,
`SELECT CASE WHEN discount_applied = 1 THEN '10% Promotion Applied' ELSE 'Standard Full Price' END AS pricing_cohort,
       COUNT(*) AS active_cart_sessions,
       SUM(purchased) AS completed_orders,
       ROUND(100.0 * AVG(purchased), 2) AS conversion_pct,
       ROUND(AVG(cart_value_usd), 2) AS avg_basket_usd
FROM sessions
WHERE items_in_cart > 0
GROUP BY discount_applied
ORDER BY discount_applied DESC`,
`SELECT session_id, user_id, country, membership_tier, traffic_source,
       items_in_cart, cart_value_usd, sec_per_page, user_total_sessions
FROM sessions
WHERE purchased = 1
ORDER BY cart_value_usd DESC
LIMIT 15`,
`SELECT session_id, country, membership_tier, pages_viewed, time_on_site_sec,
       sec_per_page, items_in_cart, avg_item_price, discount_applied, purchased
FROM sessions
LIMIT 15`
];

let lastQueryResult = null;
let activeTabId = 'overview';
let streamRunningState = true;

function switchTab(tabId, btn) {
  activeTabId = tabId;
  document.querySelectorAll('.view-section').forEach(s => s.classList.remove('active'));
  document.querySelectorAll('.nav-tab').forEach(b => b.classList.remove('active'));
  document.getElementById('view-' + tabId).classList.add('active');
  btn.classList.add('active');
  if (tabId === 'stream') pollStream();
}

function fmtCurrency(n) {
  if (n >= 1e6) return '$' + (n / 1e6).toFixed(2) + 'M';
  if (n >= 1e3) return '$' + Math.round(n).toLocaleString();
  return '$' + Number(n).toFixed(2);
}

function renderCartSvg(items) {
  const container = document.getElementById('svg-cart-chart');
  const w = 640, h = 225, padL = 42, padR = 16, padT = 22, padB = 34;
  const plotW = w - padL - padR, plotH = h - padT - padB;
  const maxRate = Math.max(...items.map(d => d.conversion_pct), 80);
  const step = plotW / items.length;
  const barW = Math.min(38, step * 0.58);

  let grid = '';
  [0, 25, 50, 75].forEach(tick => {
    if (tick <= maxRate + 5) {
      const y = padT + plotH - (tick / maxRate) * plotH;
      grid += `<line x1="${padL}" y1="${y}" x2="${w - padR}" y2="${y}" stroke="#f1f5f9" stroke-width="1" />`;
      grid += `<text x="${padL - 8}" y="${y + 4}" text-anchor="end" fill="#64748b" font-size="11">${tick}%</text>`;
    }
  });

  let bars = '';
  items.forEach((d, i) => {
    const bh = Math.max(2, (d.conversion_pct / maxRate) * plotH);
    const x = padL + i * step + (step - barW) / 2;
    const y = padT + plotH - bh;
    const fill = d.items === 0 ? '#cbd5e1' : '#1d4ed8';
    bars += `<rect x="${x}" y="${y}" width="${barW}" height="${bh}" rx="3" fill="${fill}" />`;
    bars += `<text x="${x + barW / 2}" y="${y - 6}" text-anchor="middle" fill="#0f172a" font-size="11" font-weight="600">${d.conversion_pct.toFixed(0)}%</text>`;
    bars += `<text x="${x + barW / 2}" y="${padT + plotH + 20}" text-anchor="middle" fill="#475569" font-size="11">${d.items} ${d.items === 1 ? 'item' : 'items'}</text>`;
  });

  container.innerHTML = `<svg viewBox="0 0 ${w} ${h}" width="100%" height="100%" preserveAspectRatio="xMidYMid meet">${grid}${bars}</svg>`;
}

function renderMetricRows(targetId, rows, rightFormatter, slate=false) {
  const maxVal = Math.max(...rows.map(r => r.conversion_pct), 1);
  document.getElementById(targetId).innerHTML = rows.map(r => `
    <div class="metric-row">
      <div class="metric-name">${r.label}</div>
      <div class="metric-track">
        <div class="metric-bar ${slate ? 'slate' : ''}" style="width:${(r.conversion_pct / maxVal * 100).toFixed(1)}%"></div>
      </div>
      <div class="metric-rate">${r.conversion_pct.toFixed(1)}%</div>
      <div class="metric-vol">${rightFormatter(r)}</div>
    </div>
  `).join('');
}

async function initOverview() {
  const res = await fetch('/api/overview');
  const data = await res.json();
  const k = data.kpis;

  document.getElementById('nav-latency').textContent = `Query Engine: ${k.query_ms} ms`;
  document.getElementById('storage-chip').textContent = `Warehouse: ${k.clean_rows.toLocaleString()} rows · Parquet ZSTD (${k.parquet_mb} MB)`;
  document.getElementById('kpi-sessions').textContent = k.clean_rows.toLocaleString();
  document.getElementById('kpi-conv').textContent = k.conversion_pct.toFixed(2) + '%';
  document.getElementById('kpi-orders').textContent = `${k.total_orders.toLocaleString()} completed orders`;
  document.getElementById('kpi-rev').textContent = fmtCurrency(k.total_revenue_usd);
  document.getElementById('kpi-aov').textContent = `Avg. Order Value: $${k.avg_order_value_usd.toFixed(2)}`;
  document.getElementById('kpi-comp').textContent = k.compression_ratio + 'x';
  document.getElementById('kpi-comp-detail').textContent = `${k.raw_mb} MB JSON → ${k.parquet_mb} MB Parquet`;

  renderCartSvg(data.by_cart);
  renderMetricRows('list-channels', data.by_source, r => fmtCurrency(r.revenue_usd));
  renderMetricRows('list-tiers', data.by_tier, r => `${r.sessions.toLocaleString()} sess.`, true);
  renderMetricRows('list-devices', data.by_device, r => `${r.share_pct}% share`, true);

  const tbody = document.querySelector('#country-table tbody');
  tbody.innerHTML = data.by_country.map(c => `
    <tr>
      <td class="strong">${MARKET_NAMES[c.country] || c.country} (${c.country})</td>
      <td class="num">${c.customers.toLocaleString()}</td>
      <td class="num">${c.sessions.toLocaleString()}</td>
      <td class="num">${c.orders.toLocaleString()}</td>
      <td class="num strong">${c.conversion_pct.toFixed(2)}%</td>
      <td class="num">$${c.aov_usd.toFixed(2)}</td>
      <td class="num strong">$${Number(c.revenue_usd).toLocaleString()}</td>
    </tr>
  `).join('');
}

function updateLabel(inputId, labelId, prefix='', suffix='') {
  document.getElementById(labelId).textContent = prefix + document.getElementById(inputId).value + suffix;
}

async function scoreSession() {
  const promoChecked = document.getElementById('discount_applied').checked;
  const payload = {
    membership_tier: document.getElementById('membership_tier').value,
    traffic_source: document.getElementById('traffic_source').value,
    device: document.getElementById('device').value,
    country: document.getElementById('country').value,
    items_in_cart: Number(document.getElementById('items_in_cart').value),
    cart_value_usd: Number(document.getElementById('cart_value_usd').value),
    pages_viewed: Number(document.getElementById('pages_viewed').value),
    time_on_site_sec: Number(document.getElementById('time_on_site_sec').value),
    discount_applied: promoChecked ? 1 : 0,
  };

  const res = await fetch('/api/predict', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify(payload)
  });
  const out = await res.json();

  document.getElementById('sim-latency-chip').textContent = `Model Inference: ${out.infer_ms} ms`;
  const banner = document.getElementById('policy-banner');
  banner.className = 'decision-banner ' + (out.policy_status === 'positive' ? 'positive' : out.policy_status === 'warning' ? 'warning' : '');
  document.getElementById('policy-title').textContent = out.policy_title;
  document.getElementById('policy-detail').textContent = out.policy_detail;

  document.getElementById('out-prob-no').textContent = out.prob_no_coupon.toFixed(1) + '%';
  document.getElementById('out-rev-no').textContent = `Expected Value: $${out.exp_rev_no.toFixed(2)}`;
  document.getElementById('out-prob-yes').textContent = out.prob_with_coupon.toFixed(1) + '%';
  document.getElementById('out-rev-yes').textContent = `Expected Value: $${out.exp_rev_yes.toFixed(2)}`;

  document.getElementById('card-baseline').className = 'comp-card' + (!promoChecked ? ' highlight' : '');
  document.getElementById('card-promo').className = 'comp-card' + (promoChecked ? ' highlight' : '');

  const sign = out.coupon_lift >= 0 ? '+' : '';
  document.getElementById('out-lift').textContent = `${sign}${out.coupon_lift.toFixed(1)} pp`;
  const revSign = out.net_rev_delta >= 0 ? '+' : '-';
  document.getElementById('out-rev-delta').textContent = `Net Expected Rev: ${revSign}$${Math.abs(out.net_rev_delta).toFixed(2)}`;

  document.getElementById('out-active-prob').textContent = out.selected_prob.toFixed(1) + '%';
  document.getElementById('out-bar').style.width = Math.min(100, out.selected_prob) + '%';
  document.getElementById('out-engineered').textContent =
    `Derived features: ${out.engineered.sec_per_page}s per page · $${out.engineered.avg_item_price} avg unit price`;
}

function loadProfile(key) {
  const profiles = {
    browse:      {tier:'free', source:'social', device:'mobile', country:'US', items:0, cart:40, pages:3, time:45, promo:false},
    persuadable: {tier:'silver', source:'search', device:'mobile', country:'KR', items:4, cart:180, pages:9, time:310, promo:false},
    high_intent: {tier:'gold', source:'email', device:'desktop', country:'US', items:6, cart:260, pages:14, time:540, promo:false},
  };
  const p = profiles[key];
  document.getElementById('membership_tier').value = p.tier;
  document.getElementById('traffic_source').value = p.source;
  document.getElementById('device').value = p.device;
  document.getElementById('country').value = p.country;
  document.getElementById('items_in_cart').value = p.items;
  document.getElementById('cart_value_usd').value = p.cart;
  document.getElementById('pages_viewed').value = p.pages;
  document.getElementById('time_on_site_sec').value = p.time;
  document.getElementById('discount_applied').checked = p.promo;

  updateLabel('items_in_cart','lbl-items','',' items');
  updateLabel('cart_value_usd','lbl-cart','$','');
  updateLabel('pages_viewed','lbl-pages','',' pages');
  updateLabel('time_on_site_sec','lbl-time','',' sec');
  scoreSession();
}

function loadSqlPreset(idx) {
  document.getElementById('sql-box').value = SQL_TEMPLATES[idx];
  runQuery();
}

async function runQuery() {
  const sql = document.getElementById('sql-box').value;
  document.getElementById('sql-err').textContent = '';
  const res = await fetch('/api/sql', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({sql})
  });
  const out = await res.json();
  if (!res.ok) {
    document.getElementById('sql-err').textContent = out.error || 'Query execution failed.';
    return;
  }
  lastQueryResult = out;
  document.getElementById('sql-stats').textContent = `${out.row_count} rows returned in ${out.elapsed_ms} ms (limit 50)`;
  const head = '<tr>' + out.columns.map(c => `<th>${c}</th>`).join('') + '</tr>';
  const body = out.rows.map(r => '<tr>' + r.map(v => `<td>${v ?? '—'}</td>`).join('') + '</tr>').join('');
  document.getElementById('sql-grid').innerHTML = `<table><thead>${head}</thead><tbody>${body}</tbody></table>`;
}

function exportCsv() {
  if (!lastQueryResult) return;
  const lines = [
    lastQueryResult.columns.join(','),
    ...lastQueryResult.rows.map(r => r.map(v => JSON.stringify(v ?? '')).join(','))
  ];
  const blob = new Blob([lines.join('\\n')], {type: 'text/csv'});
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = 'commerce_iq_query_export.csv';
  a.click();
}

const ARCH_SERVICES = {
  producers: {
    cat: 'CLIENT TELEMETRY',
    title: 'Web & Mobile Storefront Clickstream',
    local: 'Local Mapping: 01_collect_data.py (generate_clickstream)',
    meaning: 'Every page view, cart addition, and checkout interaction emits an asynchronous JSON event from the browser or mobile app.',
    when: 'Continuous operational source for funnel analytics, customer intent tracking, and live personalization.',
    sla: 'Thousands to millions of concurrent sessions · JSON / Protobuf over HTTPS.'
  },
  rds: {
    cat: 'OPERATIONAL OLTP DATABASE',
    title: 'Amazon RDS + AWS DMS (Change Data Capture)',
    local: 'Local Mapping: data/raw/users.csv (10,000 customer accounts)',
    meaning: 'Transactional databases (PostgreSQL/MySQL) handle single-user account state and order receipts. AWS DMS replicates changes to S3 without slowing checkout.',
    when: 'Use RDS for individual customer transactions (OLTP). Replicate to S3 Parquet for heavy multi-million-row analytics (OLAP).',
    sla: 'OLTP Latency: <5 ms · CDC replication lag to S3: 1–30 seconds.'
  },
  apigw: {
    cat: 'EDGE INGRESS & ROUTING',
    title: 'Amazon API Gateway',
    local: 'Local Mapping: 06_dashboard_app.py HTTP Server (:8050)',
    meaning: 'Managed API front door handling authentication, rate limiting, routing click events to Kafka, and requesting live promotion decisions from SageMaker.',
    when: 'Standard entry point whenever external clients invoke internal streaming or ML decision services.',
    sla: 'Auto-scales to hundreds of thousands of requests/sec · <5 ms edge overhead.'
  },
  kafka: {
    cat: 'EVENT STREAMING BACKBONE',
    title: 'Amazon MSK (Managed Apache Kafka)',
    local: 'Local Mapping: Raw NDJSON Event Stream (clickstream_sessions.ndjson)',
    meaning: 'Distributed commit log decoupling producers from consumers. Buffers high-velocity streams in partitioned topics so Flink, Spark, and S3 read independently.',
    when: 'Essential for continuous event feeds (>10k events/sec) where multiple real-time and batch systems consume the same stream.',
    sla: 'Throughput: 100K – 10M+ msgs/sec · Pub/Sub latency: 5–15 ms.'
  },
  flink: {
    cat: 'REAL-TIME STREAM COMPUTE (HOT PATH)',
    title: 'Amazon Managed Service for Apache Flink',
    local: 'Local Mapping: Real-time sec_per_page & avg_item_price derivation',
    meaning: 'True event-by-event stateful stream engine computing sliding windows (e.g., 5-minute cart velocity) in memory while the user is still browsing.',
    when: 'Use when sub-second feature updates and instant operational triggers are required.',
    sla: '10–100 ms stateful window latency · Exactly-once state consistency.'
  },
  spark: {
    cat: 'DISTRIBUTED BATCH & MICRO-BATCH COMPUTE',
    title: 'Amazon EMR (Apache Spark — Successor to Hadoop MapReduce)',
    local: 'Local Mapping: 02_process_bigdata.py (Deduplication, Imputation & Joins)',
    meaning: 'Distributes large-scale SQL transformations, deduplication, and multi-table joins across elastic worker clusters in memory—10x to 100x faster than Hadoop MapReduce.',
    when: 'Use when single-node engines (like DuckDB) outgrow a single server (>100 GB to Multi-Petabyte scale).',
    sla: 'Processes Terabytes in minutes on elastic spot compute.'
  },
  s3: {
    cat: 'MEDALLION DATA LAKEHOUSE',
    title: 'Amazon S3 + Parquet & Apache Iceberg (Replaces Hadoop HDFS)',
    local: 'Local Mapping: data/raw/ (Bronze) -> session_features.parquet (Gold)',
    meaning: 'Structures storage into Bronze (raw immutable logs), Silver (cleaned Parquet), and Gold (curated ML & BI tables) with 11-nines durability.',
    when: 'Core storage foundation for modern AWS data lakes, eliminating costly always-on Hadoop HDFS storage nodes.',
    sla: '15.1x storage compression verified in CommerceIQ (49.9 MB JSON -> 3.3 MB ZSTD Parquet).'
  },
  dynamodb: {
    cat: 'ONLINE FEATURE STORE',
    title: 'Amazon DynamoDB (Low-Latency Feature Store)',
    local: 'Local Mapping: Live session features sent to POST /api/predict',
    meaning: 'Serves pre-aggregated customer context and live Flink session state by user_id in single-digit milliseconds during checkout inference.',
    when: 'Required whenever online ML endpoints need historical + live user features in <5 ms.',
    sla: '<5 ms P99 key-value lookup at arbitrary request concurrency.'
  },
  athena: {
    cat: 'SERVERLESS & WAREHOUSE SQL',
    title: 'Amazon Athena & Amazon Redshift',
    local: 'Local Mapping: DuckDB SQL Engine in CommerceIQ',
    meaning: 'Athena executes serverless SQL directly over S3 Parquet files; Redshift powers high-concurrency enterprise BI dashboards and governed reporting.',
    when: 'Athena for ad-hoc S3 Parquet exploration; Redshift for high-concurrency executive reporting.',
    sla: 'Sub-second to few-second analytical scans across millions to billions of rows.'
  },
  sagemaker_train: {
    cat: 'ML TRAINING & MODEL GOVERNANCE',
    title: 'Amazon SageMaker Training & Model Registry',
    local: 'Local Mapping: 03_train_ai_model.py -> models/purchase_ai_model.joblib',
    meaning: 'Trains Gradient Boosted Trees on S3 Gold Parquet datasets, verifies holdout ROC-AUC (0.924), and versions approved model artifacts.',
    when: 'Scheduled retraining pipelines ensuring models stay calibrated to seasonal conversion trends.',
    sla: 'Automated quality gate before promoting models to live endpoints.'
  },
  sagemaker_ep: {
    cat: 'REAL-TIME AI DECISION ENGINE',
    title: 'Amazon SageMaker Real-Time Inference Endpoint',
    local: 'Local Mapping: predict_shopper() Expected Net Revenue Engine',
    meaning: 'Scores baseline vs. 10%-promoted purchase probability simultaneously, approving promotional discounts only when expected net revenue rises.',
    when: 'Live margin optimization, personalized offers, fraud scoring, and ranking.',
    sla: '<15 ms P99 inference latency across multi-AZ endpoints.'
  },
  bi: {
    cat: 'EXECUTIVE INTELLIGENCE PORTAL',
    title: 'Amazon QuickSight / CommerceIQ Executive Suite',
    local: 'Local Mapping: CommerceIQ Web Suite (http://127.0.0.1:8050)',
    meaning: 'Delivers governed revenue, conversion, market AOV, and promotional margin analytics to business leadership.',
    when: 'Executive KPI review, promotion policy oversight, and self-service cohort inspection.',
    sla: 'Powered by Gold Parquet & warehouse aggregates.'
  }
};

function inspectService(key) {
  const s = ARCH_SERVICES[key];
  if (!s) return;
  document.getElementById('svc-cat').textContent = s.cat;
  document.getElementById('svc-title').textContent = s.title;
  document.getElementById('svc-local').textContent = s.local;
  document.getElementById('svc-meaning').textContent = s.meaning;
  document.getElementById('svc-when').textContent = s.when;
  document.getElementById('svc-sla').textContent = s.sla;
}

function filterArch(mode) {
  ['all', 'hot', 'warm'].forEach(m => {
    document.getElementById('arch-btn-' + m).className = 'btn' + (m === mode ? ' btn-primary' : '');
  });
  document.querySelectorAll('#view-architecture .arch-node').forEach(el => {
    if (mode === 'all') { el.style.opacity = '1'; return; }
    const ok = el.classList.contains('path-' + mode) || (!el.classList.contains('path-hot') && !el.classList.contains('path-warm'));
    el.style.opacity = ok ? '1' : '0.22';
  });
  document.querySelectorAll('#view-architecture .flow-hot').forEach(el => {
    el.style.opacity = (mode === 'all' || mode === 'hot') ? '1' : '0.12';
  });
  document.querySelectorAll('#view-architecture .flow-warm').forEach(el => {
    el.style.opacity = (mode === 'all' || mode === 'warm') ? '1' : '0.12';
  });
}

initOverview();
scoreSession();
loadSqlPreset(0);
loadGovernance();
document.querySelectorAll('#view-architecture [data-node]').forEach(el => {
  el.style.cursor = 'pointer';
  el.addEventListener('click', () => inspectService(el.getAttribute('data-node')));
});

function renderCurveSvg(targetId, models, pointsKey, xLabel, yLabel) {
  const el = document.getElementById(targetId);
  const w = 540, h = 250, padL = 46, padR = 20, padT = 16, padB = 38;
  const pw = w - padL - padR, ph = h - padT - padB;

  let grid = '';
  [0, 0.25, 0.5, 0.75, 1.0].forEach(v => {
    const y = padT + ph - v * ph;
    const x = padL + v * pw;
    grid += `<line x1="${padL}" y1="${y}" x2="${w - padR}" y2="${y}" stroke="#f1f5f9" stroke-width="1" />`;
    grid += `<line x1="${x}" y1="${padT}" x2="${x}" y2="${padT + ph}" stroke="#f1f5f9" stroke-width="1" />`;
    grid += `<text x="${padL - 8}" y="${y + 4}" text-anchor="end" fill="#64748b" font-size="11">${Math.round(v * 100)}%</text>`;
    grid += `<text x="${x}" y="${padT + ph + 16}" text-anchor="middle" fill="#64748b" font-size="11">${Math.round(v * 100)}%</text>`;
  });

  // Reference 45-degree diagonal
  grid += `<line x1="${padL}" y1="${padT + ph}" x2="${padL + pw}" y2="${padT}" stroke="#94a3b8" stroke-width="1.3" stroke-dasharray="5 4" />`;
  grid += `<text x="${padL + pw / 2}" y="${h - 4}" text-anchor="middle" fill="#475569" font-size="11" font-weight="600">${xLabel}</text>`;

  let lines = '';
  let legend = '';
  models.forEach((m, idx) => {
    const pts = (m[pointsKey] || []).map(p => `${(padL + p[0] * pw).toFixed(1)},${(padT + ph - p[1] * ph).toFixed(1)}`).join(' ');
    const sw = m.role === 'Champion' ? 2.6 : 1.7;
    lines += `<polyline points="${pts}" fill="none" stroke="${m.color}" stroke-width="${sw}" />`;
    if (pointsKey === 'calibration_points') {
      (m[pointsKey] || []).forEach(p => {
        lines += `<circle cx="${(padL + p[0] * pw).toFixed(1)}" cy="${(padT + ph - p[1] * ph).toFixed(1)}" r="2.8" fill="${m.color}" />`;
      });
    }
    const ly = padT + ph - 48 + idx * 16;
    const lx = padL + pw - 195;
    legend += `<line x1="${lx}" y1="${ly}" x2="${lx + 16}" y2="${ly}" stroke="${m.color}" stroke-width="2.4" />`;
    legend += `<text x="${lx + 22}" y="${ly + 4}" fill="#0f172a" font-size="11" font-weight="${m.role === 'Champion' ? '700' : '500'}">${m.role}: ${m.name.split(' (')[0]}</text>`;
  });

  const legendBg = `<rect x="${padL + pw - 203}" y="${padT + ph - 62}" width="196" height="54" rx="4" fill="#ffffff" fill-opacity="0.92" stroke="#e2e8f0" stroke-width="1" />`;
  el.innerHTML = `<svg viewBox="0 0 ${w} ${h}" width="100%" height="100%" preserveAspectRatio="xMidYMid meet">${grid}${lines}${legendBg}${legend}</svg>`;
}

async function loadGovernance() {
  const res = await fetch('/api/governance');
  if (!res.ok) return;
  const g = await res.json();
  document.getElementById('gov-audit-ts').textContent =
    `Audited: ${g.generated_at_utc} · Holdout: ${g.dataset.test_rows.toLocaleString()} rows`;

  const roleBadge = {
    Champion: 'badge-approve',
    Challenger: 'badge-nurture',
    Baseline: 'badge-neutral',
  };
  document.querySelector('#gov-models-table tbody').innerHTML = g.models.map(m => {
    const sizeStr = m.size_kb >= 1024 ? `${(m.size_kb / 1024).toFixed(1)} MB` : `${m.size_kb.toFixed(1)} KB`;
    return `
      <tr>
        <td class="strong">${m.name}</td>
        <td><span class="badge-pill ${roleBadge[m.role] || 'badge-neutral'}">${m.role}</span></td>
        <td class="num strong">${m.roc_auc.toFixed(4)}</td>
        <td class="num">${m.accuracy_pct.toFixed(2)}%</td>
        <td class="num">${m.f1_score.toFixed(4)}</td>
        <td class="num">${m.brier_score.toFixed(4)}</td>
        <td class="num">${m.zero_cart_pred_pct.toFixed(2)}%</td>
        <td class="num">${m.train_sec.toFixed(2)}s</td>
        <td class="num">${sizeStr}</td>
      </tr>
    `;
  }).join('');

  renderCurveSvg('svg-roc-chart', g.models, 'roc_points', 'False Positive Rate (1 - Specificity)', 'True Positive Rate');
  renderCurveSvg('svg-cal-chart', g.models, 'calibration_points', 'Predicted Purchase Probability', 'Observed Conversion Rate');

  const maxImp = Math.max(...g.feature_importances.map(f => f.importance), 0.01);
  document.getElementById('gov-feat-bars').innerHTML = g.feature_importances.map(f => `
    <div class="metric-row">
      <div class="metric-name"><code>${f.feature}</code></div>
      <div class="metric-track"><div class="metric-bar" style="width:${Math.max(1.5, f.importance / maxImp * 100).toFixed(1)}%"></div></div>
      <div class="metric-rate">${f.importance.toFixed(4)}</div>
      <div class="metric-vol">perm. drop</div>
    </div>
  `).join('');
}

function renderStreamChart(history) {
  const box = document.getElementById('svg-stream-chart');
  if (!history || history.length === 0) {
    box.innerHTML = '<div style="color:var(--ink-muted);font-size:12px;padding-top:48px;text-align:center;">Collecting live 1-second throughput buckets...</div>';
    return;
  }
  const w = 620, h = 138, padL = 30, padR = 12, padT = 14, padB = 22;
  const plotW = w - padL - padR, plotH = h - padT - padB;
  const maxEv = Math.max(...history.map(d => d.events), 6);
  const slots = 24;
  const step = plotW / slots;
  const barW = Math.max(8, step * 0.58);
  const offset = slots - history.length;

  let grid = '';
  [0, Math.round(maxEv / 2), maxEv].forEach(t => {
    const y = padT + plotH - (t / maxEv) * plotH;
    grid += `<line x1="${padL}" y1="${y}" x2="${w - padR}" y2="${y}" stroke="#f1f5f9" stroke-width="1" />`;
    grid += `<text x="${padL - 6}" y="${y + 4}" text-anchor="end" fill="#64748b" font-size="10">${t}</text>`;
  });

  let bars = '';
  history.forEach((d, idx) => {
    const slotIdx = offset + idx;
    const x = padL + slotIdx * step + (step - barW) / 2;
    const hEv = Math.max(2, (d.events / maxEv) * plotH);
    const yEv = padT + plotH - hEv;
    bars += `<rect x="${x}" y="${yEv}" width="${barW}" height="${hEv}" rx="2" fill="#bfdbfe" />`;
    if (d.promos > 0) {
      const hPr = Math.max(2, (d.promos / maxEv) * plotH);
      bars += `<rect x="${x}" y="${padT + plotH - hPr}" width="${barW}" height="${hPr}" rx="2" fill="#047857" />`;
    }
    if (idx === history.length - 1 || idx === 0 || idx === Math.floor(history.length / 2)) {
      bars += `<text x="${x + barW / 2}" y="${h - 5}" text-anchor="middle" fill="#64748b" font-size="10">${d.t}</text>`;
    }
  });
  box.innerHTML = `<svg viewBox="0 0 ${w} ${h}" width="100%" height="100%" preserveAspectRatio="xMidYMid meet">${grid}${bars}</svg>`;
}

function applyStreamSnapshot(s) {
  streamRunningState = s.running;
  document.getElementById('tab-stream-dot').style.background = s.running ? 'var(--emerald)' : 'var(--amber)';
  document.getElementById('btn-stream-toggle').textContent = s.running ? 'Pause Stream' : 'Resume Stream';
  document.getElementById('st-state-label').textContent = s.running ? `Live · ${s.target_rate}/sec` : 'Paused';

  document.getElementById('st-total').textContent = s.total_events.toLocaleString();
  document.getElementById('st-rate-foot').textContent = `Target rate: ${s.target_rate} events/sec across 4 partitions`;
  document.getElementById('st-windows').textContent = s.active_sessions.toLocaleString();
  document.getElementById('st-promos').textContent = s.decisions.approve_promo.toLocaleString();
  document.getElementById('st-inc-rev').textContent = `+$${s.incremental_rev_usd.toFixed(2)}`;
  document.getElementById('st-held').textContent = s.decisions.hold_margin.toLocaleString();
  document.getElementById('st-saved').textContent = `Protected: $${s.margin_saved_usd.toFixed(2)} gross margin`;
  document.getElementById('st-lat').textContent = `${s.p95_latency_ms.toFixed(1)} ms`;

  renderStreamChart(s.history);

  const pTotal = Math.max(1, s.partition_counts.reduce((a, b) => a + b, 0));
  document.getElementById('st-partitions').innerHTML = s.partition_counts.map((cnt, idx) => `
    <div class="part-box">
      <div class="part-title">Partition P-${idx}</div>
      <div class="part-val">${cnt.toLocaleString()} <span style="font-size:11px;font-weight:500;color:var(--ink-muted);">(${(cnt / pTotal * 100).toFixed(0)}%)</span></div>
    </div>
  `).join('');

  const totalDec = Math.max(1, Object.values(s.decisions).reduce((a, b) => a + b, 0));
  const decItems = [
    {label: 'Approve 10% Promo', count: s.decisions.approve_promo},
    {label: 'Hold Margin (VIP)', count: s.decisions.hold_margin},
    {label: 'Standard Nurture', count: s.decisions.nurture},
    {label: 'Suppress Discount', count: s.decisions.suppress_empty},
  ];
  document.getElementById('st-decisions-bars').innerHTML = decItems.map(d => {
    const pct = (d.count / totalDec * 100);
    return `
      <div class="metric-row">
        <div class="metric-name">${d.label}</div>
        <div class="metric-track"><div class="metric-bar" style="width:${pct.toFixed(1)}%"></div></div>
        <div class="metric-rate">${pct.toFixed(1)}%</div>
        <div class="metric-vol">${d.count.toLocaleString()} ev.</div>
      </div>
    `;
  }).join('');

  const badgeMap = {
    approve_promo: 'badge-approve',
    hold_margin: 'badge-hold',
    nurture: 'badge-nurture',
    suppress_empty: 'badge-neutral',
  };
  const tbody = document.querySelector('#st-feed-table tbody');
  tbody.innerHTML = s.events.map(ev => {
    const dSign = ev.net_rev_delta >= 0 ? '+' : '-';
    const dColor = ev.net_rev_delta > 3 ? 'color:var(--emerald);font-weight:600;' : (ev.net_rev_delta < -2 ? 'color:var(--amber);' : '');
    return `
      <tr>
        <td class="strong">#${ev.event_seq}</td>
        <td>${ev.timestamp}</td>
        <td><code>P-${ev.partition}</code></td>
        <td>${ev.session_id}</td>
        <td>${ev.country} &middot; ${ev.tier}</td>
        <td>${ev.event_type}</td>
        <td class="num">${ev.items_in_cart} ($${ev.cart_value_usd.toFixed(0)})</td>
        <td class="num">${ev.prob_no_pct.toFixed(1)}% &rarr; ${ev.prob_yes_pct.toFixed(1)}%</td>
        <td class="num" style="${dColor}">${dSign}$${Math.abs(ev.net_rev_delta).toFixed(2)}</td>
        <td><span class="badge-pill ${badgeMap[ev.decision_code] || 'badge-neutral'}">${ev.decision_label}</span></td>
        <td class="num">${ev.latency_ms.toFixed(1)} ms</td>
      </tr>
    `;
  }).join('');
}

async function pollStream() {
  try {
    const res = await fetch('/api/stream');
    if (res.ok) applyStreamSnapshot(await res.json());
  } catch (e) {}
}

async function controlStream(action, rate=null) {
  const res = await fetch('/api/stream/control', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({action, rate})
  });
  if (res.ok) applyStreamSnapshot(await res.json());
}

function toggleStreamRun() {
  controlStream(streamRunningState ? 'pause' : 'resume');
}

function setStreamRate(val) {
  controlStream('rate', Number(val));
}

pollStream();
setInterval(() => {
  if (activeTabId === 'stream') pollStream();
}, 1000);
</script>
</body>
</html>
"""


class DashboardHandler(BaseHTTPRequestHandler):
    def _send_json(self, data: dict[str, Any], status: int = 200) -> None:
        body = json.dumps(data).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if self.path == "/" or self.path.startswith("/?"):
            svg_raw = (BASE_DIR / "docs" / "aws_bigdata_architecture.svg").read_text(encoding="utf-8")
            svg_responsive = svg_raw.replace(
                'width="1360" height="736"',
                'style="min-width:980px; width:100%; height:auto; display:block;"',
                1,
            )
            body = DASHBOARD_HTML.replace("<!-- __AWS_ARCH_SVG__ -->", svg_responsive).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif self.path == "/api/overview":
            self._send_json(get_bigdata_overview())
        elif self.path == "/api/governance":
            if BENCHMARK_PATH.exists():
                self._send_json(json.loads(BENCHMARK_PATH.read_text(encoding="utf-8")))
            else:
                self._send_json({"error": "Run 08_benchmark_models.py first"}, status=404)
        elif self.path == "/api/stream":
            self._send_json(STREAM_ENGINE.snapshot())
        elif self.path == "/architecture.svg":
            svg_path = BASE_DIR / "docs" / "aws_bigdata_architecture.svg"
            body = svg_path.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "image/svg+xml; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        else:
            self._send_json({"error": "Not found"}, status=404)

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        raw_body = self.rfile.read(length).decode("utf-8") if length > 0 else "{}"
        try:
            payload = json.loads(raw_body)
            if self.path == "/api/predict":
                self._send_json(predict_shopper(payload))
            elif self.path == "/api/sql":
                self._send_json(run_readonly_sql(str(payload.get("sql", ""))))
            elif self.path == "/api/stream/control":
                self._send_json(
                    STREAM_ENGINE.set_control(
                        action=str(payload.get("action", "")),
                        rate=payload.get("rate"),
                    )
                )
            else:
                self._send_json({"error": "Not found"}, status=404)
        except Exception as exc:
            self._send_json({"error": str(exc)}, status=400)

    def log_message(self, fmt: str, *args: Any) -> None:
        return


def main() -> None:
    STREAM_ENGINE.start_background(rate=3.0)
    ThreadingHTTPServer.allow_reuse_address = True
    server = ThreadingHTTPServer((HOST, PORT), DashboardHandler)
    print(f"CommerceIQ Executive Suite + Live Stream Engine running at http://{HOST}:{PORT}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.server_close()


if __name__ == "__main__":
    main()
