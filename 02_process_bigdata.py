"""
STAGE 2: BIG DATA PROCESSING, CLEANING & ANALYTICS (Silver & Gold Layers)
=========================================================================
Why don't data engineers just open huge JSON/CSV files in Excel or basic loops?
  1. JSON & CSV are row-based text formats: slow to parse and bulky on disk.
  2. Real raw data is dirty (duplicates, nulls, corrupted values).

In this script, we use **DuckDB** (a fast analytical SQL engine used on laptops & servers,
sharing the same columnar concepts as Apache Spark, BigQuery, and Snowflake) + **Parquet**:
  1. Audit raw data quality across 255,000 JSON logs
  2. Deduplicate, filter corrupt records, impute missing values, and join with `users.csv`
  3. Engineer new features for AI (e.g., user lifetime session count, seconds per page)
  4. Save as compressed columnar **Parquet** (`data/processed/session_features.parquet`)
  5. Benchmark Raw NDJSON vs. Parquet size & query speed!
"""

from pathlib import Path
import time
import duckdb


BASE_DIR = Path(__file__).parent
RAW_SESSIONS = BASE_DIR / "data" / "raw" / "clickstream_sessions.ndjson"
RAW_USERS = BASE_DIR / "data" / "raw" / "users.csv"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
PARQUET_OUT = PROCESSED_DIR / "session_features.parquet"


def main() -> None:
    if not RAW_SESSIONS.exists() or not RAW_USERS.exists():
        raise FileNotFoundError("Raw data not found! Run `01_collect_data.py` first.")

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()

    print("🔍 [Stage 2] Auditing raw dataset quality with DuckDB SQL...")
    audit = con.execute(
        f"""
        SELECT
            COUNT(*) AS total_raw_rows,
            COUNT(*) - COUNT(DISTINCT session_id) AS duplicate_rows,
            COUNT(*) FILTER (WHERE time_on_site_sec IS NULL) AS missing_duration_rows,
            COUNT(*) FILTER (WHERE time_on_site_sec < 0) AS corrupt_negative_rows
        FROM read_json_auto('{RAW_SESSIONS.as_posix()}')
        """
    ).fetchone()

    print(f"   • Total raw JSON logs      : {audit[0]:,}")
    print(f"   • Duplicate retry logs     : {audit[1]:,}  (will deduplicate)")
    print(f"   • Missing durations (NULL) : {audit[2]:,}  (will impute with median)")
    print(f"   • Corrupt durations (< 0)  : {audit[3]:,}  (will remove)")

    print("\n⚙️  Running Big Data ETL (Clean -> Join -> Feature Engineering -> Parquet)...")
    etl_start = time.perf_counter()

    con.execute(
        f"""
        COPY (
            WITH deduplicated AS (
                -- Step A: Remove duplicate logs using a Window Function
                SELECT *
                FROM read_json_auto('{RAW_SESSIONS.as_posix()}')
                QUALIFY ROW_NUMBER() OVER (PARTITION BY session_id) = 1
            ),
            filtered AS (
                -- Step B: Filter out corrupted sensor/clock rows (< 0 seconds)
                SELECT *
                FROM deduplicated
                WHERE time_on_site_sec >= 0 OR time_on_site_sec IS NULL
            ),
            stats AS (
                -- Compute median time_on_site_sec to fill missing values cleanly
                SELECT MEDIAN(time_on_site_sec) AS median_time
                FROM filtered
            ),
            cleaned AS (
                SELECT
                    f.session_id,
                    f.user_id,
                    f.device,
                    f.traffic_source,
                    CAST(f.pages_viewed AS INTEGER) AS pages_viewed,
                    COALESCE(f.time_on_site_sec, s.median_time) AS time_on_site_sec,
                    CAST(f.items_in_cart AS INTEGER) AS items_in_cart,
                    f.cart_value_usd,
                    CAST(f.discount_applied AS INTEGER) AS discount_applied,
                    CAST(f.purchased AS INTEGER) AS purchased
                FROM filtered f
                CROSS JOIN stats s
            )
            -- Step C: Join with users CSV & engineer AI features across the whole dataset
            SELECT
                c.session_id,
                c.user_id,
                u.country,
                u.membership_tier,
                CAST(u.account_age_days AS INTEGER) AS account_age_days,
                c.device,
                c.traffic_source,
                c.pages_viewed,
                ROUND(c.time_on_site_sec, 1) AS time_on_site_sec,
                c.items_in_cart,
                ROUND(c.cart_value_usd, 2) AS cart_value_usd,
                c.discount_applied,
                -- Engineered Feature 1: Average seconds spent per page
                ROUND(c.time_on_site_sec / GREATEST(c.pages_viewed, 1), 2) AS sec_per_page,
                -- Engineered Feature 2: Average price per item in cart
                ROUND(
                    CASE WHEN c.items_in_cart > 0 THEN c.cart_value_usd / c.items_in_cart ELSE 0.0 END,
                    2
                ) AS avg_item_price,
                -- Engineered Feature 3: Total historical sessions for this user
                COUNT(*) OVER (PARTITION BY c.user_id) AS user_total_sessions,
                c.purchased
            FROM cleaned c
            JOIN read_csv_auto('{RAW_USERS.as_posix()}') u
              ON c.user_id = u.user_id
        ) TO '{PARQUET_OUT.as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD);
        """
    )
    etl_elapsed = time.perf_counter() - etl_start

    clean_count = con.execute(f"SELECT COUNT(*) FROM '{PARQUET_OUT.as_posix()}'").fetchone()[0]
    raw_mb = RAW_SESSIONS.stat().st_size / (1024 * 1024)
    parquet_mb = PARQUET_OUT.stat().st_size / (1024 * 1024)

    # Benchmark query speed: NDJSON vs Parquet
    t0 = time.perf_counter()
    con.execute(
        f"SELECT device, AVG(cart_value_usd) FROM read_json_auto('{RAW_SESSIONS.as_posix()}') GROUP BY device"
    ).fetchall()
    json_ms = (time.perf_counter() - t0) * 1000

    t0 = time.perf_counter()
    con.execute(
        f"SELECT device, AVG(cart_value_usd) FROM '{PARQUET_OUT.as_posix()}' GROUP BY device"
    ).fetchall()
    parquet_ms = (time.perf_counter() - t0) * 1000

    print(f"✅ Clean Parquet table saved -> {PARQUET_OUT.name} ({clean_count:,} clean rows in {etl_elapsed:.2f}s)")
    print("\n📊 BIG DATA FORMAT BENCHMARK (Why Columnar Parquet Matters!):")
    print(f"   • Storage Size : Raw NDJSON = {raw_mb:.2f} MB  -->  Parquet = {parquet_mb:.2f} MB ({raw_mb / parquet_mb:.1f}x smaller!)")
    print(f"   • Query Speed  : Raw NDJSON = {json_ms:.1f} ms  -->  Parquet = {parquet_ms:.1f} ms ({json_ms / max(parquet_ms, 0.01):.1f}x faster!)")

    print("\n📈 BUSINESS INSIGHTS FROM CLEANED BIG DATA (Conversion Rate by Membership Tier):")
    insights = con.execute(
        f"""
        SELECT
            membership_tier,
            COUNT(*) AS sessions,
            ROUND(100.0 * AVG(purchased), 2) AS conversion_rate_pct,
            ROUND(AVG(cart_value_usd), 2) AS avg_cart_usd
        FROM '{PARQUET_OUT.as_posix()}'
        GROUP BY membership_tier
        ORDER BY conversion_rate_pct DESC
        """
    ).df()
    print(insights.to_string(index=False))


if __name__ == "__main__":
    main()
