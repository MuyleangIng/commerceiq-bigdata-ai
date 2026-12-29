"""
STAGE 1: DATASET COLLECTION & GENERATION (The "Bronze" Raw Data Layer)
======================================================================
In real-world Big Data projects, data rarely comes in a single clean spreadsheet.
Instead, you collect data from multiple sources:
  1. Relational databases / CSV exports (e.g., Customer Profiles)
  2. High-volume event streams / JSON logs from web & mobile apps (Clickstream)

This script simulates collecting:
  - 10,000 user profiles -> saved as CSV (`data/raw/users.csv`)
  - 255,000 raw shopping session logs -> saved as NDJSON (`data/raw/clickstream_sessions.ndjson`)

To make this realistic, the raw stream intentionally includes real-world "messy data":
  - ~5,000 duplicate event logs (common in distributed networks when retries happen)
  - ~3% missing values (`null` time_on_site_sec when a browser tab crashes)
  - ~1% corrupted negative durations (clock sync glitches)
"""

from pathlib import Path
import time
import numpy as np
import pandas as pd


RAW_DIR = Path(__file__).parent / "data" / "raw"


def generate_users(rng: np.random.Generator, n_users: int = 10_000) -> pd.DataFrame:
    """Create a realistic table of registered customers."""
    user_ids = np.arange(1, n_users + 1)
    countries = rng.choice(
        ["US", "KR", "JP", "SG", "UK", "DE"],
        size=n_users,
        p=[0.35, 0.20, 0.15, 0.10, 0.10, 0.10],
    )
    membership_tiers = rng.choice(
        ["free", "silver", "gold"],
        size=n_users,
        p=[0.60, 0.28, 0.12],
    )
    account_age_days = rng.integers(1, 1500, size=n_users)

    return pd.DataFrame(
        {
            "user_id": user_ids,
            "country": countries,
            "membership_tier": membership_tiers,
            "account_age_days": account_age_days,
        }
    )


def generate_clickstream(
    rng: np.random.Generator, users_df: pd.DataFrame, n_sessions: int = 250_000
) -> pd.DataFrame:
    """Simulate high-volume web/app clickstream logs with realistic messy quirks."""
    sampled_user_idx = rng.integers(0, len(users_df), size=n_sessions)
    user_ids = users_df["user_id"].to_numpy()[sampled_user_idx]
    tiers = users_df["membership_tier"].to_numpy()[sampled_user_idx]

    devices = rng.choice(["mobile", "desktop", "tablet"], size=n_sessions, p=[0.58, 0.34, 0.08])
    traffic_sources = rng.choice(
        ["search", "social", "direct", "email", "ads"],
        size=n_sessions,
        p=[0.32, 0.24, 0.18, 0.14, 0.12],
    )

    pages_viewed = rng.poisson(lam=6.5, size=n_sessions) + 1
    time_on_site_sec = np.round(
        pages_viewed * rng.uniform(18.0, 55.0, size=n_sessions) + rng.normal(0, 20, size=n_sessions),
        1,
    )
    time_on_site_sec = np.clip(time_on_site_sec, 5.0, 3600.0)

    # Shoppers who view more pages are more likely to add items to cart
    cart_prob = np.clip(0.15 + 0.05 * pages_viewed, 0.1, 0.85)
    has_cart = rng.random(n_sessions) < cart_prob
    items_in_cart = np.where(has_cart, rng.integers(1, 9, size=n_sessions), 0)
    avg_price = rng.uniform(12.0, 120.0, size=n_sessions)
    cart_value_usd = np.round(items_in_cart * avg_price, 2)

    discount_applied = rng.choice([0, 1], size=n_sessions, p=[0.72, 0.28])

    # Realistic underlying purchase probability (what our AI model will try to learn!)
    logit = (
        -3.1
        + 0.48 * items_in_cart
        + 0.0022 * time_on_site_sec
        + 0.05 * pages_viewed
        + 0.75 * discount_applied
        + np.where(tiers == "gold", 0.85, np.where(tiers == "silver", 0.40, 0.0))
        + np.where(devices == "desktop", 0.25, 0.0)
        + np.where(traffic_sources == "email", 0.45, np.where(traffic_sources == "social", -0.25, 0.0))
        - 0.0012 * cart_value_usd  # Very expensive carts have slightly more hesitation
    )
    # Shoppers with 0 items in cart cannot purchase
    purchase_prob = np.where(items_in_cart > 0, 1.0 / (1.0 + np.exp(-logit)), 0.0)
    purchased = (rng.random(n_sessions) < purchase_prob).astype(int)

    df = pd.DataFrame(
        {
            "session_id": [f"sess_{i:06d}" for i in range(1, n_sessions + 1)],
            "user_id": user_ids,
            "device": devices,
            "traffic_source": traffic_sources,
            "pages_viewed": pages_viewed,
            "time_on_site_sec": time_on_site_sec,
            "items_in_cart": items_in_cart,
            "cart_value_usd": cart_value_usd,
            "discount_applied": discount_applied,
            "purchased": purchased,
        }
    )

    # --- Inject Realistic Big Data Messiness ---
    # 1. ~1% corrupted negative durations (sensor/clock glitch)
    corrupt_mask = rng.random(n_sessions) < 0.01
    df.loc[corrupt_mask, "time_on_site_sec"] = -99.0

    # 2. ~3% missing durations (browser closed abruptly -> null in JSON)
    missing_mask = (rng.random(n_sessions) < 0.03) & (~corrupt_mask)
    df.loc[missing_mask, "time_on_site_sec"] = np.nan

    # 3. ~5,000 duplicate logs (at-least-once network retry duplicates)
    duplicates = df.sample(n=5_000, random_state=42)
    messy_df = pd.concat([df, duplicates], ignore_index=True)
    messy_df = messy_df.sample(frac=1.0, random_state=42).reset_index(drop=True)
    return messy_df


def main() -> None:
    start = time.perf_counter()
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed=42)

    print("🚀 [Stage 1] Collecting & generating raw Big Data sources...")

    users_df = generate_users(rng, n_users=10_000)
    users_path = RAW_DIR / "users.csv"
    users_df.to_csv(users_path, index=False)

    sessions_df = generate_clickstream(rng, users_df, n_sessions=250_000)
    sessions_path = RAW_DIR / "clickstream_sessions.ndjson"
    sessions_df.to_json(sessions_path, orient="records", lines=True)

    elapsed = time.perf_counter() - start
    users_mb = users_path.stat().st_size / (1024 * 1024)
    sessions_mb = sessions_path.stat().st_size / (1024 * 1024)

    print(f"✅ Saved {len(users_df):,} customer profiles -> {users_path.name} ({users_mb:.2f} MB)")
    print(f"✅ Saved {len(sessions_df):,} raw event logs   -> {sessions_path.name} ({sessions_mb:.2f} MB)")
    print(f"⏱️  Collection completed in {elapsed:.2f}s")
    print("\nPeek at 2 raw NDJSON event records:")
    with open(sessions_path, "r", encoding="utf-8") as f:
        for _ in range(2):
            print("  ", f.readline().strip())


if __name__ == "__main__":
    main()
