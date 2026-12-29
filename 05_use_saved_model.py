"""
HOW TO INSPECT & USE `models/purchase_ai_model.joblib`
======================================================
`.joblib` (and `.parquet`) files are binary files — if you click them in a code editor,
they look unreadable or say "binary file". That is completely normal!

Think of `purchase_ai_model.joblib` like a saved video-game file for your AI's brain:
you don't retrain on 200,000 rows every time a customer visits your website — instead,
your app loads `.joblib` in milliseconds and predicts right away!

Try editing `MY_SHOPPER` below and running:
    .venv/bin/python 05_use_saved_model.py
"""

from pathlib import Path
import joblib
import pandas as pd


MODEL_PATH = Path(__file__).parent / "models" / "purchase_ai_model.joblib"

# 👇 EDIT THESE VALUES TO TEST YOUR OWN CUSTOMER SCENARIO! 👇
MY_SHOPPER = {
    "country": "US",              # Try: "US", "KR", "JP", "SG", "UK", "DE"
    "membership_tier": "gold",    # Try: "free", "silver", "gold"
    "device": "desktop",          # Try: "mobile", "desktop", "tablet"
    "traffic_source": "email",    # Try: "search", "social", "direct", "email", "ads"
    "account_age_days": 400,
    "pages_viewed": 8,
    "time_on_site_sec": 280.0,
    "items_in_cart": 3,           # Try changing 3 -> 0 or 7!
    "cart_value_usd": 120.0,
    "discount_applied": 1,        # Try changing 1 (discount) -> 0 (no discount)!
    "sec_per_page": 35.0,
    "avg_item_price": 40.0,
    "user_total_sessions": 12,
}


def main() -> None:
    # 1. Load the saved binary AI model from disk
    ai_pipeline = joblib.load(MODEL_PATH)
    classifier = ai_pipeline.named_steps["classifier"]

    print("🧠 INSIDE `models/purchase_ai_model.joblib`:")
    print(f"   • Model Type        : {type(classifier).__name__}")
    print(f"   • Decision Trees    : {classifier.n_iter_} boosted trees")
    print(f"   • Input Features    : {len(MY_SHOPPER)} columns -> {list(MY_SHOPPER.keys())}")

    # 2. Predict purchase probability for MY_SHOPPER
    shopper_df = pd.DataFrame([MY_SHOPPER])
    prob = ai_pipeline.predict_proba(shopper_df)[0, 1]
    decision = "LIKELY TO BUY ✅" if prob >= 0.5 else "UNLIKELY TO BUY ❌ (Consider sending a coupon!)"

    print("\n🛒 PREDICTION FOR `MY_SHOPPER`:")
    print(f"   • Purchase Probability : {prob * 100:.1f}%")
    print(f"   • AI Recommendation    : {decision}")


if __name__ == "__main__":
    main()
