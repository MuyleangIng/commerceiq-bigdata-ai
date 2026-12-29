"""
STAGE 3: AI / MACHINE LEARNING TRAINING & PREDICTION
====================================================
Now that our Big Data pipeline cleaned 250,000+ raw events into a structured Parquet
feature store (`data/processed/session_features.parquet`), we can train an AI model!

Goal:
  Predict the probability (0% to 100%) that a shopping session will result in a
  PURCHASE (`purchased = 1`), and discover which customer behaviors matter most.

Key AI Concepts Demonstrated:
  1. Features (X) vs. Target Label (y)
  2. Train / Test Split (80% for learning, 20% held out to test generalization)
  3. Preprocessing Pipeline (encoding categorical text + numeric features cleanly)
  4. Gradient Boosted Decision Trees (`HistGradientBoostingClassifier` - fast on Big Data!)
  5. Model Evaluation (Accuracy, ROC-AUC, Precision, Recall) & Feature Importance
  6. Actionable AI Inference: testing "What-If" discount scenarios on live shoppers!
"""

from pathlib import Path
import time
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder


BASE_DIR = Path(__file__).parent
PARQUET_IN = BASE_DIR / "data" / "processed" / "session_features.parquet"
MODEL_DIR = BASE_DIR / "models"
MODEL_OUT = MODEL_DIR / "purchase_ai_model.joblib"

CATEGORICAL_FEATURES = ["country", "membership_tier", "device", "traffic_source"]
NUMERIC_FEATURES = [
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


def main() -> None:
    if not PARQUET_IN.exists():
        raise FileNotFoundError("Processed Parquet not found! Run `02_process_bigdata.py` first.")

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    print("🤖 [Stage 3] Loading clean Big Data feature table from Parquet...")
    df = pd.read_parquet(PARQUET_IN)
    print(f"   • Loaded {len(df):,} rows and {len(CATEGORICAL_FEATURES) + len(NUMERIC_FEATURES)} features")

    X = df[CATEGORICAL_FEATURES + NUMERIC_FEATURES]
    y = df["purchased"]

    # Split 80% train, 20% test (stratified so purchase ratio is identical in both)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    print(f"   • Training set : {len(X_train):,} sessions")
    print(f"   • Testing set  : {len(X_test):,} unseen sessions")

    # Build a clean end-to-end preprocessing + AI model pipeline
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "cat",
                OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
                CATEGORICAL_FEATURES,
            ),
            ("num", "passthrough", NUMERIC_FEATURES),
        ]
    )

    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "classifier",
                HistGradientBoostingClassifier(
                    categorical_features=list(range(len(CATEGORICAL_FEATURES))),
                    max_iter=150,
                    learning_rate=0.08,
                    random_state=42,
                ),
            ),
        ]
    )

    print("\n🧠 Training Gradient Boosted AI Model on ~198,000 sessions...")
    t0 = time.perf_counter()
    model.fit(X_train, y_train)
    train_sec = time.perf_counter() - t0

    # Evaluate on unseen test sessions
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    acc = accuracy_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_prob)

    print(f"✅ Training finished in {train_sec:.2f}s!")
    print("\n🎯 AI MODEL PERFORMANCE ON UNSEEN TEST DATA:")
    print(f"   • Accuracy : {acc * 100:.2f}%")
    print(f"   • ROC-AUC  : {auc:.4f}  (0.5 = random guessing, 1.0 = perfect)")
    print("\nDetailed Classification Report:")
    print(classification_report(y_test, y_pred, target_names=["No Purchase (0)", "Purchased (1)"]))

    # Discover which features the AI relies on most (using a 5,000-row sample for fast permutation check)
    sample_X = X_test.sample(n=5_000, random_state=42)
    sample_y = y_test.loc[sample_X.index]
    perm = permutation_importance(model, sample_X, sample_y, n_repeats=5, random_state=42)
    importances = (
        pd.DataFrame(
            {
                "feature": CATEGORICAL_FEATURES + NUMERIC_FEATURES,
                "importance": perm.importances_mean,
            }
        )
        .sort_values("importance", ascending=False)
        .head(6)
    )
    print("🔑 TOP 6 DRIVERS OF CUSTOMER PURCHASE (Learned by AI):")
    for _, row in importances.iterrows():
        bar = "█" * max(1, int(row["importance"] * 120))
        print(f"   • {row['feature']:<20} {row['importance']:.4f}  {bar}")

    joblib.dump(model, MODEL_OUT)
    print(f"\n💾 Saved trained AI model -> {MODEL_OUT.relative_to(BASE_DIR)}")

    # --- Live AI Prediction & Actionable "What-If" Coupon Simulation ---
    print("\n🔮 LIVE AI PREDICTION DEMO (Real-Time Decision Making):")
    live_shoppers = pd.DataFrame(
        [
            {
                "label": "1) Casual Window Shopper (0 items in cart)",
                "country": "US",
                "membership_tier": "free",
                "device": "mobile",
                "traffic_source": "social",
                "account_age_days": 15,
                "pages_viewed": 3,
                "time_on_site_sec": 45.0,
                "items_in_cart": 0,
                "cart_value_usd": 0.0,
                "discount_applied": 0,
                "sec_per_page": 15.0,
                "avg_item_price": 0.0,
                "user_total_sessions": 2,
            },
            {
                "label": "2) Hesitant Shopper (4 items, NO discount yet)",
                "country": "KR",
                "membership_tier": "silver",
                "device": "mobile",
                "traffic_source": "search",
                "account_age_days": 320,
                "pages_viewed": 9,
                "time_on_site_sec": 310.0,
                "items_in_cart": 4,
                "cart_value_usd": 180.0,
                "discount_applied": 0,
                "sec_per_page": 34.4,
                "avg_item_price": 45.0,
                "user_total_sessions": 18,
            },
            {
                "label": "3) Same Hesitant Shopper IF we trigger a 10% Discount Coupon!",
                "country": "KR",
                "membership_tier": "silver",
                "device": "mobile",
                "traffic_source": "search",
                "account_age_days": 320,
                "pages_viewed": 9,
                "time_on_site_sec": 310.0,
                "items_in_cart": 4,
                "cart_value_usd": 162.0,
                "discount_applied": 1,
                "sec_per_page": 34.4,
                "avg_item_price": 40.5,
                "user_total_sessions": 18,
            },
        ]
    )

    probs = model.predict_proba(live_shoppers[CATEGORICAL_FEATURES + NUMERIC_FEATURES])[:, 1]
    for label, prob in zip(live_shoppers["label"], probs):
        print(f"   • {label:<62} -> Purchase Prob: {prob * 100:5.1f}%")


if __name__ == "__main__":
    main()
