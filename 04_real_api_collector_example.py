"""
BONUS: HOW TO COLLECT REAL DATASETS FROM LIVE PUBLIC APIs
=========================================================
When you want to collect your own real-world dataset from the internet (e.g., weather,
crypto/stock prices, open government portals, GitHub events), follow these 3 golden rules:
  1. Fetch in pages/batches and respect rate limits (`time.sleep`).
  2. Save the EXACT raw JSON response first ("Bronze Layer") so you never lose data if
     your cleaning script has a bug.
  3. Convert to Parquet with DuckDB/Pandas for fast analytics & AI!

Run this script anytime you have internet access:
    .venv/bin/python 04_real_api_collector_example.py
"""

import json
from pathlib import Path
import urllib.request
import duckdb


OUT_PATH = Path(__file__).parent / "data" / "raw" / "open_meteo_tokyo_hourly.ndjson"


def collect_weather_dataset() -> None:
    # Free Open-Meteo API (no API key required!) - Hourly temperature & wind in Tokyo
    url = (
        "https://api.open-meteo.com/v1/forecast?"
        "latitude=35.6895&longitude=139.6917"
        "&hourly=temperature_2m,relative_humidity_2m,wind_speed_10m"
        "&past_days=14&forecast_days=3"
    )
    print("🌐 Fetching real-world weather time-series from Open-Meteo API...")
    req = urllib.request.Request(url, headers={"User-Agent": "BigData-Beginner-Lab/1.0"})
    with urllib.request.urlopen(req, timeout=15) as resp:
        payload = json.loads(resp.read().decode("utf-8"))

    hourly = payload["hourly"]
    rows = [
        {
            "timestamp": t,
            "temperature_c": temp,
            "humidity_pct": hum,
            "wind_kmh": wind,
        }
        for t, temp, hum, wind in zip(
            hourly["time"],
            hourly["temperature_2m"],
            hourly["relative_humidity_2m"],
            hourly["wind_speed_10m"],
        )
    ]

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")

    print(f"✅ Collected {len(rows)} hourly weather records -> {OUT_PATH.name}")

    # Query immediately with DuckDB SQL!
    summary = duckdb.sql(
        f"""
        SELECT
            COUNT(*) AS hours_collected,
            ROUND(MIN(temperature_c), 1) AS min_temp_c,
            ROUND(AVG(temperature_c), 1) AS avg_temp_c,
            ROUND(MAX(temperature_c), 1) AS max_temp_c
        FROM read_json_auto('{OUT_PATH.as_posix()}')
        """
    ).df()
    print("\n📊 Instant DuckDB Summary:")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    collect_weather_dataset()
