import json
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.ensemble import GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_absolute_percentage_error


# ============================================================
# PATHS
# ============================================================

# train_predict.py is inside:
# part-3/scripts/
#
# parent.parent gives:
# part-3/

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_FILE = BASE_DIR / "data" / "sp500_stocks.csv"
OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_FILE = OUTPUT_DIR / "stock_data.json"


# ============================================================
# CHECK DATA FILE
# ============================================================

if not DATA_FILE.exists():
    print("ERROR: Dataset not found.")
    print(f"Expected location:\n{DATA_FILE}")
    raise SystemExit(1)

print("=" * 60)
print("STOCK PRICE PREDICTION")
print("=" * 60)

print(f"\nLoading dataset:")
print(DATA_FILE)


# ============================================================
# LOAD DATA
# ============================================================

try:
    df = pd.read_csv(DATA_FILE)
except Exception as e:
    print(f"\nERROR: Could not load CSV file.")
    print(e)
    raise SystemExit(1)

print(f"Dataset loaded successfully.")
print(f"Total rows: {len(df):,}")


# ============================================================
# CHECK REQUIRED COLUMNS
# ============================================================

required_columns = [
    "date",
    "symbol",
    "close"
]

missing_columns = [
    column
    for column in required_columns
    if column not in df.columns
]

if missing_columns:
    print("\nERROR: Missing required columns:")
    print(", ".join(missing_columns))
    raise SystemExit(1)


# ============================================================
# DATA CLEANING
# ============================================================

df["date"] = pd.to_datetime(
    df["date"],
    errors="coerce"
)

df["close"] = pd.to_numeric(
    df["close"],
    errors="coerce"
)

df = df.dropna(
    subset=["date", "symbol", "close"]
)

df = df.sort_values(
    ["symbol", "date"]
).reset_index(drop=True)


# ============================================================
# SELECT AAPL
# ============================================================

stock = df[
    df["symbol"] == "AAPL"
].copy()

if stock.empty:
    print("\nERROR: AAPL data was not found.")
    print("Available symbols:")
    print(df["symbol"].unique()[:20])
    raise SystemExit(1)

print(f"AAPL rows: {len(stock):,}")


# ============================================================
# FEATURE ENGINEERING
# ============================================================

print("\nCreating features...")


# Returns
for lag in [1, 2, 3, 5, 10, 20]:
    stock[f"ret{lag}"] = (
        stock["close"].pct_change(lag)
    )


# Volatility
stock["vol5"] = (
    stock["close"]
    .pct_change()
    .rolling(5)
    .std()
)

stock["vol20"] = (
    stock["close"]
    .pct_change()
    .rolling(20)
    .std()
)


# Moving averages
stock["ma5_ratio"] = (
    stock["close"]
    / stock["close"].rolling(5).mean()
    - 1
)

stock["ma20_ratio"] = (
    stock["close"]
    / stock["close"].rolling(20).mean()
    - 1
)


# ============================================================
# RSI
# ============================================================

delta = stock["close"].diff()

gain = (
    delta
    .clip(lower=0)
    .rolling(14)
    .mean()
)

loss = (
    (-delta)
    .clip(lower=0)
    .rolling(14)
    .mean()
)

stock["rsi"] = (
    100
    - 100 / (
        1 + gain / (loss + 1e-9)
    )
)


# ============================================================
# TARGET
# ============================================================

# Next-day return
stock["target_ret"] = (
    stock["close"]
    .pct_change()
    .shift(-1)
)


# Remove rows created by rolling calculations
stock = stock.dropna().reset_index(drop=True)


# ============================================================
# FEATURES
# ============================================================

FEATURES = [
    "ret1",
    "ret2",
    "ret3",
    "ret5",
    "ret10",
    "ret20",
    "vol5",
    "vol20",
    "ma5_ratio",
    "ma20_ratio",
    "rsi"
]


# ============================================================
# TRAIN / TEST SPLIT
# ============================================================

split = int(
    len(stock) * 0.80
)

X_train = stock[
    FEATURES
].values[:split]

X_test = stock[
    FEATURES
].values[split:]

y_train = stock[
    "target_ret"
].values[:split]

y_test = stock[
    "target_ret"
].values[split:]


print(f"\nTraining samples: {len(X_train):,}")
print(f"Testing samples:  {len(X_test):,}")


# ============================================================
# STANDARDIZATION
# ============================================================

scaler = StandardScaler()

X_train = scaler.fit_transform(
    X_train
)

X_test = scaler.transform(
    X_test
)


# ============================================================
# TRAIN MODEL
# ============================================================

print("\nTraining Gradient Boosting model...")

model = GradientBoostingRegressor(
    n_estimators=200,
    max_depth=4,
    learning_rate=0.05,
    subsample=0.8,
    random_state=42
)

model.fit(
    X_train,
    y_train
)

print("Model training completed.")


# ============================================================
# PREDICT RETURNS
# ============================================================

pred_ret = model.predict(
    X_test
)


# ============================================================
# CONVERT RETURNS TO PRICES
# ============================================================

# Current closing price corresponding to every test observation
current_close = stock[
    "close"
].values[split:]


# Predicted next-day closing price
pred_close = (
    current_close
    * (1 + pred_ret)
)


# Actual next-day closing price
#
# IMPORTANT:
# y_test is the actual next-day return for exactly
# the same observations used in X_test.
#
# This guarantees:
#
# len(pred_close) == len(actual_next_close)

actual_next_close = (
    current_close
    * (1 + y_test)
)


# ============================================================
# SAFETY CHECK
# ============================================================

if len(pred_close) != len(actual_next_close):
    print("\nERROR: Prediction and actual data lengths do not match.")
    print(f"Predicted: {len(pred_close)}")
    print(f"Actual:    {len(actual_next_close)}")
    raise SystemExit(1)


# ============================================================
# EVALUATION
# ============================================================

r2 = r2_score(
    actual_next_close,
    pred_close
)

mape = mean_absolute_percentage_error(
    actual_next_close,
    pred_close
) * 100


# ============================================================
# RESULTS
# ============================================================

print("\n" + "=" * 60)
print("MODEL RESULTS")
print("=" * 60)

print(f"Stock:              AAPL")
print(f"Total AAPL rows:    {len(stock):,}")
print(f"Training samples:   {len(X_train):,}")
print(f"Testing samples:    {len(X_test):,}")
print(f"R² Score:           {r2:.4f}")
print(f"MAPE:               {mape:.2f}%")

print("=" * 60)


# ============================================================
# CREATE JSON OUTPUT
# ============================================================

print("\nCreating JSON output...")


test_dates = stock[
    "date"
].values[split:]


results = []

for i in range(len(pred_close)):

    results.append({
        "date": pd.Timestamp(
            test_dates[i]
        ).strftime("%Y-%m-%d"),

        "symbol": "AAPL",

        "actual_close": round(
            float(actual_next_close[i]),
            4
        ),

        "predicted_close": round(
            float(pred_close[i]),
            4
        ),

        "actual_return": round(
            float(y_test[i]),
            6
        ),

        "predicted_return": round(
            float(pred_ret[i]),
            6
        )
    })


# ============================================================
# JSON STRUCTURE
# ============================================================

output_data = {
    "stock": "AAPL",

    "model": {
        "name": "GradientBoostingRegressor",
        "n_estimators": 200,
        "max_depth": 4,
        "learning_rate": 0.05,
        "subsample": 0.8,
        "random_state": 42
    },

    "metrics": {
        "r2": round(
            float(r2),
            6
        ),

        "mape": round(
            float(mape),
            4
        )
    },

    "dataset": {
        "total_rows": int(len(df)),
        "aapl_rows": int(len(stock)),
        "training_samples": int(len(X_train)),
        "testing_samples": int(len(X_test))
    },

    "predictions": results
}


# ============================================================
# SAVE JSON
# ============================================================

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

try:

    with open(
        OUTPUT_FILE,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            output_data,
            file,
            indent=2
        )

except Exception as e:

    print("\nERROR: Could not create JSON output.")
    print(e)
    raise SystemExit(1)


# ============================================================
# FINISHED
# ============================================================

print(f"\nJSON saved successfully:")
print(OUTPUT_FILE)

print("\n" + "=" * 60)
print("PIPELINE COMPLETED SUCCESSFULLY")
print("=" * 60)