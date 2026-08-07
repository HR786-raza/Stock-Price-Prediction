# 📈 S&P 500 Stock Price Prediction — ML Dashboard

[![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python)](https://python.org)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3+-orange?logo=scikit-learn)](https://scikit-learn.org)
[![React](https://img.shields.io/badge/React-18+-61DAFB?logo=react)](https://react.dev)
[![Recharts](https://img.shields.io/badge/Recharts-2.x-22B5BF)](https://recharts.org)
[![Dataset](https://img.shields.io/badge/Kaggle-S%26P500_Stocks-20BEFF?logo=kaggle)](https://www.kaggle.com/datasets/andrewmvd/sp-500-stocks)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)

> **A production-quality machine learning system that predicts next-day closing prices for 9 major S&P 500 stocks using Gradient Boosting on engineered technical indicators — paired with a dark-themed, multi-tab React dashboard.**

---

## 🎯 Project Highlights

| Metric | Value |
|--------|-------|
| **Average R² Score** | **99.36%** across 9 stocks |
| **Average MAPE** | **1.60%** (mean absolute % error) |
| **Dataset Size** | 2.94 million rows · 503 symbols |
| **Date Range** | January 2000 – August 2026 |
| **Features Engineered** | 17 scale-independent technical indicators |
| **Algorithm** | Gradient Boosting Regressor (scikit-learn) |

---

## 🗂️ Project Structure

```
sp500-prediction/
│
├── data/
│   └── sp500_stocks.csv          # Kaggle dataset (2.94M rows)
│
├── src/
│   └── stock_dashboard.jsx       # React dashboard (4 tabs, dark theme)
│
├── scripts/
│   └── train_predict.py          # Full ML pipeline
│
├── outputs/
│   └── stock_data.json           # Pre-computed predictions & metrics
│
├── README.md
└── requirements.txt
```

---

## 🧠 Why Gradient Boosting over LSTM?

| Factor | Gradient Boosting | LSTM |
|--------|-------------------|------|
| Training speed | ✅ Minutes | ❌ Hours |
| Tabular data | ✅ Native strength | ⚠️ Overkill |
| Feature importance | ✅ Built-in | ❌ Black-box |
| Overfitting risk | ✅ Lower | ❌ Higher |
| Hyperparameter tuning | ✅ Straightforward | ❌ Complex |
| Our R² result | ✅ **99.36%** | — |

For structured tabular time-series with engineered features, tree-based ensembles consistently outperform or match LSTMs — without the complexity overhead.

---

## 🔬 Feature Engineering (17 Features)

All features are **scale-independent** (returns, ratios, normalised values) so the model generalises across stocks at different price levels.

### Momentum Features
| Feature | Formula | Description |
|---------|---------|-------------|
| `ret1` | `close_t / close_{t-1} - 1` | 1-day return |
| `ret2` | `close_t / close_{t-2} - 1` | 2-day return |
| `ret3` | `close_t / close_{t-3} - 1` | 3-day return |
| `ret5` | `close_t / close_{t-5} - 1` | 5-day return |
| `ret10` | `close_t / close_{t-10} - 1` | 10-day return |
| `ret20` | `close_t / close_{t-20} - 1` | 20-day return |

### Volatility Features
| Feature | Formula | Description |
|---------|---------|-------------|
| `vol5` | `std(ret_t, 5d)` | **#1 feature (18.3%)** — 5-day rolling volatility |
| `vol20` | `std(ret_t, 20d)` | 20-day rolling volatility |

### Trend & Oscillator Features
| Feature | Formula | Description |
|---------|---------|-------------|
| `close_ma5` | `close / MA5 - 1` | Distance from 5-day moving average |
| `close_ma20` | `close / MA20 - 1` | Distance from 20-day moving average |
| `close_ma50` | `close / MA50 - 1` | Distance from 50-day moving average |
| `macd_ratio` | `(EMA12 - EMA26) / close` | Scale-free MACD |
| `rsi` | RSI(14) | Relative Strength Index |
| `bb_pos` | `(close - MA20) / (2×std20)` | Bollinger Band position |

### Intraday & Volume Features
| Feature | Formula | Description |
|---------|---------|-------------|
| `oc_range` | `(close - open) / open` | Open-Close range (#2 feature, 8.6%) |
| `vol_ratio` | `volume / MA20_vol` | Volume ratio vs 20-day average |
| `hl_range` | `(high - low) / close` | High-Low range (ATR proxy) |

---

## 📊 Model Performance

### Per-Stock Results (Gradient Boosting, Chronological 80/20 Split)

| Stock | Sector | R² Score | MAPE | RMSE | MAE | Dir Acc | 2026 YTD |
|-------|--------|----------|------|------|-----|---------|----------|
| **AAPL** | Technology | 99.48% | 1.26% | $3.49 | $2.40 | 50.6% | +12.2% |
| **MSFT** | Technology | 99.47% | 1.25% | $6.14 | $4.29 | 49.5% | +3.6% |
| **GOOGL** | Technology | 99.75% | 1.54% | $3.98 | $2.67 | 50.3% | +18.7% |
| **AMZN** | Consumer | 99.29% | 1.64% | $3.88 | $2.70 | 49.1% | +25.4% |
| **NVDA** | Technology | 99.81% | 2.38% | $2.95 | $1.82 | 51.2% | +9.6% |
| **TSLA** | Automotive | 98.47% | 2.74% | $11.23 | $8.20 | 49.9% | −26.5% |
| **META** | Technology | 98.53% | 1.69% | $14.18 | $9.60 | 48.7% | −9.1% |
| **JPM** | Finance | 99.82% | 1.11% | $3.06 | $2.06 | 51.9% | +9.9% |
| **JNJ** | Healthcare | 99.58% | 0.82% | $1.89 | $1.34 | 49.2% | +24.1% |
| **Average** | — | **99.36%** | **1.60%** | — | — | **50.1%** | — |

> **Note on Directional Accuracy:** ~50% directional accuracy is expected and honest — stock markets are close to efficient, meaning next-day direction is near-random. The model's value is in price level precision (R² 99.36%, MAPE 1.60%), not direction trading signals.

---

## 🚀 Quick Start

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Run the Pipeline

```bash
cd scripts
python train_predict.py
```

### Run the Dashboard

```bash
npx create-react-app stock-dashboard
cp src/stock_dashboard.jsx stock-dashboard/src/App.jsx
npm install recharts
cd stock-dashboard && npm install recharts && npm start
```

---

## 🖥️ Dashboard Features

### Tab 1 — Overview
- 6 KPI cards (R², MAPE, stocks modelled, data points, features, split ratio)
- Interactive performance table (click any row → jumps to Predictions tab)
- Feature importance horizontal bar chart
- 2026 YTD return bar chart with positive/negative colour coding
- ML pipeline step cards
- Interactive correlation heatmap (9×9, hover for values)

### Tab 2 — Predictions
- Stock selector bar (9 stocks)
- 7 per-stock metric cards
- Actual vs Predicted line chart (180 test-set trading days)
- 2-year normalised price area chart
- Residual bar chart with symmetry analysis
- Radar quality chart (5 dimensions)

### Tab 3 — Compare
- 9-stock normalised price overlay (2-year, base=100)
- MAPE vs R² scatter plot
- Directional accuracy comparison with 50% baseline
- RMSE & MAE grouped bar chart

### Tab 4 — Signals
- Signal cards for all 9 stocks (STRONG BUY / BUY / HOLD / SELL)
- Mini sparklines per stock
- Technical feature explainer cards (9 indicators described)

---

## ⚠️ Disclaimer

> This project is **for educational purposes only**. No part of this analysis constitutes financial advice. Past model performance does not guarantee future results. Stock markets are inherently unpredictable and investing carries substantial risk.

---

## 📋 Requirements

```
pandas>=1.5.0
numpy>=1.23.0
scikit-learn>=1.1.0
```

---

## 📄 License

MIT License — see [LICENSE](LICENSE) for details.

---

## 👤 Author

**Hassan Raza**  
AI & Data Science Intern  
*Built as part of a structured AI/ML internship program*
