# Vectorized Backtesting Engine

A professional-grade Python framework for backtesting cross-sectional equity trading strategies, built around the Jegadeesh & Titman (1993) momentum factor.

---

## What This Project Demonstrates

This project implements a rigorous systematic trading research pipeline: constructing cross-sectional signals that rank stocks against each other, backtesting those signals without lookahead bias, accounting for realistic transaction costs, and evaluating strategy performance using industry-standard risk/return metrics. The design mirrors how quantitative researchers and portfolio managers at hedge funds and asset managers evaluate factor strategies before deployment.

---

## Academic Foundation

**Jegadeesh, N. & Titman, S. (1993). "Returns to Buying Winners and Selling Losers: Implications for Stock Market Efficiency." *Journal of Finance*, 48(1), 65–91.**

Jegadeesh and Titman documented one of the most replicated anomalies in finance: stocks that performed well over the past 3–12 months tend to continue outperforming over the next 3–12 months, while past losers continue to underperform. They proposed that this "momentum" effect arises because markets underreact to firm-specific news, causing prices to drift gradually toward their fundamental values rather than adjusting instantly. The strategy — buy the top decile, short the bottom decile, rebalance monthly — generated approximately 1% per month in their original 1965–1989 sample, a finding so robust it has since been replicated across asset classes and geographies and is now considered one of the "factor zoo" pillars alongside value and size.

---

## Project Structure

```
backtesting-engine/
├── README.md                   # This file
├── requirements.txt            # Python dependencies
├── .gitignore                  # Files excluded from git
├── run.py                      # Main script — runs the full pipeline
│
├── src/
│   ├── __init__.py             # Makes src/ a Python package
│   ├── data_loader.py          # Downloads price data from Yahoo Finance
│   ├── strategies.py           # Builds momentum and mean-reversion signals
│   ├── backtester.py           # Computes portfolio returns and transaction costs
│   ├── performance.py          # Calculates Sharpe, drawdown, and other metrics
│   └── visualizer.py           # Generates equity curves, heatmaps, and charts
│
├── notebooks/
│   └── example_run.ipynb       # Interactive walkthrough with explanations
│
└── outputs/
    └── .gitkeep                # Placeholder; charts are saved here at runtime
```

---

## How to Install and Run

### Prerequisites
- Python 3.9 or higher ([download here](https://www.python.org/downloads/))
- Git ([download here](https://git-scm.com/downloads))
- A terminal (Terminal on Mac, Command Prompt or PowerShell on Windows)

---

### Step 1 — Clone the Repository

Open your terminal and run:

```bash
git clone https://github.com/YOUR_USERNAME/backtesting-engine.git
cd backtesting-engine
```

Replace `YOUR_USERNAME` with your GitHub username.

---

### Step 2 — Create a Virtual Environment

A virtual environment keeps this project's dependencies isolated from other Python projects on your computer.

**On Mac / Linux:**
```bash
python3 -m venv venv
source venv/bin/activate
```

**On Windows:**
```bash
python -m venv venv
venv\Scripts\activate
```

You should see `(venv)` appear at the start of your terminal prompt. This means the virtual environment is active.

---

### Step 3 — Install Dependencies

```bash
pip install -r requirements.txt
```

This installs pandas, numpy, yfinance, matplotlib, seaborn, scipy, and jupyter.
It may take 1–2 minutes.

---

### Step 4 — Run the Main Script

```bash
python run.py
```

The script will:
1. Download ~18 years of price data for 40 stocks (takes ~30–60 seconds)
2. Build momentum and mean-reversion signals
3. Run the backtest
4. Print performance metrics to the terminal
5. Save 4 charts to the `outputs/` folder

---

### Step 5 — View the Output Charts

After the script finishes, open the `outputs/` folder:

```
outputs/equity_curves.png           # Gross vs. net cumulative returns
outputs/drawdown.png                # Rolling drawdown profile
outputs/monthly_returns_heatmap.png # Calendar heatmap of monthly returns
outputs/rolling_sharpe.png          # 24-month rolling Sharpe ratio
```

---

### Step 6 — Explore the Jupyter Notebook

For an interactive, step-by-step walkthrough with explanations:

```bash
jupyter notebook
```

This opens a browser window. Navigate to `notebooks/example_run.ipynb` and click to open it.  
Run cells one at a time with **Shift + Enter**.

---

## Key Design Decisions

### 1. Vectorized Operations (No Python Loops)
All signal construction, position weighting, and return calculation use pandas/numpy operations that work on entire DataFrames at once. A naive implementation using Python `for` loops would be 100–1000x slower for large universes. Vectorization is the standard approach in production quant systems.

### 2. Lookahead Bias Prevention via Signal Shifting
Every signal is shifted forward by one period (`signal.shift(1)`) before being used to compute returns. This means the signal computed at end of month T can only affect positions entered at the start of month T+1 — matching how a real portfolio manager would operate. Failing to do this is one of the most common errors in amateur backtests and produces artificially inflated performance.

### 3. Transaction Cost Modeling via Turnover
Instead of ignoring costs (which flatters performance) or applying a flat monthly fee (which ignores actual trading activity), we compute *turnover* — the fraction of the portfolio that changes each month — and charge a per-unit cost in basis points. This correctly penalizes high-frequency rebalancing strategies more than low-turnover strategies.

---

## Sample Results

After running `python run.py`, you will see output similar to:

```
=================================================================
  STRATEGY COMPARISON SUMMARY
=================================================================

  Strategy                     Gross Sharpe  Net Sharpe  Ann. Ret (net)   Max DD  Avg Turnover
  --------------------------------------------------------------------------------------------
  Momentum (JT 1993)                   0.65        0.58          6.12%   -32.45%         42.3%
  Mean Reversion (1-month)             0.18        0.07          0.89%   -38.21%         51.7%

```

*(Actual results vary by date range and market conditions.)*

Key observations:
- Momentum earns a meaningful risk-adjusted premium (positive Sharpe) after costs.
- Mean reversion nearly disappears after transaction costs — high turnover erodes the edge.
- Maximum drawdown for momentum is typically large during momentum "crashes" (e.g., 2009 reversal after the financial crisis).

---

## Skills Demonstrated

- **Pandas vectorized operations** — signal construction and return calculation without loops
- **Financial data handling with yfinance** — downloading, adjusting, and resampling price data
- **Cross-sectional signal construction** — ranking stocks against each other, not against their own history
- **Lookahead bias prevention** — systematic use of `shift(1)` to align signal timing correctly
- **Transaction cost modeling** — turnover-based cost attribution
- **Performance attribution** — Sharpe, Sortino, drawdown, Calmar, win rate
- **Matplotlib/Seaborn visualization** — publication-quality charts including calendar heatmaps
- **Object-oriented Python** — clean, modular class design with full docstrings

---

## Limitations and Honest Caveats

Any quant researcher worth hiring will ask about these:

**Survivorship Bias**
The ticker list used here contains stocks that are large-cap *today*. Companies that went bankrupt or were delisted between 2005 and 2023 are not in the universe. This makes the backtest look better than it would have been in real time, because we implicitly avoid the worst losers. A production backtest would use a point-in-time index membership database (e.g., CRSP).

**Simplified Transaction Cost Model**
The 10 bps flat cost ignores: (a) bid-ask spreads that widen during volatile markets, (b) market impact — moving the price against yourself when placing large orders, and (c) borrow costs for short positions. All three are real costs that would reduce net performance.

**No Slippage Modeling**
We assume trades execute at the exact month-end closing price. In practice, if you're rebalancing a portfolio of dozens of stocks simultaneously, some trades will execute at worse prices.

**Data-Snooping / Parameter Mining Risk**
The parameters chosen here (12-month lookback, 1-month skip, top/bottom 20%) are directly from the original JT 1993 paper and are widely published. However, if you run this engine with many different parameter combinations and report only the best, you have data-snooped your way to an overfit result. Out-of-sample testing or paper trading is required to validate strategy robustness.

**Limited Universe**
40 stocks is a small universe for cross-sectional strategies. The original JT paper used all NYSE/AMEX stocks (~1,500–3,000). A larger, more representative universe would give more reliable signal and reduce concentration risk.
