"""
run.py
======
Main entry point for the vectorized backtesting engine.

What this script does
---------------------
1. Downloads 18+ years of adjusted closing price data for 40 large-cap
   US equities from Yahoo Finance (2005–2023).
2. Constructs two cross-sectional trading signals:
   a. Momentum  — buy the 12-month winners, short the 12-month losers
      (Jegadeesh & Titman 1993)
   b. Mean Reversion — buy the 1-month losers, short the 1-month winners
3. Converts each signal into a dollar-neutral long/short portfolio.
4. Runs a vectorized backtest with 10 bps one-way transaction costs.
5. Computes industry-standard performance metrics for each strategy.
6. Saves four publication-quality charts to the outputs/ directory.
7. Prints a formatted summary table to the terminal.

How to run
----------
    # Activate your virtual environment first (see README.md)
    python run.py

Output
------
    outputs/equity_curves.png
    outputs/drawdown.png
    outputs/monthly_returns_heatmap.png
    outputs/rolling_sharpe.png

Runtime: approximately 30–60 seconds (mostly data download time).
"""

import sys
import os

# Make sure Python can find the src/ package regardless of where this
# script is launched from
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.data_loader   import DataLoader
from src.strategies    import Strategies
from src.backtester    import Backtester
from src.performance   import PerformanceAnalyzer
from src.visualizer    import Visualizer

# ===========================================================================
# CONFIGURATION
# Adjust these settings to experiment with different strategy parameters.
# ===========================================================================
CONFIG = {
    # Date range for the backtest
    'START_DATE'           : '2005-01-01',
    'END_DATE'             : '2023-12-31',

    # Transaction cost in basis points (1 bp = 0.01%).
    # 10 bps is conservative for liquid large-cap equities in this era.
    'TRANSACTION_COST_BPS' : 10,

    # Momentum signal parameters (Jegadeesh & Titman 1993)
    'LOOKBACK_MONTHS'      : 12,   # use past 12 months of returns as signal
    'SKIP_MONTHS'          : 1,    # skip the most recent month (avoids reversal)

    # Portfolio construction
    'TOP_PCT'              : 0.20, # top 20% → long book
    'BOTTOM_PCT'           : 0.20, # bottom 20% → short book
}


# ===========================================================================
# PIPELINE
# ===========================================================================

def main():
    print("=" * 65)
    print("  VECTORIZED BACKTESTING ENGINE")
    print("  Jegadeesh & Titman (1993) Momentum + Mean Reversion")
    print("=" * 65)

    # -----------------------------------------------------------------------
    # Step 1: Download Data
    # -----------------------------------------------------------------------
    print("\n[1/5] Downloading market data ...")
    loader = DataLoader(
        start_date = CONFIG['START_DATE'],
        end_date   = CONFIG['END_DATE'],
    )
    monthly_returns = loader.get_monthly_returns()
    print(f"      Universe size : {loader.get_universe_size()} stocks")
    print(f"      Date range    : {monthly_returns.index[0].date()} → "
          f"{monthly_returns.index[-1].date()}")
    print(f"      Months of data: {len(monthly_returns)}")

    # -----------------------------------------------------------------------
    # Step 2: Construct Signals
    # -----------------------------------------------------------------------
    print("\n[2/5] Constructing trading signals ...")

    # --- Momentum signal (Jegadeesh & Titman 1993) ---
    momentum_signal = Strategies.momentum_signal(
        returns_df      = monthly_returns,
        lookback_months = CONFIG['LOOKBACK_MONTHS'],
        skip_months     = CONFIG['SKIP_MONTHS'],
    )

    # --- Mean reversion signal ---
    reversion_signal = Strategies.mean_reversion_signal(
        returns_df      = monthly_returns,
        lookback_months = 1,
    )
    print("      Signals computed and shifted (lookahead bias removed).")

    # -----------------------------------------------------------------------
    # Step 3: Construct Positions
    # -----------------------------------------------------------------------
    print("\n[3/5] Building long/short position matrices ...")

    momentum_positions = Strategies.long_short_positions(
        signal_df  = momentum_signal,
        top_pct    = CONFIG['TOP_PCT'],
        bottom_pct = CONFIG['BOTTOM_PCT'],
    )

    reversion_positions = Strategies.long_short_positions(
        signal_df  = reversion_signal,
        top_pct    = CONFIG['TOP_PCT'],
        bottom_pct = CONFIG['BOTTOM_PCT'],
    )
    print("      Positions normalized (long book = +1, short book = -1).")

    # -----------------------------------------------------------------------
    # Step 4: Run Backtests
    # -----------------------------------------------------------------------
    print("\n[4/5] Running backtests ...")

    # Momentum backtest
    mom_engine  = Backtester(monthly_returns, momentum_positions,
                             transaction_cost_bps=CONFIG['TRANSACTION_COST_BPS'])
    mom_results = mom_engine.run()

    # Mean reversion backtest
    rev_engine  = Backtester(monthly_returns, reversion_positions,
                             transaction_cost_bps=CONFIG['TRANSACTION_COST_BPS'])
    rev_results = rev_engine.run()

    print("      Backtests complete.")

    # -----------------------------------------------------------------------
    # Step 5: Compute Performance Metrics
    # -----------------------------------------------------------------------
    print("\n[5/5] Computing performance metrics ...")

    # Momentum — gross and net
    mom_gross_pa = PerformanceAnalyzer(mom_results['gross_returns'])
    mom_net_pa   = PerformanceAnalyzer(mom_results['net_returns'])

    # Mean reversion — gross and net
    rev_gross_pa = PerformanceAnalyzer(rev_results['gross_returns'])
    rev_net_pa   = PerformanceAnalyzer(rev_results['net_returns'])

    mom_gross_summary = mom_gross_pa.summary()
    mom_net_summary   = mom_net_pa.summary()
    rev_gross_summary = rev_gross_pa.summary()
    rev_net_summary   = rev_net_pa.summary()

    # -----------------------------------------------------------------------
    # Detailed metrics printout
    # -----------------------------------------------------------------------
    print("\n" + "=" * 65)
    print("  DETAILED PERFORMANCE METRICS")
    print("=" * 65)

    sections = [
        ("Momentum — GROSS",        mom_gross_summary),
        ("Momentum — NET (after costs)", mom_net_summary),
        ("Mean Reversion — GROSS",   rev_gross_summary),
        ("Mean Reversion — NET",     rev_net_summary),
    ]

    for title, metrics in sections:
        print(f"\n  {title}")
        print("  " + "-" * 40)
        for k, v in metrics.items():
            print(f"    {k:<30} {v}")

    # -----------------------------------------------------------------------
    # Compact summary table
    # -----------------------------------------------------------------------
    print("\n" + "=" * 65)
    print("  STRATEGY COMPARISON SUMMARY")
    print("=" * 65)

    # Helper: pull a numeric Sharpe from the summary dict
    def _sharpe(s): return s['Sharpe Ratio']
    def _ann_ret(s): return s['Annualized Return']
    def _mdd(s):    return s['Max Drawdown']

    # Average turnover for each strategy (monthly, as %)
    mom_avg_turnover = mom_results['turnover'].mean() * 100
    rev_avg_turnover = rev_results['turnover'].mean() * 100

    header = (f"{'Strategy':<28} {'Gross Sharpe':>12} {'Net Sharpe':>10} "
              f"{'Ann. Ret (net)':>14} {'Max DD':>10} {'Avg Turnover':>14}")
    print(f"\n  {header}")
    print("  " + "-" * 92)

    rows = [
        ("Momentum (JT 1993)",
         _sharpe(mom_gross_summary), _sharpe(mom_net_summary),
         _ann_ret(mom_net_summary),  _mdd(mom_net_summary),
         f"{mom_avg_turnover:.1f}%"),
        ("Mean Reversion (1-month)",
         _sharpe(rev_gross_summary), _sharpe(rev_net_summary),
         _ann_ret(rev_net_summary),  _mdd(rev_net_summary),
         f"{rev_avg_turnover:.1f}%"),
    ]

    for name, gs, ns, ar, mdd, to in rows:
        print(f"  {name:<28} {str(gs):>12} {str(ns):>10} "
              f"{str(ar):>14} {str(mdd):>10} {to:>14}")

    print()

    # -----------------------------------------------------------------------
    # Generate and save charts
    # -----------------------------------------------------------------------
    print("[Charts] Saving visualizations to outputs/ ...")

    viz = Visualizer(
        gross_returns     = mom_results['gross_returns'],
        net_returns       = mom_results['net_returns'],
        transaction_costs = mom_results['transaction_costs'],
        turnover          = mom_results['turnover'],
    )
    viz.plot_all(output_dir='outputs/')

    print("\n" + "=" * 65)
    print("  Done.  Charts saved to outputs/")
    print("  Open outputs/*.png to view results.")
    print("=" * 65 + "\n")


if __name__ == '__main__':
    main()
