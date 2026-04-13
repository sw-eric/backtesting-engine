"""
backtesting-engine/src
======================
This package contains all core modules for the vectorized backtesting framework.

Modules
-------
data_loader   : Downloads and preprocesses historical price data from Yahoo Finance.
strategies    : Constructs cross-sectional trading signals (momentum, mean reversion).
backtester    : Converts signals into portfolio returns, accounting for transaction costs.
performance   : Computes industry-standard risk/return metrics on a return series.
visualizer    : Produces charts: equity curves, drawdown, heatmaps, rolling Sharpe.
"""
