"""
backtester.py
=============
Converts a matrix of portfolio weights and a matrix of asset returns into
a time series of portfolio returns, net of transaction costs.

The core idea is simple: if at month T you hold weight w_i in stock i, your
portfolio return is the weighted average of all stock returns that month.

    R_portfolio(T) = sum_i [ w_i(T) * r_i(T) ]

Transaction Costs
-----------------
Every time you change your position in a stock, you incur a cost.  We model
this as a fixed cost per unit of turnover, expressed in basis points (bps).
One basis point = 0.01%, so 10 bps = 0.10%.

Turnover at month T is the total absolute change in weights divided by 2:

    Turnover(T) = sum_i |w_i(T) - w_i(T-1)| / 2

Dividing by 2 avoids double-counting: buying 1% in one stock and selling 1%
in another is 1% of portfolio turnover, not 2%.

Typical usage
-------------
    from src.backtester import Backtester

    engine = Backtester(returns_df, positions_df, transaction_cost_bps=10)
    results = engine.run()
    net_returns = results['net_returns']
"""

import pandas as pd
import numpy as np


class Backtester:
    """
    Vectorized portfolio return calculator with transaction cost modeling.

    Parameters
    ----------
    returns_df : pd.DataFrame
        Monthly asset returns, shape (months, n_stocks).
        Produced by DataLoader.get_monthly_returns().
    positions_df : pd.DataFrame
        Monthly portfolio weights, shape (months, n_stocks).
        Produced by Strategies.long_short_positions().
        Must share the same index and columns as returns_df.
    transaction_cost_bps : int or float
        One-way transaction cost in basis points.
        10 bps (0.10%) is a conservative estimate for liquid large-cap equities.
        This is applied to *each side* of a trade (buy costs 10 bps, sell costs
        10 bps separately, captured through the turnover calculation).

    Attributes
    ----------
    returns_df : pd.DataFrame
    positions_df : pd.DataFrame
    transaction_cost_bps : float
    """

    def __init__(
        self,
        returns_df: pd.DataFrame,
        positions_df: pd.DataFrame,
        transaction_cost_bps: float = 10,
    ):
        # Align both DataFrames to the same index and columns before storing
        common_index   = returns_df.index.intersection(positions_df.index)
        common_columns = returns_df.columns.intersection(positions_df.columns)

        self.returns_df   = returns_df.loc[common_index, common_columns]
        self.positions_df = positions_df.loc[common_index, common_columns]

        # Store as float so basis-point math works without integer division
        self.transaction_cost_bps = float(transaction_cost_bps)

    # ------------------------------------------------------------------
    # Core calculations
    # ------------------------------------------------------------------

    def compute_portfolio_returns(self) -> pd.Series:
        """
        Computes the gross monthly portfolio return series.

        For each month T, the portfolio return is the dot product of the
        weight vector and the return vector across all stocks.

        This is a vectorized operation: multiplying two DataFrames element-
        wise and then summing across columns gives the weighted return for
        every month in a single pandas call — no Python loop required.

        Returns
        -------
        pd.Series
            Monthly gross portfolio returns.  Index matches returns_df.index.
        """
        # Element-wise multiply weights × returns, then sum across stocks
        # (axis=1 means sum across columns, i.e. across stocks for each month)
        gross_returns = (self.positions_df * self.returns_df).sum(axis=1)

        return gross_returns

    def compute_transaction_costs(self) -> pd.Series:
        """
        Computes the monthly transaction cost drag on the portfolio.

        Turnover formula:
            Turnover(T) = sum_i |w_i(T) - w_i(T-1)| / 2

        The /2 prevents double-counting: a full portfolio rebalance that moves
        every dollar from stocks A to stocks B is 100% turnover, not 200%.

        Cost formula:
            Cost(T) = Turnover(T) * (transaction_cost_bps / 10_000)

        The /10_000 converts basis points to a decimal fraction.
        (10 bps = 0.0010, meaning 0.10% cost per unit of turnover)

        Returns
        -------
        pd.Series
            Monthly transaction cost as a decimal fraction of portfolio value.
        """
        # diff() computes w(T) - w(T-1) for every stock and every month
        weight_changes = self.positions_df.diff()

        # abs() takes the absolute value; sum(axis=1) sums across stocks
        # Divide by 2 to avoid double-counting buys and sells
        turnover = weight_changes.abs().sum(axis=1) / 2.0

        # Convert basis points to decimal: 10 bps → 0.001 (= 10 / 10,000)
        cost_per_unit_turnover = self.transaction_cost_bps / 10_000.0

        transaction_costs = turnover * cost_per_unit_turnover

        return transaction_costs

    def compute_net_returns(self) -> pd.Series:
        """
        Computes net monthly returns after subtracting transaction costs.

        Net return at month T = gross return(T) - transaction cost(T)

        This is a conservative (slightly inaccurate) approximation:
        technically costs are incurred at the *start* of the month when
        rebalancing occurs, but subtracting them from the same month's
        return is standard practice in academic backtesting.

        Returns
        -------
        pd.Series
            Monthly net portfolio returns.
        """
        gross   = self.compute_portfolio_returns()
        costs   = self.compute_transaction_costs()
        net     = gross - costs

        return net

    # ------------------------------------------------------------------
    # Main entry point
    # ------------------------------------------------------------------

    def run(self) -> dict:
        """
        Runs the full backtesting pipeline and returns all result series.

        Returns
        -------
        dict with keys:
            'gross_returns'      : pd.Series — monthly gross returns
            'transaction_costs'  : pd.Series — monthly cost drag
            'net_returns'        : pd.Series — monthly net returns
            'turnover'           : pd.Series — monthly portfolio turnover (0–1 scale)
        """
        gross_returns     = self.compute_portfolio_returns()
        transaction_costs = self.compute_transaction_costs()
        net_returns       = self.compute_net_returns()

        # Recompute turnover for reporting (same as inside compute_transaction_costs)
        weight_changes = self.positions_df.diff()
        turnover       = weight_changes.abs().sum(axis=1) / 2.0

        return {
            'gross_returns'    : gross_returns,
            'transaction_costs': transaction_costs,
            'net_returns'      : net_returns,
            'turnover'         : turnover,
        }
