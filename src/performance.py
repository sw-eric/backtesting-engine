"""
performance.py
==============
Computes industry-standard risk and return metrics for a strategy's monthly
return series.

Metric Glossary (Plain English)
--------------------------------
Annualized Return
    If you invested $1 and compounded returns every month for the full period,
    what single annual growth rate would give you the same ending wealth?
    Geometric (compound) annualization is used, not arithmetic average.

Annualized Volatility
    The standard deviation of monthly returns, scaled up to a yearly figure.
    Higher volatility means larger swings — both up and down.

Sharpe Ratio
    "Return per unit of risk."  Specifically: (annualized return − risk-free
    rate) / annualized volatility.  A Sharpe of 1.0 is considered good; above
    1.5 is excellent; below 0.5 is poor.  The risk-free rate represents what
    you could earn with no risk (e.g., T-bills).

Sortino Ratio
    Like Sharpe, but only penalizes downside volatility (returns below the
    risk-free rate).  More appropriate for strategies with asymmetric return
    distributions (e.g., strategies that have many small wins and rare large
    losses).

Maximum Drawdown
    The largest peak-to-trough decline in the cumulative equity curve.
    If your portfolio grew from $1 to $2 and then fell to $1.50, the drawdown
    is -25%.  This captures the worst loss an investor would have experienced.

Calmar Ratio
    Annualized return divided by the absolute value of maximum drawdown.
    A Calmar above 0.5 is considered reasonable; above 1.0 is strong.

Win Rate
    The percentage of months in which the strategy made money.  Even a
    strategy with a high Sharpe ratio can have a win rate below 50% if the
    winning months are much larger than the losing months.

Typical usage
-------------
    from src.performance import PerformanceAnalyzer

    pa = PerformanceAnalyzer(net_returns_series, periods_per_year=12)
    print(pa.summary())
"""

import pandas as pd
import numpy as np


class PerformanceAnalyzer:
    """
    Calculates risk/return metrics for a return series.

    Parameters
    ----------
    returns_series : pd.Series
        Monthly (or other periodic) returns as decimals.
        E.g., 0.05 means +5% that period.
    benchmark_returns : pd.Series, optional
        Benchmark returns (e.g., S&P 500) for relative comparison.
        Not yet used in current metrics but included for future extension.
    periods_per_year : int
        Number of return observations per calendar year.
        Use 12 for monthly returns, 252 for daily returns.
    """

    def __init__(
        self,
        returns_series: pd.Series,
        benchmark_returns: pd.Series = None,
        periods_per_year: int = 12,
    ):
        # Drop NaN returns (can occur at start of series before signal warms up)
        self.returns          = returns_series.dropna()
        self.benchmark        = benchmark_returns
        self.periods_per_year = periods_per_year

    # ------------------------------------------------------------------
    # Individual metrics
    # ------------------------------------------------------------------

    def annualized_return(self) -> float:
        """
        Computes the geometric (compound) annualized return.

        Formula: (product of (1 + r_t))^(periods_per_year / T) - 1
        where T is the total number of periods.

        Geometric annualization is correct for compounding; using a simple
        arithmetic average would overstate returns for volatile series.

        Returns
        -------
        float
            Annualized return as a decimal (e.g., 0.10 = 10% per year).
        """
        n = len(self.returns)
        if n == 0:
            return np.nan

        # Compound all monthly returns together
        total_return = (1 + self.returns).prod()

        # Raise to the power of (periods_per_year / n) to annualize
        ann_return = total_return ** (self.periods_per_year / n) - 1

        return ann_return

    def annualized_volatility(self) -> float:
        """
        Computes annualized return volatility (standard deviation).

        Formula: std(monthly returns) * sqrt(periods_per_year)

        Multiplying by sqrt(12) converts monthly volatility to annual
        volatility under the assumption that returns are independent
        (no autocorrelation).

        Returns
        -------
        float
            Annualized volatility as a decimal.
        """
        monthly_std = self.returns.std()

        # Scale to annual: multiply by sqrt of number of periods per year
        ann_vol = monthly_std * np.sqrt(self.periods_per_year)

        return ann_vol

    def sharpe_ratio(self, risk_free_rate: float = 0.04) -> float:
        """
        Computes the annualized Sharpe ratio.

        Formula: (Annualized Return − Risk-Free Rate) / Annualized Volatility

        Parameters
        ----------
        risk_free_rate : float
            Annual risk-free rate as a decimal.  Default 0.04 (4%).
            This represents a T-bill or money-market rate.

        Returns
        -------
        float
            Sharpe ratio.  Higher is better.  Unitless.
        """
        excess_return = self.annualized_return() - risk_free_rate
        vol           = self.annualized_volatility()

        if vol == 0:
            return np.nan

        return excess_return / vol

    def sortino_ratio(self, risk_free_rate: float = 0.04) -> float:
        """
        Computes the annualized Sortino ratio.

        Like the Sharpe ratio, but the denominator uses only downside
        deviation — returns below the monthly risk-free rate threshold.

        This is a better metric than Sharpe for asymmetric strategies,
        since upside volatility should not penalize a strategy.

        Parameters
        ----------
        risk_free_rate : float
            Annual risk-free rate as a decimal.

        Returns
        -------
        float
            Sortino ratio.  Higher is better.
        """
        # Convert annual risk-free rate to a monthly equivalent threshold
        monthly_rf = (1 + risk_free_rate) ** (1 / self.periods_per_year) - 1

        # Only keep returns that are below the monthly risk-free rate
        downside_returns = self.returns[self.returns < monthly_rf]

        if len(downside_returns) == 0:
            return np.nan

        # Downside deviation: std of below-threshold returns, annualized
        downside_std = downside_returns.std() * np.sqrt(self.periods_per_year)

        if downside_std == 0:
            return np.nan

        excess_return = self.annualized_return() - risk_free_rate

        return excess_return / downside_std

    def max_drawdown(self) -> float:
        """
        Computes the maximum peak-to-trough drawdown of the equity curve.

        Steps:
        1. Build the cumulative equity curve (starting at $1).
        2. Compute the rolling maximum (the "high-water mark").
        3. Drawdown at each point = (current value / high-water mark) - 1.
        4. Maximum drawdown = the minimum (most negative) drawdown.

        Returns
        -------
        float
            Maximum drawdown as a negative decimal (e.g., -0.30 = -30%).
        """
        # Cumulative product of (1 + return) gives the growth of $1
        equity_curve = (1 + self.returns).cumprod()

        # Rolling maximum gives the highest level reached so far (peak)
        rolling_max = equity_curve.cummax()

        # Drawdown at each point: how far below the peak are we?
        drawdown = equity_curve / rolling_max - 1

        return drawdown.min()

    def calmar_ratio(self) -> float:
        """
        Computes the Calmar ratio.

        Formula: Annualized Return / |Maximum Drawdown|

        A Calmar ratio of 0.5 means you earn 0.5% per year for every 1%
        of maximum drawdown risk.  Higher is better.

        Returns
        -------
        float
            Calmar ratio.  Returns NaN if max drawdown is zero.
        """
        mdd = self.max_drawdown()

        if mdd == 0:
            return np.nan

        # abs(mdd) because max_drawdown() returns a negative number
        return self.annualized_return() / abs(mdd)

    def win_rate(self) -> float:
        """
        Computes the fraction of periods with positive returns.

        Returns
        -------
        float
            Win rate in [0, 1].  E.g., 0.55 means 55% of months positive.
        """
        positive_months = (self.returns > 0).sum()
        total_months    = len(self.returns)

        if total_months == 0:
            return np.nan

        return positive_months / total_months

    def average_monthly_return(self) -> float:
        """
        Computes the arithmetic mean of monthly returns.

        Note: this is the *arithmetic* mean, not the geometric mean.
        For annualizing, prefer annualized_return() which compounds properly.

        Returns
        -------
        float
            Average monthly return as a decimal.
        """
        return self.returns.mean()

    # ------------------------------------------------------------------
    # Summary report
    # ------------------------------------------------------------------

    def summary(self) -> dict:
        """
        Computes all metrics and returns them as a formatted dictionary.

        All values are rounded to 4 decimal places.  Return/volatility/
        drawdown metrics are also expressed as percentage strings for
        easy reading.

        Returns
        -------
        dict
            Keys are human-readable metric names; values are formatted strings
            (e.g., 'Annualized Return': '12.34%') or rounded floats.
        """
        ann_ret  = self.annualized_return()
        ann_vol  = self.annualized_volatility()
        sharpe   = self.sharpe_ratio()
        sortino  = self.sortino_ratio()
        mdd      = self.max_drawdown()
        calmar   = self.calmar_ratio()
        wr       = self.win_rate()
        avg_mo   = self.average_monthly_return()
        n_months = len(self.returns)

        return {
            'Annualized Return'     : f'{ann_ret * 100:.2f}%',
            'Annualized Volatility' : f'{ann_vol * 100:.2f}%',
            'Sharpe Ratio'          : round(sharpe,  4),
            'Sortino Ratio'         : round(sortino, 4),
            'Max Drawdown'          : f'{mdd * 100:.2f}%',
            'Calmar Ratio'          : round(calmar,  4),
            'Win Rate'              : f'{wr * 100:.1f}%',
            'Avg Monthly Return'    : f'{avg_mo * 100:.3f}%',
            'Number of Months'      : n_months,
        }
