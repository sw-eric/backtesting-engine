"""
visualizer.py
=============
Produces publication-quality charts for the backtesting results.

Four chart types are provided:

1. Equity Curves
   Side-by-side gross and net cumulative return curves.  Shows the impact
   of transaction costs over time.

2. Drawdown Chart
   Rolling drawdown of net returns with the area below zero filled in red.
   Visually shows the worst periods for the strategy.

3. Monthly Returns Heatmap
   A calendar grid (year × month) color-coded green/red.  Common in
   quantitative finance reports; lets you spot seasonal patterns and
   crisis periods at a glance.

4. Rolling Sharpe Ratio
   The Sharpe ratio computed over a trailing 24-month window.  Useful for
   detecting whether a strategy's edge is stable or decaying over time.

Typical usage
-------------
    from src.visualizer import Visualizer

    viz = Visualizer(gross_returns, net_returns, transaction_costs, turnover)
    viz.plot_all(output_dir='outputs/')
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import seaborn as sns


# ---------------------------------------------------------------------------
# Global style defaults — applied once when the module is imported
# ---------------------------------------------------------------------------
plt.rcParams.update({
    'figure.facecolor' : 'white',
    'axes.facecolor'   : '#f9f9f9',
    'axes.grid'        : True,
    'grid.color'       : 'white',
    'grid.linewidth'   : 0.8,
    'font.family'      : 'sans-serif',
    'axes.spines.top'  : False,
    'axes.spines.right': False,
})


class Visualizer:
    """
    Generates and optionally saves all performance charts.

    Parameters
    ----------
    gross_returns : pd.Series
        Monthly gross portfolio returns (before transaction costs).
    net_returns : pd.Series
        Monthly net portfolio returns (after transaction costs).
    transaction_costs : pd.Series
        Monthly transaction cost drag (decimal fraction).
    turnover : pd.Series
        Monthly portfolio turnover (decimal fraction, e.g. 0.3 = 30%).
    """

    def __init__(
        self,
        gross_returns: pd.Series,
        net_returns: pd.Series,
        transaction_costs: pd.Series,
        turnover: pd.Series,
    ):
        self.gross_returns     = gross_returns.dropna()
        self.net_returns       = net_returns.dropna()
        self.transaction_costs = transaction_costs.dropna()
        self.turnover          = turnover.dropna()

    # ------------------------------------------------------------------
    # Helper
    # ------------------------------------------------------------------

    @staticmethod
    def _equity_curve(returns: pd.Series) -> pd.Series:
        """Converts a return series to a cumulative equity curve starting at $1."""
        return (1 + returns).cumprod()

    # ------------------------------------------------------------------
    # Individual plots
    # ------------------------------------------------------------------

    def plot_equity_curves(self, save_path: str = None):
        """
        Plots gross and net cumulative equity curves on the same axes.

        The gap between the two lines represents the cumulative drag from
        transaction costs — wider gaps indicate higher turnover or cost.

        Parameters
        ----------
        save_path : str, optional
            Full file path (including .png extension) to save the figure.
            If None, the figure is shown interactively.
        """
        gross_curve = self._equity_curve(self.gross_returns)
        net_curve   = self._equity_curve(self.net_returns)

        fig, ax = plt.subplots(figsize=(12, 5))

        ax.plot(gross_curve.index, gross_curve.values,
                label='Gross Returns', color='steelblue', linewidth=1.8)
        ax.plot(net_curve.index, net_curve.values,
                label='Net Returns (after costs)', color='darkorange',
                linewidth=1.8, linestyle='--')

        # Fill the gap between gross and net to highlight cost impact
        ax.fill_between(gross_curve.index, gross_curve.values, net_curve.values,
                        alpha=0.15, color='gray', label='Transaction Cost Drag')

        ax.set_title('Cumulative Equity Curve: Gross vs. Net Returns',
                     fontsize=14, fontweight='bold', pad=12)
        ax.set_xlabel('Date')
        ax.set_ylabel('Portfolio Value ($1 invested)')
        ax.legend(loc='upper left', framealpha=0.9)
        ax.yaxis.set_major_formatter(mtick.FuncFormatter(lambda x, _: f'${x:.2f}'))

        plt.tight_layout()
        self._save_or_show(fig, save_path)

    def plot_drawdown(self, save_path: str = None):
        """
        Plots the rolling drawdown of net returns over time.

        Drawdown at time T = (equity_curve[T] / max(equity_curve[0..T])) - 1

        The area below zero is filled in red to make drawdown periods visually
        prominent.  This chart is often called a "drawdown profile."

        Parameters
        ----------
        save_path : str, optional
            File path to save PNG.  Shows interactively if None.
        """
        equity_curve = self._equity_curve(self.net_returns)
        rolling_max  = equity_curve.cummax()           # high-water mark
        drawdown     = equity_curve / rolling_max - 1  # negative values

        fig, ax = plt.subplots(figsize=(12, 4))

        ax.plot(drawdown.index, drawdown.values * 100,
                color='crimson', linewidth=1.2, label='Drawdown')

        # Fill area between 0 and the drawdown line (all red below zero)
        ax.fill_between(drawdown.index, drawdown.values * 100, 0,
                        where=(drawdown.values < 0),
                        color='crimson', alpha=0.3)

        ax.axhline(0, color='black', linewidth=0.8, linestyle='-')

        ax.set_title('Rolling Drawdown (Net Returns)', fontsize=14,
                     fontweight='bold', pad=12)
        ax.set_xlabel('Date')
        ax.set_ylabel('Drawdown (%)')
        ax.yaxis.set_major_formatter(mtick.FuncFormatter(lambda x, _: f'{x:.0f}%'))

        plt.tight_layout()
        self._save_or_show(fig, save_path)

    def plot_monthly_returns_heatmap(self, save_path: str = None):
        """
        Plots a calendar heatmap of monthly net returns.

        The Y-axis is the year, the X-axis is the month (Jan–Dec).
        Green cells are positive months; red cells are negative months.
        This is a standard quant-finance report chart.

        Parameters
        ----------
        save_path : str, optional
            File path to save PNG.  Shows interactively if None.
        """
        ret = self.net_returns.copy()

        # Build a year × month pivot table of return values
        monthly_table = pd.DataFrame({
            'year' : ret.index.year,
            'month': ret.index.month,
            'ret'  : ret.values * 100,   # convert to percentage for display
        })
        pivot = monthly_table.pivot_table(
            index='year', columns='month', values='ret'
        )

        # Rename month numbers to 3-letter abbreviations for readability
        month_labels = ['Jan','Feb','Mar','Apr','May','Jun',
                        'Jul','Aug','Sep','Oct','Nov','Dec']
        pivot.columns = [month_labels[m - 1] for m in pivot.columns]

        fig, ax = plt.subplots(figsize=(14, max(4, len(pivot) * 0.45)))

        sns.heatmap(
            pivot,
            ax          = ax,
            cmap        = 'RdYlGn',   # red = negative, green = positive
            center      = 0,          # zero maps to yellow (neutral)
            annot       = True,       # show return value inside each cell
            fmt         = '.1f',      # one decimal place
            linewidths  = 0.5,
            linecolor   = 'white',
            cbar_kws    = {'label': 'Monthly Return (%)'},
        )

        ax.set_title('Monthly Returns Heatmap (Net, %)',
                     fontsize=14, fontweight='bold', pad=12)
        ax.set_xlabel('Month')
        ax.set_ylabel('Year')
        ax.tick_params(axis='x', rotation=0)
        ax.tick_params(axis='y', rotation=0)

        plt.tight_layout()
        self._save_or_show(fig, save_path)

    def plot_rolling_sharpe(self, window: int = 24, save_path: str = None):
        """
        Plots the rolling Sharpe ratio over time using a trailing window.

        A rolling Sharpe ratio lets you see whether the strategy's
        risk-adjusted performance is stable or drifting.  A declining
        rolling Sharpe may indicate a strategy that is losing its edge.

        Parameters
        ----------
        window : int
            Number of months in the rolling window.  Default 24 (2 years).
        save_path : str, optional
            File path to save PNG.  Shows interactively if None.
        """
        ret = self.net_returns.copy()

        # Rolling annualized return and volatility
        rolling_mean = ret.rolling(window).mean() * 12          # annualize mean
        rolling_std  = ret.rolling(window).std() * np.sqrt(12)  # annualize std

        # Risk-free rate assumed 4% annually
        rolling_sharpe = (rolling_mean - 0.04) / rolling_std

        fig, ax = plt.subplots(figsize=(12, 4))

        ax.plot(rolling_sharpe.index, rolling_sharpe.values,
                color='mediumseagreen', linewidth=1.8,
                label=f'{window}-Month Rolling Sharpe')

        # Reference line at Sharpe = 0
        ax.axhline(0, color='black', linewidth=0.8, linestyle='--', label='Sharpe = 0')

        # Reference line at Sharpe = 1 (often cited as "good")
        ax.axhline(1, color='steelblue', linewidth=0.8, linestyle=':',
                   label='Sharpe = 1.0 (reference)')

        ax.set_title(f'Rolling {window}-Month Sharpe Ratio (Net Returns)',
                     fontsize=14, fontweight='bold', pad=12)
        ax.set_xlabel('Date')
        ax.set_ylabel('Sharpe Ratio')
        ax.legend(loc='upper left', framealpha=0.9)

        plt.tight_layout()
        self._save_or_show(fig, save_path)

    # ------------------------------------------------------------------
    # Convenience wrapper
    # ------------------------------------------------------------------

    def plot_all(self, output_dir: str = 'outputs/'):
        """
        Generates and saves all four charts to the output directory.

        Creates the output directory if it does not already exist.

        Parameters
        ----------
        output_dir : str
            Path to the folder where PNG files will be saved.
        """
        os.makedirs(output_dir, exist_ok=True)

        charts = [
            ('equity_curves.png',          self.plot_equity_curves),
            ('drawdown.png',               self.plot_drawdown),
            ('monthly_returns_heatmap.png',self.plot_monthly_returns_heatmap),
            ('rolling_sharpe.png',         self.plot_rolling_sharpe),
        ]

        for filename, plot_fn in charts:
            path = os.path.join(output_dir, filename)
            plot_fn(save_path=path)
            print(f'[Visualizer] Saved: {path}')

    # ------------------------------------------------------------------
    # Private utility
    # ------------------------------------------------------------------

    @staticmethod
    def _save_or_show(fig: plt.Figure, save_path: str = None):
        """Saves the figure to disk or displays it, then closes it."""
        if save_path:
            fig.savefig(save_path, dpi=150, bbox_inches='tight')
        else:
            plt.show()
        plt.close(fig)   # release memory
