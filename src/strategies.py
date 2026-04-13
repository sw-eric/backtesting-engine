"""
strategies.py
=============
Constructs cross-sectional trading signals and portfolio position weights.

A "cross-sectional" signal ranks stocks against *each other* at every point
in time, rather than comparing a stock to its own history in isolation.
This is the foundation of the Jegadeesh & Titman (1993) momentum strategy:
every month, we rank all stocks by their past return and trade on relative
performance — buy the winners, short the losers.

Signal vs. Position
-------------------
A *signal* is a number (here, a percentile rank 0–1) indicating how
attractive each stock looks.  A *position* translates that signal into
actual portfolio weights — e.g., +1/N for longs, -1/N for shorts.

Lookahead Bias Warning
----------------------
Lookahead bias is the cardinal sin of backtesting.  It occurs when a model
uses information from the future to make trading decisions in the past,
making strategies look artificially profitable.  The fix is simple but
must be applied consistently: shift the signal forward by one period before
multiplying it by returns.  This ensures that a signal computed at time T
is only acted on at time T+1.  See the WARNING comment in each method.

Typical usage
-------------
    from src.strategies import Strategies

    signal = Strategies.momentum_signal(monthly_returns, lookback_months=12)
    positions = Strategies.long_short_positions(signal, top_pct=0.2)
"""

import pandas as pd
import numpy as np


class Strategies:
    """
    A collection of static signal-construction and position-sizing methods.

    All methods are @staticmethod so you can call them without instantiating
    the class:  Strategies.momentum_signal(returns_df)
    """

    # ------------------------------------------------------------------
    # Signal construction
    # ------------------------------------------------------------------

    @staticmethod
    def momentum_signal(
        returns_df: pd.DataFrame,
        lookback_months: int = 12,
        skip_months: int = 1,
    ) -> pd.DataFrame:
        """
        Constructs the Jegadeesh & Titman (1993) cross-sectional momentum
        signal.

        For each month T, the signal is each stock's cumulative return
        over the window [T - lookback_months, T - skip_months].  The
        most recent `skip_months` are excluded because short-term returns
        exhibit mean reversion (bid-ask bounce, microstructure noise).

        After computing the raw cumulative return, we rank stocks
        cross-sectionally using percentile ranks (0 = worst, 1 = best).

        Parameters
        ----------
        returns_df : pd.DataFrame
            Monthly return DataFrame, shape (months, n_stocks).
            Produced by DataLoader.get_monthly_returns().
        lookback_months : int
            How many months of history to include in the signal window.
            JT 1993 uses 12 months.
        skip_months : int
            How many of the most recent months to exclude.
            JT 1993 skips 1 month.

        Returns
        -------
        pd.DataFrame
            Percentile ranks, shape (months, n_stocks), values in [0, 1].
            The signal is already *shifted forward by 1 month* so it can
            be multiplied directly against returns without lookahead bias.
        """
        # ----------------------------------------------------------------
        # Step 1: Compute cumulative return over the lookback window,
        # excluding the most recent `skip_months`.
        #
        # (1 + r1) * (1 + r2) * ... - 1  is the compound return.
        # rolling().apply() slides a window of size `lookback_months`
        # across each stock's return series.
        # ----------------------------------------------------------------

        # Total window length = lookback + skip; we'll subtract the skip part
        window = lookback_months + skip_months

        def compound_return_excluding_skip(x):
            """Compound returns in x[:-skip_months], ignoring the last few."""
            # x is a 1-D numpy array of length `window`
            relevant = x[:-skip_months] if skip_months > 0 else x
            return np.prod(1 + relevant) - 1  # compound return formula

        # Apply the function over a rolling window for each stock (column)
        cum_returns = returns_df.rolling(window=window).apply(
            compound_return_excluding_skip, raw=True
        )

        # ----------------------------------------------------------------
        # Step 2: Cross-sectional rank at each month T.
        # pct_rank(axis=1) ranks across columns (stocks) at each row (month).
        # Values range from 0 (lowest return) to 1 (highest return).
        # ----------------------------------------------------------------
        ranks = cum_returns.rank(axis=1, pct=True)

        # ----------------------------------------------------------------
        # WARNING — LOOKAHEAD BIAS PREVENTION:
        # We shift the signal forward by 1 period.  This means the rank
        # computed using information available at end of month T will only
        # be used to set positions for month T+1.  If we did NOT shift,
        # we would be using month T's signal to trade in month T — implying
        # we somehow knew each stock's rank before the month ended.
        # ----------------------------------------------------------------
        ranks_shifted = ranks.shift(1)   # shift(1) moves data 1 row down

        return ranks_shifted

    @staticmethod
    def mean_reversion_signal(
        returns_df: pd.DataFrame,
        lookback_months: int = 1,
    ) -> pd.DataFrame:
        """
        Constructs a short-term mean reversion signal.

        The hypothesis is that stocks with the worst 1-month return will
        bounce back (revert toward the mean) the following month.  This is
        the opposite of momentum; it tends to work at short horizons (days
        to weeks) but is harder to profit from after transaction costs.

        Parameters
        ----------
        returns_df : pd.DataFrame
            Monthly return DataFrame, shape (months, n_stocks).
        lookback_months : int
            How many months to look back for the signal.  Default is 1
            (most recent month only).

        Returns
        -------
        pd.DataFrame
            Inverted percentile ranks, shape (months, n_stocks).
            High rank → recent loser → expected to revert upward.
            Already shifted forward by 1 period to prevent lookahead bias.
        """
        # Compute rolling average return over the lookback window
        recent_returns = returns_df.rolling(window=lookback_months).mean()

        # Rank cross-sectionally: high rank = high recent return
        ranks = recent_returns.rank(axis=1, pct=True)

        # INVERT: we want recent losers (low rank) to become high-signal stocks
        # Inversion formula: new_rank = 1 - old_rank
        inverted_ranks = 1.0 - ranks

        # WARNING — LOOKAHEAD BIAS PREVENTION (same logic as momentum_signal):
        # Shift forward 1 period so month-T signal drives month-T+1 trades.
        inverted_ranks_shifted = inverted_ranks.shift(1)

        return inverted_ranks_shifted

    # ------------------------------------------------------------------
    # Position construction
    # ------------------------------------------------------------------

    @staticmethod
    def long_short_positions(
        signal_df: pd.DataFrame,
        top_pct: float = 0.2,
        bottom_pct: float = 0.2,
    ) -> pd.DataFrame:
        """
        Converts a signal DataFrame into a long/short portfolio weight matrix.

        At each month:
        - Stocks in the top `top_pct` of signal → long (+1/N_long each)
        - Stocks in the bottom `bottom_pct` of signal → short (-1/N_short each)
        - All other stocks → weight 0

        The long book is normalised to sum to +1 (dollar-neutral long side)
        and the short book to -1 (dollar-neutral short side).  The combined
        portfolio is therefore dollar-neutral (zero net investment).

        Parameters
        ----------
        signal_df : pd.DataFrame
            Percentile rank signal, shape (months, n_stocks), values in [0,1].
            This should already be shifted (lookahead bias already removed).
        top_pct : float
            Fraction of the universe to place in the long book (default 0.2
            = top decile ... actually top quintile; use 0.1 for decile).
        bottom_pct : float
            Fraction of the universe to place in the short book (default 0.2).

        Returns
        -------
        pd.DataFrame
            Portfolio weights, same shape as signal_df.  Values are decimal
            weights; each row sums to approximately 0 (dollar-neutral).
        """
        # Initialise weights to zero for every stock every month
        positions = pd.DataFrame(
            0.0,
            index   = signal_df.index,
            columns = signal_df.columns,
        )

        for date in signal_df.index:
            row = signal_df.loc[date]

            # Drop NaN entries for this month (stocks not yet in universe)
            valid = row.dropna()

            if len(valid) == 0:
                continue  # no valid stocks this month — leave weights at 0

            # ----------------------------------------------------------
            # Identify long and short candidates using quantile thresholds.
            # quantile(1 - top_pct) gives the score cutoff above which a
            # stock lands in the top `top_pct` of the distribution.
            # ----------------------------------------------------------
            long_threshold  = valid.quantile(1.0 - top_pct)
            short_threshold = valid.quantile(bottom_pct)

            long_mask  = valid >= long_threshold   # top performers
            short_mask = valid <= short_threshold  # bottom performers

            # Edge case: ensure we don't accidentally assign a stock to both
            # books when thresholds overlap (can happen with very small universes)
            long_mask  = long_mask  & ~short_mask

            n_long  = long_mask.sum()
            n_short = short_mask.sum()

            # Equal-weight within each book; normalise to ±1
            if n_long > 0:
                positions.loc[date, long_mask.index[long_mask]]  =  1.0 / n_long
            if n_short > 0:
                positions.loc[date, short_mask.index[short_mask]] = -1.0 / n_short

        return positions
