"""
data_loader.py
==============
Responsible for fetching and preparing historical equity price data.

This module uses the `yfinance` library to download adjusted closing prices
from Yahoo Finance for a user-supplied list of ticker symbols.  "Adjusted"
prices account for stock splits and dividends, which is critical for any
return calculation: without adjustments, a dividend payment would look like
a price drop, distorting the backtest.

The class also converts daily prices to monthly returns, which is the
frequency required by the Jegadeesh & Titman (1993) momentum strategy.

Typical usage
-------------
    from src.data_loader import DataLoader

    loader = DataLoader(
        tickers=['AAPL', 'MSFT', 'JPM'],
        start_date='2005-01-01',
        end_date='2023-12-31'
    )
    prices = loader.get_prices()
    monthly_returns = loader.get_monthly_returns()
"""

import yfinance as yf
import pandas as pd
import numpy as np


# ---------------------------------------------------------------------------
# Default universe: 40 large-cap US equities with long trading histories.
# Using large-caps reduces survivorship bias somewhat (they rarely delist),
# although a truly bias-free study would use point-in-time index membership.
# ---------------------------------------------------------------------------
DEFAULT_TICKERS = [
    'AAPL', 'MSFT', 'JPM',  'JNJ',  'XOM',  'GE',   'BAC',  'WMT',
    'PG',   'CVX',  'IBM',  'MRK',  'KO',   'PFE',  'T',    'VZ',
    'HD',   'MCD',  'MMM',  'CAT',  'BA',   'UNH',  'ABT',  'AMGN',
    'COST', 'TGT',  'FDX',  'UPS',  'LMT',  'RTX',  'GS',   'MS',
    'BLK',  'SCHW', 'AXP',  'USB',  'TFC',  'PNC',  'MET',  'PRU',
]


class DataLoader:
    """
    Downloads adjusted closing prices from Yahoo Finance and prepares
    monthly return data for use in the backtesting pipeline.

    Parameters
    ----------
    tickers : list of str, optional
        Ticker symbols to download.  Defaults to DEFAULT_TICKERS (40
        large-cap US equities).
    start_date : str
        First date of the data range in 'YYYY-MM-DD' format.
    end_date : str
        Last date of the data range in 'YYYY-MM-DD' format.

    Attributes
    ----------
    tickers : list of str
    start_date : str
    end_date : str
    _prices : pd.DataFrame or None
        Cached daily adjusted closing prices; populated on first access.
    """

    def __init__(
        self,
        tickers: list = None,
        start_date: str = '2005-01-01',
        end_date: str   = '2023-12-31',
    ):
        self.tickers    = tickers if tickers is not None else DEFAULT_TICKERS
        self.start_date = start_date
        self.end_date   = end_date
        self._prices    = None   # will be populated lazily on first call

        # Download immediately so the user sees progress at construction time
        self._download()

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _download(self):
        """
        Downloads adjusted closing prices from Yahoo Finance and stores
        them in self._prices.

        yfinance returns a DataFrame whose columns are a MultiIndex when
        multiple tickers are requested.  We extract only the 'Close'
        level (adjusted close for recent yfinance versions) and drop any
        tickers that have no data at all.
        """
        print(f"[DataLoader] Downloading data for {len(self.tickers)} tickers "
              f"from {self.start_date} to {self.end_date} ...")

        # auto_adjust=True means prices are already split/dividend-adjusted
        raw = yf.download(
            tickers    = self.tickers,
            start      = self.start_date,
            end        = self.end_date,
            auto_adjust= True,
            progress   = False,   # suppress yfinance's own progress bar
        )

        # yfinance returns a MultiIndex DataFrame when multiple tickers are
        # requested.  The top-level columns are OHLCV field names; we only
        # need 'Close'.
        if isinstance(raw.columns, pd.MultiIndex):
            prices = raw['Close']
        else:
            # Single-ticker edge case: column is just the ticker name
            prices = raw[['Close']]
            prices.columns = self.tickers[:1]

        # Drop columns where every value is NaN (ticker failed to download)
        prices = prices.dropna(axis=1, how='all')

        # Forward-fill small gaps (weekends, holidays already excluded by
        # yfinance, but there can be isolated NaNs for halted stocks)
        prices = prices.ffill()

        self._prices = prices

        n_downloaded = prices.shape[1]
        n_requested  = len(self.tickers)
        print(f"[DataLoader] Successfully downloaded {n_downloaded}/{n_requested} tickers.")

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def get_prices(self) -> pd.DataFrame:
        """
        Returns the full daily adjusted closing price DataFrame.

        Returns
        -------
        pd.DataFrame
            Shape (trading_days, n_tickers).  Index is a DatetimeIndex;
            columns are ticker symbols.
        """
        return self._prices.copy()

    def get_monthly_returns(self) -> pd.DataFrame:
        """
        Converts daily prices to end-of-month prices, then computes
        simple (arithmetic) monthly percentage returns.

        Resampling to month-end ('ME') means we take the last observed
        price in each calendar month.  This is the standard convention
        in academic momentum studies.

        Returns
        -------
        pd.DataFrame
            Shape (months, n_tickers).  Values are decimal returns
            (e.g. 0.05 means +5%).  The first row will be NaN because
            we need two months of prices to compute a return.
        """
        # Resample to last trading day of each month
        monthly_prices = self._prices.resample('ME').last()

        # pct_change() computes (P_t - P_{t-1}) / P_{t-1} row-wise
        monthly_returns = monthly_prices.pct_change()

        # Drop the very first row (all NaN — no prior month to compare to)
        monthly_returns = monthly_returns.iloc[1:]

        return monthly_returns

    def get_universe_size(self) -> int:
        """
        Returns the number of tickers that were successfully downloaded.

        Returns
        -------
        int
            Number of columns in the price DataFrame (successful downloads).
        """
        return self._prices.shape[1]
