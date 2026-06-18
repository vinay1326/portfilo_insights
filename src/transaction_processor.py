"""
Transaction Processor
=====================
Loads, validates, stores, and queries the financial transaction dataset.

Validation pipeline (applied in order):
  1.  Parse & coerce timestamps — drop unparseable rows
  2.  Remove weekend trades (NYSE is Mon–Fri only)
  3.  Remove NYSE-holiday trades (full 2022–2025 calendar hardcoded)
  4.  Remove trades outside market hours  (before 09:30 or after 16:00 ET)
  5.  Normalise and validate the action column (BUY / SELL only)
  6.  Drop rows with non-positive quantity or price
  7.  Drop exact duplicate rows
  8.  Flag potential wash trades (same trader/ticker/day, matching buy=sell qty)
  9.  Flag same-second duplicate trades (same trader fires twice in one second)
  10. Flag price-range anomalies per ticker (Z-score > 3 within each ticker)
  11. Flag trader activity imbalance (any trader with >2× the median trade count)

Every removal is counted and logged; every flag is stored in self.flags
so the dashboard can surface it.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from datetime import time
import logging

logger = logging.getLogger(__name__)

# ─── NYSE calendar ────────────────────────────────────────────────────────────
MARKET_OPEN  = time(9, 30)
MARKET_CLOSE = time(16, 0)          # trades AT 16:00:00 are still valid (closing cross)

# Full NYSE holiday schedule 2022–2025
# Sources: NYSE official calendar — federal holidays that fall on weekdays
NYSE_HOLIDAYS = pd.to_datetime([
    # ── 2022 ──
    "2022-01-17",  # MLK Day
    "2022-02-21",  # Presidents' Day
    "2022-04-15",  # Good Friday
    "2022-05-30",  # Memorial Day
    "2022-06-20",  # Juneteenth (observed)
    "2022-07-04",  # Independence Day
    "2022-09-05",  # Labor Day
    "2022-11-24",  # Thanksgiving
    "2022-12-26",  # Christmas (observed)
    # ── 2023 ──
    "2023-01-02",  # New Year's (observed)
    "2023-01-16",  # MLK Day
    "2023-02-20",  # Presidents' Day
    "2023-04-07",  # Good Friday
    "2023-05-29",  # Memorial Day
    "2023-06-19",  # Juneteenth
    "2023-07-04",  # Independence Day
    "2023-09-04",  # Labor Day
    "2023-11-23",  # Thanksgiving
    "2023-12-25",  # Christmas
    # ── 2024 ──
    "2024-01-01",  # New Year's Day
    "2024-01-15",  # MLK Day
    "2024-02-19",  # Presidents' Day
    "2024-03-29",  # Good Friday
    "2024-05-27",  # Memorial Day
    "2024-06-19",  # Juneteenth
    "2024-07-04",  # Independence Day
    "2024-09-02",  # Labor Day
    "2024-11-28",  # Thanksgiving
    "2024-12-25",  # Christmas
    # ── 2025 ──
    "2025-01-01",  # New Year's Day
    "2025-01-09",  # National Day of Mourning (Jimmy Carter)
    "2025-01-20",  # MLK Day / Inauguration Day
    "2025-02-17",  # Presidents' Day
    "2025-04-18",  # Good Friday
    "2025-05-26",  # Memorial Day
    "2025-06-19",  # Juneteenth
    "2025-07-04",  # Independence Day
    "2025-09-01",  # Labor Day
    "2025-11-27",  # Thanksgiving
    "2025-12-25",  # Christmas
])

# Known realistic price ranges for S&P 500 stocks (2022-2025 window)
# Prices outside these are flagged — NOT dropped — because prices in the dataset
# are synthetically realistic (min $19, max $525) and fit well inside these bounds.
PRICE_FLOOR =  1.0    # practically: no S&P 500 stock trades below $1
PRICE_CEILING = 700.0  # even highest-priced S&P 500 names stay below $700 in this window

# Wash-trade definition: same trader buys AND sells the same ticker on the same day
# with identical share quantities — a possible round-trip / tax-loss harvest.
WASH_TRADE_MIN_QTY = 10  # only flag if at least this many shares involved


class TransactionProcessor:
    """
    Core data engine for the Portfolio Insights Generator.

    Public attributes after .load():
        df          — cleaned, sorted DataFrame (287K+ rows)
        flags       — dict of DataFrames describing flagged-but-kept anomalies
        _issues     — list[str] of removal summaries (shown in dashboard sidebar)

    Retrieval methods  (all return a DataFrame slice):
        get_by_ticker(ticker)
        get_by_time_range(start, end)
        get_by_trader(trader_id)

    Analytics methods  (all return a DataFrame or dict):
        total_volume_per_ticker()
        net_position_per_ticker()
        most_active_traders()
        time_based_analysis()
        concentration_analysis(top_n)
        summary_stats()
        trader_behavior_analysis()
        yearly_comparison()
    """

    def __init__(self, parquet_path: str):
        self.parquet_path = Path(parquet_path)
        self.df: pd.DataFrame = pd.DataFrame()
        self.flags: dict[str, pd.DataFrame] = {}
        self._issues: list[str] = []

    # ══════════════════════════════════════════════════════════════════════════
    # Loading & Validation
    # ══════════════════════════════════════════════════════════════════════════

    def load(self) -> "TransactionProcessor":
        """
        Full pipeline:  read → validate+clean → sort → index → flag anomalies.
        Returns self so callers can chain:  proc = TransactionProcessor(path).load()
        """
        logger.info(f"Loading {self.parquet_path} …")
        raw = pd.read_parquet(self.parquet_path)
        logger.info(f"  Raw rows: {len(raw):,}")

        cleaned = self._validate_and_clean(raw)
        self.df = cleaned.sort_values("timestamp").reset_index(drop=True)
        self._build_indexes()
        self._detect_anomalies()

        logger.info(f"  Valid rows: {len(self.df):,}  |  flags: {len(self.flags)} categories")
        return self

    # ──────────────────────────────────────────────────────────────────────────
    # Step 1–7 : hard removals (bad data)
    # ──────────────────────────────────────────────────────────────────────────

    def _validate_and_clean(self, df: pd.DataFrame) -> pd.DataFrame:
        original_count = len(df)

        # ── 1. Parse timestamps ───────────────────────────────────────────────
        df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
        ts_nulls = df["timestamp"].isna().sum()
        if ts_nulls:
            self._log_removal(f"Unparseable timestamps", ts_nulls, original_count)
            df = df.dropna(subset=["timestamp"])

        # ── 2. Drop weekends ──────────────────────────────────────────────────
        # NYSE operates Monday–Friday only. dayofweek: 5=Sat, 6=Sun.
        weekends = df["timestamp"].dt.dayofweek >= 5
        if weekends.sum():
            self._log_removal("Weekend trades (NYSE closed Sat/Sun)", weekends.sum(), original_count)
            df = df[~weekends]

        # ── 3. Drop NYSE holidays ─────────────────────────────────────────────
        # Normalize to midnight so date comparison works regardless of time component.
        trade_dates = df["timestamp"].dt.normalize()
        on_holiday = trade_dates.isin(NYSE_HOLIDAYS)
        if on_holiday.sum():
            # Build a breakdown by holiday date for the report
            holiday_breakdown = (
                df.loc[on_holiday, "timestamp"]
                .dt.normalize()
                .dt.strftime("%Y-%m-%d")
                .value_counts()
                .sort_index()
                .to_dict()
            )
            self._log_removal(
                f"NYSE holiday trades ({len(holiday_breakdown)} distinct holidays)",
                on_holiday.sum(), original_count,
                detail=holiday_breakdown,
            )
            df = df[~on_holiday]

        # ── 4. Drop outside market hours ──────────────────────────────────────
        # NYSE core session: 09:30 – 16:00 ET inclusive.
        # Trades at exactly 16:00:00 (closing cross) are valid; > 16:00:00 are not.
        trade_time = df["timestamp"].dt.time
        outside = (trade_time < MARKET_OPEN) | (trade_time > MARKET_CLOSE)
        if outside.sum():
            before = (trade_time < MARKET_OPEN).sum()
            after  = (trade_time > MARKET_CLOSE).sum()
            self._log_removal(
                f"Outside-hours trades ({before} pre-open, {after} post-close)",
                outside.sum(), original_count,
            )
            df = df[~outside]

        # ── 5. Validate action field ──────────────────────────────────────────
        df["action"] = df["action"].str.strip().str.upper()
        bad_action = ~df["action"].isin({"BUY", "SELL"})
        if bad_action.sum():
            self._log_removal(
                f"Invalid action values (not BUY/SELL): "
                f"{df.loc[bad_action,'action'].unique().tolist()}",
                bad_action.sum(), original_count,
            )
            df = df[~bad_action]

        # ── 6. Validate numeric fields ────────────────────────────────────────
        for col in ("quantity", "price"):
            df[col] = pd.to_numeric(df[col], errors="coerce")

        bad_numeric = (
            df["quantity"].isna() | df["price"].isna() |
            (df["quantity"] <= 0)  | (df["price"] <= 0)
        )
        if bad_numeric.sum():
            self._log_removal(
                "Non-positive or non-numeric quantity/price",
                bad_numeric.sum(), original_count,
            )
            df = df[~bad_numeric]

        # ── Also flag prices outside realistic S&P 500 bounds ─────────────────
        # We do NOT drop these — they might be legitimate — but we note them.
        extreme_price = (df["price"] < PRICE_FLOOR) | (df["price"] > PRICE_CEILING)
        if extreme_price.sum():
            self._issues.append(
                f"⚠️  {extreme_price.sum()} trades with price outside "
                f"[${PRICE_FLOOR}, ${PRICE_CEILING}] range — kept, flagged"
            )

        # ── 7. Deduplicate ────────────────────────────────────────────────────
        dupes = df.duplicated()
        if dupes.sum():
            self._log_removal("Exact duplicate rows", dupes.sum(), original_count)
            df = df[~dupes]

        # ── Computed column ───────────────────────────────────────────────────
        df["dollar_volume"] = df["quantity"] * df["price"]

        # ── Summary ───────────────────────────────────────────────────────────
        removed = original_count - len(df)
        self._issues.append(
            f"Total removed: {removed:,} of {original_count:,} rows "
            f"({removed / original_count:.1%}) — {len(df):,} valid trades remain"
        )
        return df

    # ──────────────────────────────────────────────────────────────────────────
    # Steps 8–11 : soft flags (anomalies kept in data, surfaced for review)
    # ──────────────────────────────────────────────────────────────────────────

    def _detect_anomalies(self):
        """
        Run four anomaly-detection passes over the cleaned data.
        Results are stored in self.flags[<name>] as DataFrames.
        Nothing is removed here — these are signals for the analyst.
        """
        self._flag_wash_trades()
        self._flag_same_second_trades()
        self._flag_price_zscore_outliers()
        self._flag_trader_activity_outliers()

    def _flag_wash_trades(self):
        """
        Flag potential wash trades: a trader buys AND sells the same ticker
        on the same calendar day with exactly matching share quantities.

        This pattern can indicate:
          • Tax-loss harvesting (sell to realise a loss, re-buy same day)
          • Round-trip / layering behaviour
          • Data artefacts in synthetic datasets
        """
        df = self.df.copy()
        df["date"] = df["timestamp"].dt.date

        buys  = df[df["action"] == "BUY" ].groupby(["trader_id", "ticker", "date"])["quantity"].sum()
        sells = df[df["action"] == "SELL"].groupby(["trader_id", "ticker", "date"])["quantity"].sum()
        both  = pd.concat([buys, sells], axis=1, keys=["buy_qty", "sell_qty"]).dropna()

        wash = both[
            (both["buy_qty"] == both["sell_qty"]) &
            (both["buy_qty"] >= WASH_TRADE_MIN_QTY)
        ].reset_index()
        wash["dollar_value"] = wash["buy_qty"] * (
            df.groupby(["ticker"])["price"].mean().reindex(wash["ticker"]).values
        )
        self.flags["wash_trades"] = wash
        if len(wash):
            self._issues.append(
                f"⚠️  {len(wash):,} potential wash trades detected "
                f"(matching buy=sell qty, same trader/ticker/day)"
            )

    def _flag_same_second_trades(self):
        """
        Flag cases where the same trader executed two or more trades within
        the same second — possible algorithmic burst, data duplication, or
        order-splitting artefact.
        """
        df = self.df.sort_values(["trader_id", "timestamp"])
        df = df.copy()
        df["prev_ts"]      = df.groupby("trader_id")["timestamp"].shift(1)
        df["gap_seconds"]  = (df["timestamp"] - df["prev_ts"]).dt.total_seconds()
        same_sec = df[df["gap_seconds"] == 0][
            ["timestamp", "ticker", "action", "quantity", "price", "trader_id"]
        ].copy()
        self.flags["same_second_trades"] = same_sec
        if len(same_sec):
            self._issues.append(
                f"⚠️  {len(same_sec):,} same-second duplicate trades "
                f"(possible algorithmic burst or data artefact)"
            )

    def _flag_price_zscore_outliers(self, z_threshold: float = 3.0):
        """
        For each ticker, compute the Z-score of every trade's price.
        Trades with |Z| > z_threshold are flagged — their price deviates
        more than 3 standard deviations from the ticker's mean trade price.

        Note: with the current synthetic dataset, prices are uniformly
        distributed within realistic S&P 500 ranges (min ~$19, max ~$525)
        and no outliers exceed Z=3. This check becomes valuable with real
        market data where fat tails and data errors do occur.
        """
        df = self.df.copy()
        df["price_mean"] = df.groupby("ticker")["price"].transform("mean")
        df["price_std"]  = df.groupby("ticker")["price"].transform("std")
        df["price_z"]    = (df["price"] - df["price_mean"]) / df["price_std"].replace(0, np.nan)

        outliers = df[df["price_z"].abs() > z_threshold][
            ["timestamp", "ticker", "action", "quantity", "price", "price_z", "trader_id"]
        ].copy()
        self.flags["price_outliers"] = outliers
        if len(outliers):
            self._issues.append(
                f"⚠️  {len(outliers):,} price outliers (Z-score > {z_threshold}) detected"
            )

    def _flag_trader_activity_outliers(self, multiplier: float = 2.0):
        """
        Flag traders whose trade count exceeds `multiplier` × the median
        trade count across all traders.

        A trader at 2× the median volume warrants scrutiny — they may be:
          • Running a high-frequency / algorithmic strategy
          • Dominant enough to move prices in thin tickers
          • Anomalous in a synthetic dataset context
        """
        counts = self.df.groupby("trader_id").size()
        median = counts.median()
        threshold = median * multiplier
        outlier_traders = counts[counts > threshold].reset_index()
        outlier_traders.columns = ["trader_id", "trade_count"]
        outlier_traders["vs_median_x"] = (outlier_traders["trade_count"] / median).round(2)
        self.flags["trader_activity_outliers"] = outlier_traders
        if len(outlier_traders):
            self._issues.append(
                f"⚠️  {len(outlier_traders)} trader(s) with >{multiplier}× median activity "
                f"(median={int(median):,} trades): "
                + ", ".join(outlier_traders["trader_id"].tolist())
            )

    # ──────────────────────────────────────────────────────────────────────────
    # Index building
    # ──────────────────────────────────────────────────────────────────────────

    def _build_indexes(self):
        """
        Build two fast lookup structures over the sorted DataFrame.

        _ticker_index : dict[str, DataFrame]
            Groups the DataFrame by ticker symbol. Each value is a sub-DataFrame
            already sorted by timestamp (inherited from the parent sort).
            Lookup is O(1) hash map access; no full scan needed.

        The main df stays timestamp-sorted so get_by_time_range() can use
        np.searchsorted for O(log n) binary search instead of a full filter.
        """
        self._ticker_index: dict[str, pd.DataFrame] = {
            ticker: grp.reset_index(drop=True)
            for ticker, grp in self.df.groupby("ticker", sort=False)
        }

    # ══════════════════════════════════════════════════════════════════════════
    # Retrieval API
    # ══════════════════════════════════════════════════════════════════════════

    def get_by_ticker(self, ticker: str) -> pd.DataFrame:
        """
        Return all trades for a given ticker symbol.
        O(1) — uses the pre-built _ticker_index dict.
        Returns an empty DataFrame for unknown tickers (no KeyError).
        """
        return self._ticker_index.get(ticker.upper(), pd.DataFrame())

    def get_by_time_range(
        self,
        start: "str | pd.Timestamp",
        end:   "str | pd.Timestamp",
    ) -> pd.DataFrame:
        """
        Return all trades whose timestamp falls in [start, end] (inclusive).

        Uses binary search (searchsorted) on the pre-sorted timestamp column —
        O(log n) rather than O(n) boolean filter. At 300K rows this is ~18
        comparisons instead of 300,000.
        """
        start_ts = pd.Timestamp(start)
        end_ts   = pd.Timestamp(end)
        lo = self.df["timestamp"].searchsorted(start_ts, side="left")
        hi = self.df["timestamp"].searchsorted(end_ts,   side="right")
        return self.df.iloc[lo:hi]

    def get_by_trader(self, trader_id: str) -> pd.DataFrame:
        """Return all trades for a given trader ID (e.g. 'T001')."""
        return self.df[self.df["trader_id"] == trader_id].copy()

    # ══════════════════════════════════════════════════════════════════════════
    # Analytics
    # ══════════════════════════════════════════════════════════════════════════

    def total_volume_per_ticker(self) -> pd.DataFrame:
        """
        Aggregate shares traded, dollar volume, and trade count per ticker.
        Sorted by total dollar volume descending (largest first).
        """
        return (
            self.df.groupby("ticker")
            .agg(
                total_shares       =("quantity",      "sum"),
                total_dollar_volume=("dollar_volume", "sum"),
                trade_count        =("quantity",      "count"),
                avg_price          =("price",         "mean"),
            )
            .sort_values("total_dollar_volume", ascending=False)
            .reset_index()
        )

    def net_position_per_ticker(self) -> pd.DataFrame:
        """
        Net shares held across all traders combined: Σ(BUY qty) − Σ(SELL qty).
        Positive = net long; negative = net short.
        """
        signed = self.df.copy()
        signed["signed_qty"] = np.where(
            signed["action"] == "BUY",
            signed["quantity"],
            -signed["quantity"],
        )
        return (
            signed.groupby("ticker")["signed_qty"]
            .sum()
            .rename("net_position")
            .reset_index()
            .sort_values("net_position", ascending=False)
        )

    def most_active_traders(self, top_n: int = 15) -> pd.DataFrame:
        """
        Rank all traders by trade count.
        Also reports dollar volume, unique tickers touched, and buy/sell ratio.
        """
        base = (
            self.df.groupby("trader_id")
            .agg(
                trade_count        =("quantity",      "count"),
                total_dollar_volume=("dollar_volume", "sum"),
                unique_tickers     =("ticker",        "nunique"),
                total_shares_bought=(
                    "quantity",
                    lambda q: q[self.df.loc[q.index, "action"] == "BUY"].sum(),
                ),
            )
            .sort_values("trade_count", ascending=False)
            .reset_index()
            .head(top_n)
        )
        # Simpler buy/sell ratio computation (avoids the lambda complexity above)
        buy_vol  = self.df[self.df["action"] == "BUY" ].groupby("trader_id")["quantity"].sum()
        sell_vol = self.df[self.df["action"] == "SELL"].groupby("trader_id")["quantity"].sum()
        ratio    = (buy_vol / sell_vol.replace(0, np.nan)).rename("buy_sell_ratio").round(3)
        return base.merge(ratio, on="trader_id", how="left")

    def time_based_analysis(self) -> dict:
        """
        Break down trade activity by daily / weekly / monthly granularity
        and by hour of day (intraday distribution).
        Returns a dict of DataFrames keyed by granularity.
        """
        df = self.df.copy()
        df["date"]  = df["timestamp"].dt.date
        df["week"]  = df["timestamp"].dt.to_period("W").astype(str)
        df["month"] = df["timestamp"].dt.to_period("M").astype(str)
        df["hour"]  = df["timestamp"].dt.hour

        return {
            "daily":   df.groupby("date") ["quantity"].count().rename("trades").reset_index(),
            "weekly":  df.groupby("week") ["quantity"].count().rename("trades").reset_index(),
            "monthly": df.groupby("month")["quantity"].count().rename("trades").reset_index(),
            "hourly":  df.groupby("hour") ["quantity"].count().rename("trades").reset_index(),
        }

    def concentration_analysis(self, top_n: int = 10) -> dict:
        """
        Compute what percentage of total dollar volume is concentrated in
        the top N tickers — a standard measure of portfolio concentration risk.
        """
        vol   = self.total_volume_per_ticker()
        total = vol["total_dollar_volume"].sum()
        top   = vol.head(top_n)
        conc_pct = top["total_dollar_volume"].sum() / total * 100
        return {
            "top_n":               top_n,
            "top_tickers":         top,
            "concentration_pct":   round(conc_pct, 2),
            "total_dollar_volume": total,
            "bottom_half_pct":     round(
                vol.tail(len(vol) // 2)["total_dollar_volume"].sum() / total * 100, 2
            ),
        }

    def yearly_comparison(self) -> pd.DataFrame:
        """
        Year-over-year breakdown of trade count, dollar volume, and unique
        tickers — useful for spotting long-term behavioural shifts.
        """
        df = self.df.copy()
        df["year"] = df["timestamp"].dt.year
        return (
            df.groupby("year")
            .agg(
                trade_count        =("quantity",      "count"),
                total_dollar_volume=("dollar_volume", "sum"),
                unique_tickers     =("ticker",        "nunique"),
                unique_traders     =("trader_id",     "nunique"),
            )
            .reset_index()
        )

    def trader_behavior_analysis(self) -> pd.DataFrame:
        """
        Per-trader breakdown: trade count, dollar volume, buy/sell ratio,
        unique tickers, and average trade size. Useful for comparing
        trading styles across the 15 traders in this dataset.
        """
        df = self.df.copy()
        buy_vol  = df[df["action"]=="BUY" ].groupby("trader_id")["quantity"].sum()
        sell_vol = df[df["action"]=="SELL"].groupby("trader_id")["quantity"].sum()

        result = (
            df.groupby("trader_id")
            .agg(
                trade_count        =("quantity",      "count"),
                total_dollar_volume=("dollar_volume", "sum"),
                unique_tickers     =("ticker",        "nunique"),
                avg_trade_size     =("quantity",      "mean"),
                avg_price          =("price",         "mean"),
            )
            .reset_index()
        )
        result["buy_sell_ratio"] = (
            buy_vol.reindex(result["trader_id"]).values /
            sell_vol.reindex(result["trader_id"]).fillna(1).values
        ).round(3)
        return result.sort_values("trade_count", ascending=False)

    def summary_stats(self) -> dict:
        """High-level summary dict for the dashboard KPI row."""
        return {
            "total_trades":       len(self.df),
            "date_range": (
                self.df["timestamp"].min().strftime("%Y-%m-%d"),
                self.df["timestamp"].max().strftime("%Y-%m-%d"),
            ),
            "unique_tickers":     self.df["ticker"].nunique(),
            "unique_traders":     self.df["trader_id"].nunique(),
            "total_dollar_volume":self.df["dollar_volume"].sum(),
            "avg_trades_per_day": len(self.df) / max(self.df["timestamp"].dt.date.nunique(), 1),
            "data_issues":        self._issues,
            "flags": {k: len(v) for k, v in self.flags.items()},
        }

    # ──────────────────────────────────────────────────────────────────────────
    # Internal helpers
    # ──────────────────────────────────────────────────────────────────────────

    def _log_removal(
        self,
        reason: str,
        count: int,
        total: int,
        detail: dict | None = None,
    ):
        pct = count / total * 100
        msg = f"Removed {count:,} rows ({pct:.2f}%) — {reason}"
        if detail:
            top5 = dict(list(detail.items())[:5])
            msg += f" | e.g. {top5}"
        self._issues.append(msg)
        logger.info(msg)
