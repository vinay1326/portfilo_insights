"""
Unit tests for TransactionProcessor.
Uses a small synthetic DataFrame — no real parquet file required.
"""

import pytest
import pandas as pd
import numpy as np
from unittest.mock import patch, MagicMock
import sys, os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.transaction_processor import TransactionProcessor


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def make_df(**overrides) -> pd.DataFrame:
    """Create a minimal valid DataFrame of 5 trades."""
    base = {
        "timestamp": pd.to_datetime([
            "2023-03-15 10:00:00",  # Wed
            "2023-03-15 11:00:00",
            "2023-03-15 14:00:00",
            "2023-03-16 09:30:00",
            "2023-03-16 15:45:00",
        ]),
        "ticker": ["AAPL", "MSFT", "AAPL", "GOOG", "MSFT"],
        "action": ["BUY", "SELL", "BUY", "BUY", "SELL"],
        "quantity": [100, 50, 200, 75, 120],
        "price": [150.0, 280.0, 152.0, 100.0, 281.0],
        "trader_id": ["T001", "T002", "T001", "T003", "T002"],
    }
    base.update(overrides)
    return pd.DataFrame(base)


@pytest.fixture
def processor(tmp_path):
    """Return a TransactionProcessor with synthetic data already loaded (no parquet)."""
    path = tmp_path / "trades.parquet"
    make_df().to_parquet(path, index=False)
    proc = TransactionProcessor(str(path))
    proc.load()
    return proc


# ---------------------------------------------------------------------------
# Loading & Validation
# ---------------------------------------------------------------------------

class TestLoading:
    def test_loads_all_valid_rows(self, processor):
        assert len(processor.df) == 5

    def test_dollar_volume_column_created(self, processor):
        assert "dollar_volume" in processor.df.columns
        expected = processor.df["quantity"] * processor.df["price"]
        pd.testing.assert_series_equal(processor.df["dollar_volume"], expected, check_names=False)

    def test_drops_weekend_trades(self, tmp_path):
        df = make_df()
        # Add a Saturday trade
        saturday_row = df.iloc[[0]].copy()
        saturday_row["timestamp"] = pd.Timestamp("2023-03-18 10:00:00")  # Saturday
        df = pd.concat([df, saturday_row], ignore_index=True)
        path = tmp_path / "t.parquet"
        df.to_parquet(path)
        proc = TransactionProcessor(str(path))
        proc.load()
        assert len(proc.df) == 5
        assert any("weekend" in issue.lower() for issue in proc._issues)

    def test_drops_outside_hours(self, tmp_path):
        df = make_df()
        bad = df.iloc[[0]].copy()
        bad["timestamp"] = pd.Timestamp("2023-03-15 08:00:00")  # before 9:30
        df = pd.concat([df, bad], ignore_index=True)
        path = tmp_path / "t.parquet"
        df.to_parquet(path)
        proc = TransactionProcessor(str(path))
        proc.load()
        assert len(proc.df) == 5

    def test_drops_invalid_action(self, tmp_path):
        df = make_df()
        df.loc[0, "action"] = "HOLD"
        path = tmp_path / "t.parquet"
        df.to_parquet(path)
        proc = TransactionProcessor(str(path))
        proc.load()
        assert len(proc.df) == 4

    def test_drops_negative_price(self, tmp_path):
        df = make_df()
        df.loc[0, "price"] = -5.0
        path = tmp_path / "t.parquet"
        df.to_parquet(path)
        proc = TransactionProcessor(str(path))
        proc.load()
        assert len(proc.df) == 4

    def test_drops_duplicate_rows(self, tmp_path):
        df = make_df()
        df = pd.concat([df, df.iloc[[0]]], ignore_index=True)
        path = tmp_path / "t.parquet"
        df.to_parquet(path)
        proc = TransactionProcessor(str(path))
        proc.load()
        assert len(proc.df) == 5


# ---------------------------------------------------------------------------
# Retrieval
# ---------------------------------------------------------------------------

class TestRetrieval:
    def test_get_by_ticker_returns_correct_rows(self, processor):
        aapl = processor.get_by_ticker("AAPL")
        assert len(aapl) == 2
        assert (aapl["ticker"] == "AAPL").all()

    def test_get_by_ticker_unknown_returns_empty(self, processor):
        result = processor.get_by_ticker("ZZZZ")
        assert result.empty

    def test_get_by_time_range(self, processor):
        result = processor.get_by_time_range("2023-03-15", "2023-03-15 23:59:59")
        assert len(result) == 3

    def test_get_by_trader(self, processor):
        t1 = processor.get_by_trader("T001")
        assert len(t1) == 2

    def test_sorted_by_timestamp(self, processor):
        ts = processor.df["timestamp"].values
        assert (ts[:-1] <= ts[1:]).all()


# ---------------------------------------------------------------------------
# Analytics
# ---------------------------------------------------------------------------

class TestAnalytics:
    def test_total_volume_per_ticker_shape(self, processor):
        vol = processor.total_volume_per_ticker()
        assert set(vol.columns) >= {"ticker", "total_shares", "total_dollar_volume", "trade_count"}
        assert len(vol) == 3  # AAPL, MSFT, GOOG

    def test_net_position_buy_exceeds_sell(self, processor):
        net = processor.net_position_per_ticker()
        aapl_net = net.loc[net["ticker"] == "AAPL", "net_position"].values[0]
        # AAPL: 2 buys (100+200=300), 0 sells → net = 300
        assert aapl_net == 300

    def test_most_active_traders_count(self, processor):
        traders = processor.most_active_traders()
        assert len(traders) <= 3

    def test_concentration_analysis(self, processor):
        conc = processor.concentration_analysis(top_n=2)
        assert 0 < conc["concentration_pct"] <= 100

    def test_summary_stats_keys(self, processor):
        s = processor.summary_stats()
        for key in ("total_trades", "date_range", "unique_tickers", "unique_traders"):
            assert key in s

    def test_time_based_analysis_keys(self, processor):
        t = processor.time_based_analysis()
        assert {"daily", "weekly", "monthly", "hourly"} == set(t.keys())
