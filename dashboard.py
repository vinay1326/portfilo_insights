"""
Portfolio Insights Dashboard (Streamlit)

Run with:
    streamlit run dashboard.py -- --data path/to/sample_transactions.parquet
"""

import sys
import argparse
import os
import logging

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

# Allow running from project root
sys.path.insert(0, os.path.dirname(__file__))
from src.transaction_processor import TransactionProcessor
from src.insights_generator import InsightsGenerator

logging.basicConfig(level=logging.INFO)

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Portfolio Insights Generator",
    page_icon="📈",
    layout="wide",
)

# ---------------------------------------------------------------------------
# Argument / path handling
# ---------------------------------------------------------------------------

def get_data_path() -> str:
    """Accept --data flag when launched via `streamlit run dashboard.py -- --data <path>`."""
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--data", default="data/sample_transactions.parquet")
    args, _ = parser.parse_known_args()
    return args.data


DATA_PATH = get_data_path()

# ---------------------------------------------------------------------------
# Cached loader — runs once per session
# ---------------------------------------------------------------------------

@st.cache_resource(show_spinner="Loading & validating 300K transactions…")
def load_processor(path: str) -> TransactionProcessor:
    proc = TransactionProcessor(path)
    proc.load()
    return proc


# ---------------------------------------------------------------------------
# Main app
# ---------------------------------------------------------------------------

def main():
    st.title("📈 Portfolio Insights Generator")
    st.caption("Take-Home Assignment · Software Engineer")

    # Load data
    try:
        proc = load_processor(DATA_PATH)
    except FileNotFoundError:
        st.error(
            f"Data file not found: `{DATA_PATH}`\n\n"
            "Launch with: `streamlit run dashboard.py -- --data <path/to/parquet>`"
        )
        st.stop()

    summary = proc.summary_stats()

    # ---------------------------------------------------------------------------
    # Sidebar
    # ---------------------------------------------------------------------------
    with st.sidebar:
        st.header("⚙️ Settings")
        anthropic_key = st.text_input(
            "Anthropic API Key",
            value=os.environ.get("ANTHROPIC_API_KEY", ""),
            type="password",
            help="Required to generate LLM insights",
        )
        insight_type = st.selectbox(
            "Insight Type",
            ["patterns", "concentration", "anomalies", "comparison", "full"],
            index=0,
        )
        top_n_tickers = st.slider("Top N tickers to display", 5, 30, 10)

        st.markdown("---")
        st.markdown("**Data Issues Found:**")
        if summary["data_issues"]:
            for issue in summary["data_issues"]:
                st.caption(f"• {issue}")
        else:
            st.caption("No issues found ✅")

    # ---------------------------------------------------------------------------
    # KPI row
    # ---------------------------------------------------------------------------
    st.subheader("📊 Dataset Overview")
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Total Trades", f"{summary['total_trades']:,}")
    c2.metric("Unique Tickers", summary["unique_tickers"])
    c3.metric("Unique Traders", summary["unique_traders"])
    c4.metric("Date Range", f"{summary['date_range'][0]} → {summary['date_range'][1]}")
    c5.metric("Avg Trades/Day", f"{summary['avg_trades_per_day']:,.0f}")

    st.markdown("---")

    # ---------------------------------------------------------------------------
    # Tab layout
    # ---------------------------------------------------------------------------
    tab1, tab2, tab3, tab4 = st.tabs(["🏆 Top Tickers", "👤 Traders", "⏱ Time Series", "🤖 AI Insights"])

    # ---- Tab 1: Top Tickers ------------------------------------------------
    with tab1:
        st.subheader(f"Top {top_n_tickers} Tickers by Dollar Volume")

        vol = proc.total_volume_per_ticker().head(top_n_tickers)
        fig_bar = px.bar(
            vol,
            x="ticker",
            y="total_dollar_volume",
            color="trade_count",
            color_continuous_scale="Blues",
            labels={
                "ticker": "Ticker",
                "total_dollar_volume": "Total Dollar Volume ($)",
                "trade_count": "Trade Count",
            },
            title=f"Top {top_n_tickers} Tickers — Dollar Volume",
        )
        st.plotly_chart(fig_bar, use_container_width=True)

        conc = proc.concentration_analysis(top_n=top_n_tickers)
        st.info(
            f"📌 Top {top_n_tickers} tickers represent **{conc['concentration_pct']:.1f}%** "
            f"of total dollar volume (${conc['total_dollar_volume']:,.0f})"
        )

        st.subheader("Net Position per Ticker (Buys − Sells)")
        net = proc.net_position_per_ticker().head(top_n_tickers * 2)
        net["color"] = net["net_position"].apply(lambda x: "Long" if x >= 0 else "Short")
        fig_net = px.bar(
            net.head(top_n_tickers),
            x="ticker",
            y="net_position",
            color="color",
            color_discrete_map={"Long": "#2ecc71", "Short": "#e74c3c"},
            labels={"ticker": "Ticker", "net_position": "Net Shares"},
            title=f"Top {top_n_tickers} Net Positions",
        )
        st.plotly_chart(fig_net, use_container_width=True)

    # ---- Tab 2: Traders ----------------------------------------------------
    with tab2:
        st.subheader("Most Active Traders")
        traders = proc.most_active_traders()

        fig_traders = px.bar(
            traders,
            x="trader_id",
            y="trade_count",
            color="total_dollar_volume",
            color_continuous_scale="Purples",
            labels={
                "trader_id": "Trader ID",
                "trade_count": "Number of Trades",
                "total_dollar_volume": "Dollar Volume ($)",
            },
            title="Trader Activity — Trade Count",
        )
        st.plotly_chart(fig_traders, use_container_width=True)

        st.dataframe(
            traders.style.format(
                {"total_dollar_volume": "${:,.0f}", "trade_count": "{:,}"}
            ),
            use_container_width=True,
        )

    # ---- Tab 3: Time Series ------------------------------------------------
    with tab3:
        st.subheader("Trading Activity Over Time")
        time_data = proc.time_based_analysis()

        granularity = st.radio("Granularity", ["Daily", "Weekly", "Monthly"], horizontal=True)

        key_map = {"Daily": "daily", "Weekly": "weekly", "Monthly": "monthly"}
        df_ts = time_data[key_map[granularity]]
        df_ts.columns = ["period", "trades"]

        fig_ts = px.line(
            df_ts,
            x="period",
            y="trades",
            labels={"period": granularity, "trades": "Number of Trades"},
            title=f"{granularity} Trade Volume",
        )
        st.plotly_chart(fig_ts, use_container_width=True)

        st.subheader("Trades by Hour of Day")
        hourly = time_data["hourly"]
        fig_hour = px.bar(
            hourly,
            x="hour",
            y="trades",
            labels={"hour": "Hour (ET)", "trades": "Number of Trades"},
            title="Intraday Trade Distribution",
            color="trades",
            color_continuous_scale="Oranges",
        )
        st.plotly_chart(fig_hour, use_container_width=True)

    # ---- Tab 4: AI Insights ------------------------------------------------
    with tab4:
        st.subheader("🤖 AI-Powered Portfolio Insights")
        st.caption(
            "The LLM receives pre-aggregated statistics, not raw transactions. "
            "This keeps token usage low and results focused."
        )

        if not anthropic_key:
            st.warning("Enter your Anthropic API key in the sidebar to generate insights.")
        else:
            if st.button(f"✨ Generate '{insight_type}' Insights", type="primary"):
                with st.spinner("Analysing with Claude…"):
                    try:
                        gen = InsightsGenerator(api_key=anthropic_key)

                        # Build a rich stats payload for the LLM
                        stats = {
                            "summary": summary,
                            "top_tickers_by_volume": proc.total_volume_per_ticker().head(20),
                            "net_positions": proc.net_position_per_ticker().head(20),
                            "top_traders": proc.most_active_traders(),
                            "concentration": proc.concentration_analysis(top_n=10),
                            "monthly_activity": proc.time_based_analysis()["monthly"],
                            "hourly_distribution": proc.time_based_analysis()["hourly"],
                        }

                        insight_text = gen.generate_insights(stats, insight_type)
                        st.session_state["last_insight"] = insight_text
                        st.session_state["last_insight_type"] = insight_type
                    except Exception as e:
                        st.error(f"Error generating insights: {e}")

        if "last_insight" in st.session_state:
            st.markdown(f"### Results — *{st.session_state.get('last_insight_type', '')}*")
            st.markdown(st.session_state["last_insight"])


if __name__ == "__main__":
    main()
