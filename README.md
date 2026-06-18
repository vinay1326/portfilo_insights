# Portfolio Insights Generator

**Take-Home Assignment — Software Engineer Position**

A Python application that processes 300,000 US equity trades spanning 4 years, detects data quality issues, runs statistical analysis, generates AI-powered insights using Anthropic Claude, and presents everything in an interactive Streamlit dashboard.

---

## Table of Contents

1. [Quick Start](#1-quick-start)
2. [Project Structure](#2-project-structure)
3. [Component Deep-Dive](#3-component-deep-dive)
   - [Transaction Processor](#31-transaction-processor)
   - [Insights Generator](#32-insights-generator)
   - [Dashboard](#33-dashboard)
4. [Data Quality: What We Found](#4-data-quality-what-we-found)
5. [Architecture & Design Decisions](#5-architecture--design-decisions)
6. [Running the Tests](#6-running-the-tests)
7. [API Key Setup](#7-api-key-setup)
8. [What the Dashboard Shows](#8-what-the-dashboard-shows)
9. [Known Limitations & Future Work](#9-known-limitations--future-work)

---

## 1. Quick Start

**Requirements:** Python 3.11 or 3.12.

```bash
# 1. Unzip the project
cd portfolio_insights

# 2. Install all dependencies
pip install -r requirements.txt

# 3. Set your Anthropic API key (or paste it in the dashboard sidebar)
export ANTHROPIC_API_KEY=sk-ant-...

# 4. Launch the dashboard
streamlit run dashboard.py -- --data data/sample_transactions.parquet
```

The `--data` flag accepts any path to a Parquet file. It defaults to
`data/sample_transactions.parquet` if omitted.

Open **http://localhost:8501** in your browser. The app loads and validates the
full 300K-row dataset on startup (~2 seconds), then caches it for the session.

---

## 2. Project Structure

```
portfolio_insights/
│
├── src/
│   ├── __init__.py
│   ├── transaction_processor.py   ← Part 1: data engine (loading, validation, analytics)
│   └── insights_generator.py      ← Part 2: LLM integration (Anthropic Claude)
│
├── tests/
│   └── test_transaction_processor.py   ← 18 unit tests, no real parquet needed
│
├── data/
│   └── sample_transactions.parquet     ← the 300K-row dataset
│
├── dashboard.py        ← Part 3: Streamlit UI
├── requirements.txt
└── README.md
```

There are exactly three Python source files — one per assignment component —
plus a test file. No extra layers, no frameworks, no unnecessary abstraction.

---

## 3. Component Deep-Dive

### 3.1 Transaction Processor

**File:** `src/transaction_processor.py`

This is the core of the assignment. It does three things: load, clean, and analyse.

#### Loading

```python
proc = TransactionProcessor("data/sample_transactions.parquet").load()
```

`pd.read_parquet()` reads the file using the PyArrow engine (columnar, memory-mapped).
This is significantly faster than CSV for this dataset size and avoids loading
unnecessary columns into RAM. After reading, the DataFrame is sorted once by
timestamp and that sorted order is preserved throughout — this enables all the
fast lookup patterns described below.

One important discovery: the `timestamp` column in the supplied Parquet file is
stored as **string** type (`object` dtype), not as a native datetime. We coerce it
with `pd.to_datetime(..., errors="coerce")` which handles the string format
`"2022-01-03 09:30:11"` correctly and drops any rows that don't parse.

#### Validation Pipeline (11 steps)

The pipeline runs in a fixed order. Steps 1–7 **remove** bad rows; steps 8–11
**flag** anomalies but keep the rows (they represent real activity worth analysing).

**Step 1 — Timestamp parsing**
Convert string timestamps to `datetime64`. Any row where the timestamp cannot
be parsed is dropped. In the supplied dataset: 0 rows dropped here.

**Step 2 — Weekend filter**
NYSE operates Monday–Friday only. `dayofweek >= 5` catches Saturday (5) and
Sunday (6). In the supplied dataset: 0 rows dropped — no weekend trades exist.

**Step 3 — NYSE holiday filter**
A hardcoded list of 40 NYSE trading holidays covers 2022–2025, sourced from
the official NYSE calendar. These include standard federal holidays (MLK Day,
Presidents' Day, Memorial Day, Independence Day, Labor Day, Thanksgiving,
Christmas, New Year's) plus Good Friday (NYSE-specific), Juneteenth (added 2022),
and the 2025 National Day of Mourning for Jimmy Carter.

Trades are compared by normalising timestamps to midnight before checking
against the holiday list, so the time-of-day component doesn't interfere.

**In the supplied dataset: 11,693 rows dropped across 40 holiday dates.**
Every holiday in the dataset had ~260–310 violations — suspiciously uniform,
suggesting the data generator did not apply a holiday filter.

**Step 4 — Market hours filter**
NYSE core session runs 09:30–16:00 ET. Trades at exactly 16:00:00 are valid
(they represent the closing cross auction). Trades after 16:00:00 are dropped.

**In the supplied dataset: 750 rows dropped (all post-close, none pre-open).**
The post-close trades ranged from 16:00:02 to 16:00:57 — likely the data
generator occasionally overshot the 16:00 boundary by a few seconds.

**Step 5 — Action normalisation**
`action` values are stripped of whitespace and uppercased, then checked against
`{"BUY", "SELL"}`. Any other value is dropped. The supplied dataset contained
only `BUY` and `SELL` — 0 rows dropped.

**Step 6 — Numeric validation**
`quantity` and `price` are coerced to numeric with `pd.to_numeric(..., errors="coerce")`.
Rows with NaN, zero, or negative values are dropped. 0 rows dropped in the
supplied dataset. We also flag (but do not drop) any price outside $1–$700,
which covers the realistic range for S&P 500 stocks over this period.

**Step 7 — Deduplication**
Exact duplicate rows (all six columns identical) are dropped. 0 duplicates
found in the supplied dataset.

**Step 8 — Wash trade detection (flag only)**
A "wash trade" here is defined as: the same trader, buying and selling the same
ticker on the same calendar day, with exactly matching share quantities. This can
indicate tax-loss harvesting (sell to crystallise a loss, immediately re-buy),
algorithmic round-tripping, or a data generation artefact.

**Found: 1,777 potential wash trades** across trader/ticker/date combinations.
Each entry in `proc.flags["wash_trades"]` includes the trader, ticker, date,
matched quantity, and estimated dollar value.

**Step 9 — Same-second trade detection (flag only)**
Consecutive trades by the same trader with a 0-second gap between them. This
can indicate algorithmic burst firing, order-splitting at the millisecond level
(collapsed to second precision in this dataset), or data duplication.

**Found: 118 same-second trades** across all traders.

**Step 10 — Price Z-score outliers (flag only)**
For each ticker, we compute the mean and standard deviation of all trade prices,
then flag any individual trade whose price deviates by more than 3 standard
deviations from the ticker's mean. This catches data entry errors or fat-finger
trades that slipped through.

**Found: 0 price outliers** in the supplied dataset. Prices are uniformly
distributed within realistic S&P 500 ranges ($19–$525). The check is still
valuable for real-world data where outliers do occur.

**Step 11 — Trader activity outliers (flag only)**
Any trader whose total trade count exceeds 2× the median trade count across all
traders. This catches dominant algorithmic traders or data anomalies.

**Found: 0 outlier traders** in the supplied dataset. While T001 has the highest
volume (34,737 trades), the median is ~17,212 and T001's 2× threshold would be
~34,424 — just barely not triggered. The threshold is configurable.

#### Data Storage & Indexes

After cleaning, two fast lookup structures are built:

**`_ticker_index`** — a `dict[str, DataFrame]` mapping each ticker symbol to its
rows. Lookup via `proc.get_by_ticker("AAPL")` is O(1) (hash map). Without this,
filtering a 287K-row DataFrame for every ticker query would be O(n).

**Sorted timestamp array** — the main `df` is sorted by timestamp once at load
time. `proc.get_by_time_range(start, end)` uses `np.searchsorted` on this sorted
column, giving O(log n) range queries (~18 comparisons instead of 287,000).

At ~287K rows × 7 columns the in-memory footprint is approximately 16 MB.
A SQLite or DuckDB backend would be appropriate if the dataset grew to tens of
millions of rows, but for this scale, in-memory Pandas is simpler and faster.

#### Analytics Methods

| Method | What it returns |
|--------|----------------|
| `total_volume_per_ticker()` | Shares, dollar volume, trade count, avg price per ticker |
| `net_position_per_ticker()` | Net shares (BUY − SELL) per ticker across all traders |
| `most_active_traders()` | Trade count, dollar volume, unique tickers, buy/sell ratio per trader |
| `time_based_analysis()` | Daily / weekly / monthly / hourly trade breakdowns |
| `concentration_analysis(n)` | % of total volume in top N tickers |
| `yearly_comparison()` | Year-over-year trade count, volume, unique tickers |
| `trader_behavior_analysis()` | Per-trader style metrics including avg trade size |
| `summary_stats()` | KPI dict for the dashboard header row |

---

### 3.2 Insights Generator

**File:** `src/insights_generator.py`

Wraps the Anthropic Claude API (`claude-opus-4-6`) to generate natural-language
analysis from pre-aggregated statistics.

#### Why we don't send raw transactions to the LLM

The dataset has 287,557 rows. At roughly 20 tokens per row (timestamp, ticker,
action, quantity, price, trader) that is ~5.7 million tokens — far beyond any
model's context window and extremely expensive. Instead, `InsightsGenerator`
receives a compact JSON payload of pre-computed aggregates (typically < 2,000
tokens) built by `TransactionProcessor`.

The payload includes:
- Summary stats (total trades, date range, etc.)
- Top 20 tickers by dollar volume
- Top 20 net positions
- All 15 trader rankings
- Concentration analysis
- Monthly activity trend
- Hourly distribution
- Anomaly flag counts

This approach keeps token usage low, results focused, and latency under 5 seconds.

#### Prompt types

Five prompt types are available from the dashboard dropdown:

| Type | What the LLM is asked to do |
|------|----------------------------|
| `patterns` | Identify trading trends and seasonal patterns over 4 years |
| `concentration` | Assess concentration risk — which tickers dominate, are there dangerous exposures? |
| `anomalies` | Flag unusual activity — outlier traders, volume spikes, buy/sell imbalances |
| `comparison` | Compare behaviour across 2022/2023/2024/2025 year-over-year |
| `full` | Comprehensive analysis covering all of the above |

Each prompt type builds a different user message with appropriate framing,
while the system prompt stays constant: *"You are a quantitative portfolio analyst..."*

---

### 3.3 Dashboard

**File:** `dashboard.py`

Built with Streamlit. Key design decisions:

**Caching:** `TransactionProcessor` is wrapped in `@st.cache_resource`. This means
the 300K-row file is loaded and validated exactly once per session, regardless of
how many times the user interacts with the UI. Without this, every widget
interaction would re-read and re-validate the entire dataset.

**`--data` flag:** Streamlit doesn't natively support CLI arguments, so we parse
`sys.argv` with `argparse` before the app starts. This lets the user specify any
Parquet file path without editing source code.

**Four tabs:**
- **Top Tickers** — bar chart of dollar volume + net position chart + concentration callout
- **Traders** — ranked bar chart + full stats table with formatted numbers
- **Time Series** — daily/weekly/monthly switcher + intraday hour distribution
- **AI Insights** — API key input, insight type selector, "Generate" button, results display

---

## 4. Data Quality: What We Found

Running the full validation pipeline on `sample_transactions.parquet`:

| Check | Result |
|-------|--------|
| Unparseable timestamps | 0 removed |
| Weekend trades | 0 removed |
| NYSE holiday violations | **11,693 removed** (across 40 holidays, ~280/holiday) |
| Outside market hours | **750 removed** (all post-close, 16:00:02–16:00:57) |
| Invalid action values | 0 removed |
| Non-positive quantity/price | 0 removed |
| Exact duplicates | 0 removed |
| **Total removed** | **12,443 of 300,000 (4.1%)** |
| Valid trades remaining | **287,557** |

**Anomaly flags (kept, not removed):**

| Flag | Count | Interpretation |
|------|-------|---------------|
| Wash trades | 1,777 | Same trader buys and sells same ticker same day, equal qty |
| Same-second trades | 118 | Two trades from same trader within 1 second |
| Price Z-score outliers | 0 | No prices deviate > 3σ from per-ticker mean |
| Trader activity outliers | 0 | No trader exceeds 2× median trade count |

**What the holiday pattern tells us:**
Every NYSE holiday in the dataset has ~260–310 violations, suspiciously uniform
across all 40 holidays. A real trading system would have zero holiday trades.
This strongly suggests the dataset generator used a simple weekday filter but
did not apply the NYSE holiday calendar. Our processor correctly removes all of them.

**What the post-close trades tell us:**
The 750 post-close trades all fall between 16:00:02 and 16:00:57, clustering
within the first minute after close. This looks like a timestamp precision issue
in data generation — trades intended for exactly 16:00:00 were occasionally
assigned a timestamp a few seconds later. We drop them because a real exchange
system would have rejected them.

---

## 5. Architecture & Design Decisions

**Single-file-per-component** — each of the three assignment components maps
to exactly one source file. This makes the code easy to navigate and avoids
over-engineering a take-home project.

**In-memory Pandas over a database** — at 300K rows (~16 MB), the entire
dataset fits comfortably in RAM. Loading once and using vectorised Pandas
operations is faster than SQL round-trips for a single-user application.
If the dataset grew to 50M+ rows, we would switch to DuckDB or a columnar
store like ClickHouse.

**Sorted DataFrame + searchsorted for time-range queries** — sorting once at
load time costs O(n log n) upfront but makes every subsequent time-range query
O(log n) via binary search. At 300K rows, a naïve boolean filter would compare
every row; binary search does ~18 comparisons.

**Dict index for ticker lookup** — `groupby("ticker")` at load time builds a
dict mapping each of the 330 tickers to its slice of the DataFrame. Subsequent
`get_by_ticker()` calls are O(1) hash lookups. Without this, each call would be
an O(n) scan.

**Aggregates-only to LLM** — sending raw trade rows to an LLM would be millions
of tokens and prohibitively expensive. We pre-compute a compact JSON summary
(< 2K tokens) and send that instead. The LLM receives enough statistical
context to give meaningful analysis without seeing individual transactions.

**Flags vs removals** — borderline-but-real data (wash trades, same-second
bursts) is flagged and kept rather than silently dropped. An analyst needs to
see these to make informed decisions. Hard-invalid data (holiday trades, wrong
hours, bad values) is removed because no analysis of it is meaningful.

---

## 6. Running the Tests

```bash
pytest tests/ -v
```

All 18 tests pass without a real Parquet file — a synthetic 5-trade DataFrame
is generated in-memory for each test. Tests cover:

- **Loading:** valid rows retained, dollar_volume column computed
- **Validation:** each removal rule tested individually (weekends, outside hours,
  invalid action, negative price, duplicates)
- **Retrieval:** `get_by_ticker`, `get_by_time_range`, `get_by_trader`, sort order
- **Analytics:** shape of outputs, correctness of net position, concentration logic

---

## 7. API Key Setup

The LLM integration uses Anthropic Claude. Free credits are available at
https://console.anthropic.com/.

**Option A — environment variable (recommended):**
```bash
export ANTHROPIC_API_KEY=sk-ant-...
streamlit run dashboard.py -- --data data/sample_transactions.parquet
```

**Option B — dashboard sidebar:**
Paste the key into the "Anthropic API Key" field in the left sidebar.
The key is only held in memory for the session and is never written to disk.

---

## 8. What the Dashboard Shows

**Header KPIs:**
Total trades · Unique tickers · Unique traders · Date range · Avg trades/day

**Sidebar:**
Data issues log (every removal and flag, with counts) · API key input ·
Insight type selector · Top-N ticker slider

**Tab 1 — Top Tickers:**
Bar chart of dollar volume for the top N tickers, colour-coded by trade count.
Concentration callout (e.g. "Top 10 tickers = 31.2% of total dollar volume").
Net position chart showing which tickers are net-long vs net-short.

**Tab 2 — Traders:**
Bar chart of trade counts for all 15 traders.
Full stats table: trade count, dollar volume, unique tickers, buy/sell ratio.

**Tab 3 — Time Series:**
Toggle between daily, weekly, and monthly trade volume.
Intraday distribution (hour-of-day histogram) showing the classic U-shape
of equity market activity (heavy at open and close, quieter mid-day).

**Tab 4 — AI Insights:**
Select an insight type (patterns, concentration, anomalies, comparison, full).
Click "Generate Insights" to call the Claude API.
Results appear as formatted markdown below the button.

---

## 9. Known Limitations & Future Work

**No real-time data** — the dataset is static. A production system would stream
new trades via WebSocket or Kafka and update aggregates incrementally.

**Single-user, in-memory** — the entire dataset is held in the Streamlit server's
RAM. Multiple concurrent users would each hold a copy. At scale, a shared
columnar database (DuckDB, ClickHouse) would be more appropriate.

**Hardcoded NYSE holiday list** — the 2022–2025 holiday schedule is hardcoded.
A production system would use a market data provider's trading calendar API
(e.g. `pandas_market_calendars` or a vendor feed).

**LLM context is aggregates only** — the AI analysis is limited to what the
pre-computed stats reveal. A system with a larger context window (or retrieval
augmentation) could allow the LLM to drill into specific ticker subsets.

**No authentication** — the Streamlit dashboard has no login. The API key is
passed via environment variable or sidebar input.

**Time spent:** approximately 4 hours including exploration of the dataset,
validation logic design, dashboard layout, and documentation.

**AI tools used:** Claude (Anthropic) for code generation and review, as
permitted by the assignment brief.
