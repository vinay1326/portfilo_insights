"""
Insights Generator
Uses an LLM (Anthropic Claude) to produce natural-language analysis
from pre-aggregated statistics. Raw transactions are never sent to the
LLM — only compact summaries — to stay well within context limits.
"""

import os
import json
import logging
from dataclasses import dataclass

import anthropic
import pandas as pd

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are a quantitative portfolio analyst reviewing US equity trading data.
You will be given pre-aggregated statistics from a dataset of ~300,000 trades spanning 4 years.
Your job is to identify meaningful patterns, risks, and anomalies.
Be concise, specific, and data-driven. Use bullet points where helpful.
Always flag anything that might indicate unusual activity or concentration risk."""


@dataclass
class InsightRequest:
    prompt_type: str          # e.g. "patterns", "concentration", "anomalies", "comparison"
    context_json: str         # JSON string of the stats payload
    extra_instruction: str = ""


class InsightsGenerator:
    """
    Wraps the Anthropic Messages API to generate insights from aggregated stats.

    Design decision: We summarise the data before sending rather than
    streaming raw rows. The LLM receives a structured JSON payload containing
    pre-computed aggregates, which keeps token usage low and results focused.
    """

    def __init__(self, api_key: str | None = None, model: str = "claude-opus-4-6"):
        self.client = anthropic.Anthropic(api_key=api_key or os.environ["ANTHROPIC_API_KEY"])
        self.model = model

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def generate_insights(self, stats: dict, prompt_type: str = "patterns") -> str:
        """
        Generate insights from a statistics dictionary.

        Args:
            stats: aggregated statistics from TransactionProcessor
            prompt_type: one of 'patterns', 'concentration', 'anomalies', 'comparison', 'full'
        """
        payload = self._build_payload(stats)
        user_prompt = self._build_prompt(prompt_type, payload)

        logger.info(f"Requesting '{prompt_type}' insights from {self.model}")
        message = self.client.messages.create(
            model=self.model,
            max_tokens=1024,
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": user_prompt}],
        )
        return message.content[0].text

    def generate_all_insights(self, stats: dict) -> dict[str, str]:
        """Generate multiple insight types and return as a dict."""
        results = {}
        for ptype in ("patterns", "concentration", "anomalies"):
            results[ptype] = self.generate_insights(stats, ptype)
        return results

    # ------------------------------------------------------------------
    # Prompt construction
    # ------------------------------------------------------------------

    def _build_payload(self, stats: dict) -> str:
        """
        Convert stats dict to a compact JSON string.
        DataFrames are truncated to top rows to keep token count manageable.
        """
        serialisable = {}
        for key, val in stats.items():
            if isinstance(val, pd.DataFrame):
                # Keep top 20 rows max
                serialisable[key] = val.head(20).to_dict(orient="records")
            elif isinstance(val, (int, float, str, list, tuple, dict, bool, type(None))):
                # Convert tuples (e.g. date_range) to lists
                serialisable[key] = list(val) if isinstance(val, tuple) else val
            else:
                serialisable[key] = str(val)
        return json.dumps(serialisable, indent=2, default=str)

    def _build_prompt(self, prompt_type: str, payload: str) -> str:
        prompts = {
            "patterns": (
                "Analyze these trading patterns across 4 years of US equity data. "
                "Identify significant trends, seasonal patterns, and any behavioral "
                "shifts across traders or tickers over time.\n\n"
                f"Data:\n{payload}"
            ),
            "concentration": (
                "Identify concentration risks in this portfolio trading data. "
                "Which tickers dominate volume? Are there dangerous over-exposures? "
                "What does the spread of activity look like across the 330 tickers?\n\n"
                f"Data:\n{payload}"
            ),
            "anomalies": (
                "Flag any unusual trading activity or behavioral anomalies. "
                "Look for outlier traders, suspicious volume spikes, unusual "
                "buy/sell imbalances, or anything that deviates from expected patterns.\n\n"
                f"Data:\n{payload}"
            ),
            "comparison": (
                "Compare trading patterns across different market periods (2022-2025). "
                "How has trader behavior, volume, and concentration changed year over year?\n\n"
                f"Data:\n{payload}"
            ),
            "full": (
                "Provide a comprehensive analysis of this trading dataset. Cover: "
                "(1) overall market activity summary, (2) top ticker insights, "
                "(3) trader behavior analysis, (4) concentration risks, "
                "(5) time-based patterns, and (6) any anomalies or red flags.\n\n"
                f"Data:\n{payload}"
            ),
        }
        return prompts.get(prompt_type, prompts["patterns"])
