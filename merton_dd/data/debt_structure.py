"""Debt structure as of the latest 10-K, researched by Claude on the web.

EDGAR tells us which 10-K is the latest (its balance-sheet date and accession
number). Claude is given only the company and that date: it finds the figures
itself with the web search and web fetch server tools, then reports them by
calling the strict record_debt_structure tool.

The maturity ladder drives the KMV Monte Carlo barrier (models.monte_carlo).
Merton and Black-Cox still use the constant default point
H = current liabilities + 0.5 * long-term debt (db.calc.compute_default_points).
"""
import os
from dataclasses import dataclass
from datetime import date, datetime
from typing import Any, Dict, List, Optional, Tuple

import anthropic
import requests
from pydantic import BaseModel, Field

from merton_dd import config

# The Anthropic SDK reads the API key from ANTHROPIC_API_KEY (put it in .env;
# importing merton_dd.config loads .env). DEBT_MODEL overrides the model.
DEBT_MODEL = os.environ.get("DEBT_MODEL", "claude-opus-5-5")

SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik}.json"
ARCHIVE_URL = "https://www.sec.gov/Archives/edgar/data/{cik}/{accession}/{document}"


# ---------------------------------------------------------------------------
# What Claude returns (structured output)
# ---------------------------------------------------------------------------

class ExtractedDebtStructure(BaseModel):
    """All amounts in whole US dollars. null = not disclosed in the filing."""

    principal_year_1: Optional[int] = Field(
        description="Principal of debt due in the first fiscal year after the balance-sheet date, in USD.")
    principal_year_2: Optional[int] = Field(description="Principal due in the second fiscal year, in USD.")
    principal_year_3: Optional[int] = Field(description="Principal due in the third fiscal year, in USD.")
    principal_year_4: Optional[int] = Field(description="Principal due in the fourth fiscal year, in USD.")
    principal_year_5: Optional[int] = Field(description="Principal due in the fifth fiscal year, in USD.")
    principal_thereafter: Optional[int] = Field(description="Principal due after the fifth fiscal year, in USD.")
    commercial_paper: Optional[int] = Field(
        description="Commercial paper outstanding at the balance-sheet date, in USD. 0 if the filing says none.")
    revolver_drawn: Optional[int] = Field(
        description="Amount drawn on revolving credit facilities at the balance-sheet date, in USD. "
                    "0 if the filing says nothing is drawn.")
    undrawn_committed_lines: Optional[int] = Field(
        description="Undrawn (available) committed credit lines at the balance-sheet date, in USD.")
    notes: str = Field(
        description="One or two sentences: which note/table each figure came from, the units the "
                    "filing used, and anything ambiguous or not found.")


SYSTEM_PROMPT = """You research a company's debt structure on the web and report it with the record_debt_structure tool.

Use web search and web fetch to find the company's 10-K for the fiscal year that ends on the balance-sheet date you are given (SEC EDGAR, the company's investor-relations site, or other reliable sources quoting the filing). Prefer the filing itself over summaries. Report, as of that balance-sheet date:
- Scheduled principal repayments of debt for each of the next five fiscal years and the total thereafter, from the debt footnote's maturity table. Use principal (face) amounts, not carrying values, and exclude interest, leases and purchase obligations.
- Short-term borrowings: commercial paper outstanding, and the amount drawn on revolving credit facilities.
- Undrawn committed credit lines (available capacity under committed facilities).

Convert every amount to whole US dollars: a table "in millions" showing 9,991 means 9991000000. Use null when the filing does not disclose a figure; use 0 only when the filing says the amount is zero or that nothing is outstanding or drawn. Do not estimate or compute figures the filing does not state, and do not use figures from a different fiscal year.

When you have the figures, call record_debt_structure once. In its notes, name the source URL(s) and the note/table each figure came from."""

RECORD_TOOL_NAME = "record_debt_structure"

# Server tools: Anthropic runs them, so there is no code here to execute them.
WEB_TOOLS = [
    {"type": "web_search_20260209", "name": "web_search", "max_uses": 10},
    {"type": "web_fetch_20260209", "name": "web_fetch", "max_uses": 10},
]

MAX_CONTINUATIONS = 5   # pause_turn resumes before giving up


# ---------------------------------------------------------------------------
# Finding and reading the 10-K
# ---------------------------------------------------------------------------

@dataclass
class TenK:
    accession_number: str
    period_end: date      # balance-sheet date (matches a statement_date)
    filing_date: date
    url: str


def find_latest_10k(cik: str) -> Optional[TenK]:
    """Most recent 10-K in the company's EDGAR submissions, or None if it has none."""
    resp = requests.get(SUBMISSIONS_URL.format(cik=cik), headers=config.SEC_HEADERS)
    resp.raise_for_status()
    recent = resp.json()["filings"]["recent"]
    for i, form in enumerate(recent["form"]):   # newest first
        if form == "10-K":
            accession = recent["accessionNumber"][i]
            return TenK(
                accession_number=accession,
                period_end=datetime.strptime(recent["reportDate"][i], "%Y-%m-%d").date(),
                filing_date=datetime.strptime(recent["filingDate"][i], "%Y-%m-%d").date(),
                url=ARCHIVE_URL.format(cik=int(cik), accession=accession.replace("-", ""),
                                       document=recent["primaryDocument"][i]),
            )
    return None


# ---------------------------------------------------------------------------
# The Claude call
# ---------------------------------------------------------------------------

def record_tool() -> Dict[str, Any]:
    """The custom tool Claude calls with its answer. Strict, so the input matches the schema."""
    schema = ExtractedDebtStructure.model_json_schema()
    schema["additionalProperties"] = False
    return {
        "name": RECORD_TOOL_NAME,
        "description": "Record the debt structure figures you found. Call this once, at the end.",
        "input_schema": schema,
        "strict": True,
        "eager_input_streaming": True,
    }


def extract_debt_structure(ticker: str, period_end: date,
                           client: Optional[anthropic.Anthropic] = None
                           ) -> Tuple[ExtractedDebtStructure, str]:
    """
    Claude researches the debt structure on the web as of the 10-K balance-sheet
    date `period_end`. Returns (figures, model that answered; a fallback model if
    the first one declined). Raises RuntimeError if Claude declines, is cut off,
    or never records an answer; API errors propagate as anthropic.* exceptions.
    """
    client = client or anthropic.Anthropic()   # reads ANTHROPIC_API_KEY
    messages: List[Dict[str, Any]] = [{
        "role": "user",
        "content": f"Company ticker: {ticker}\n"
                   f"Balance-sheet date of its latest 10-K: {period_end.isoformat()}\n\n"
                   "Find this company's debt structure as of that date and record it.",
    }]

    for _ in range(MAX_CONTINUATIONS + 1):
        # Streaming: searches and fetched pages can make one turn slow.
        with client.beta.messages.stream(
            model=DEBT_MODEL,
            max_tokens=32000,
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",                   # retry on another model if this one declines
            output_config={"effort": "high"},      # financial figures: favour accuracy
            system=SYSTEM_PROMPT,
            tools=[*WEB_TOOLS, record_tool()],
            messages=messages,
        ) as stream:
            message = stream.get_final_message()

        if message.stop_reason == "pause_turn":
            # The server-side search loop hit its iteration limit: send the turn back to resume it.
            messages = [messages[0], {"role": "assistant", "content": message.content}]
            continue
        break
    else:
        raise RuntimeError("Claude was still searching after the continuation limit.")

    if message.stop_reason == "refusal":
        category = message.stop_details.category if message.stop_details else None
        raise RuntimeError(f"Claude declined to research the debt structure (category: {category}).")
    if message.stop_reason == "max_tokens":
        raise RuntimeError("Claude's response was cut off before the debt structure was complete.")

    for block in message.content:
        if block.type == "tool_use" and block.name == RECORD_TOOL_NAME:
            # Validate: with eager input streaming the API no longer checks the input for us.
            return ExtractedDebtStructure.model_validate(block.input), message.model
    raise RuntimeError("Claude finished without recording a debt structure.")
