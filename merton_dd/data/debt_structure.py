"""Debt structure from the latest 10-K, extracted by Claude.

One LLM call per run: the latest 10-K's text goes to Claude, which returns
the debt maturity ladder and short-term funding as structured output.

Not used by the model yet. The default point is still the constant
H = current liabilities + 0.5 * long-term debt (db.calc.compute_default_points).
This data is stored so a Monte Carlo default barrier can use the maturity
ladder later (see db.debt.DebtStructure.maturity_schedule).
"""
import html
import os
import re
from dataclasses import dataclass
from datetime import date, datetime
from typing import Optional, Tuple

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


SYSTEM_PROMPT = """You extract debt structure figures from a company's 10-K annual report.

Read the filing text and report, as of the balance-sheet date:
- Scheduled principal repayments of debt for each of the next five fiscal years and the total thereafter, from the debt footnote's maturity table. Use principal (face) amounts, not carrying values, and exclude interest, leases and purchase obligations.
- Short-term borrowings: commercial paper outstanding, and the amount drawn on revolving credit facilities.
- Undrawn committed credit lines (available capacity under committed facilities).

Convert every amount to whole US dollars: a table "in millions" showing 9,991 means 9991000000. Use null when the filing does not disclose a figure; use 0 only when the filing says the amount is zero or that nothing is outstanding or drawn. Do not estimate or compute figures the filing does not state."""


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


def html_to_text(raw: str) -> str:
    """Visible text of a 10-K's HTML. Drops scripts, styles and the hidden inline-XBRL header."""
    text = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", raw, flags=re.S | re.I)
    text = re.sub(r"<ix:header>.*?</ix:header>", " ", text, flags=re.S | re.I)
    text = html.unescape(re.sub(r"<[^>]+>", " ", text))
    return re.sub(r"\s+", " ", text).strip()


def fetch_10k_text(tenk: TenK) -> str:
    resp = requests.get(tenk.url, headers=config.SEC_HEADERS)
    resp.raise_for_status()
    return html_to_text(resp.text)


# ---------------------------------------------------------------------------
# The Claude call
# ---------------------------------------------------------------------------

def extract_debt_structure(filing_text: str, ticker: str,
                           client: Optional[anthropic.Anthropic] = None
                           ) -> Tuple[ExtractedDebtStructure, str]:
    """
    One Claude call over the full filing text. Returns (figures, model that answered;
    a fallback model if the first one declined). Raises RuntimeError if Claude
    declines or the output is cut off; API errors propagate as anthropic.* exceptions.
    """
    client = client or anthropic.Anthropic()   # reads ANTHROPIC_API_KEY
    # Streaming: the filing is ~50-150k tokens, which can be slow to process.
    with client.beta.messages.stream(
        model=DEBT_MODEL,
        max_tokens=16000,
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",                   # retry on another model if this one declines
        output_config={"effort": "high"},      # financial figures: favour accuracy
        output_format=ExtractedDebtStructure,
        system=SYSTEM_PROMPT,
        messages=[{
            "role": "user",
            "content": f"<filing ticker=\"{ticker}\">\n{filing_text}\n</filing>\n\n"
                       "Extract the debt structure from this 10-K.",
        }],
    ) as stream:
        message = stream.get_final_message()

    if message.stop_reason == "refusal":
        category = message.stop_details.category if message.stop_details else None
        raise RuntimeError(f"Claude declined to extract the debt structure (category: {category}).")
    if message.stop_reason == "max_tokens":
        raise RuntimeError("Claude's response was cut off before the debt structure was complete.")
    if message.parsed_output is None:
        raise RuntimeError("Claude returned no structured debt data.")
    return message.parsed_output, message.model
