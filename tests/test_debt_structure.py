"""Debt-structure extraction, with EDGAR and the Claude API replaced by fakes (no network, no cost)."""
from datetime import date
from types import SimpleNamespace

import pytest

from merton_dd.data import debt_structure as ds
from merton_dd.db.debt import DebtStructure

EXTRACTED = ds.ExtractedDebtStructure(
    principal_year_1=1, principal_year_2=2, principal_year_3=3, principal_year_4=4,
    principal_year_5=5, principal_thereafter=6, commercial_paper=7, revolver_drawn=None,
    undrawn_committed_lines=8, notes="test",
)


def test_html_to_text_keeps_visible_text_only():
    raw = ("<html><head><style>p{}</style><script>var x=1;</script></head><body>"
           "<ix:header><ix:hidden>HIDDEN XBRL</ix:hidden></ix:header>"
           "<p>Commercial&nbsp;paper of <b>$2.0</b> billion</p>\n\n<td>2027</td><td>9,991</td></body></html>")
    assert ds.html_to_text(raw) == "Commercial paper of $2.0 billion 2027 9,991"


def test_find_latest_10k_skips_other_forms_and_builds_the_url(monkeypatch):
    recent = {
        "form": ["10-Q", "8-K", "10-K", "10-K"],
        "accessionNumber": ["a", "b", "0000320193-26-000026", "old"],
        "reportDate": ["2026-12-27", "2026-11-01", "2026-09-26", "2025-09-27"],
        "filingDate": ["2027-01-30", "2026-11-02", "2026-11-03", "2025-10-31"],
        "primaryDocument": ["q.htm", "k8.htm", "aapl-20260926.htm", "old.htm"],
    }
    response = SimpleNamespace(raise_for_status=lambda: None, json=lambda: {"filings": {"recent": recent}})
    monkeypatch.setattr(ds.requests, "get", lambda url, headers: response)

    tenk = ds.find_latest_10k("0000320193")
    assert tenk.accession_number == "0000320193-26-000026"
    assert tenk.period_end == date(2026, 9, 26) and tenk.filing_date == date(2026, 11, 3)
    assert tenk.url == "https://www.sec.gov/Archives/edgar/data/320193/000032019326000026/aapl-20260926.htm"


def test_find_latest_10k_returns_none_without_a_10k(monkeypatch):
    recent = {"form": ["10-Q"], "accessionNumber": ["a"], "reportDate": ["2026-01-01"],
              "filingDate": ["2026-02-01"], "primaryDocument": ["q.htm"]}
    response = SimpleNamespace(raise_for_status=lambda: None, json=lambda: {"filings": {"recent": recent}})
    monkeypatch.setattr(ds.requests, "get", lambda url, headers: response)
    assert ds.find_latest_10k("1") is None


class FakeClient:
    """Stands in for anthropic.Anthropic: records the request, returns a canned message."""

    def __init__(self, message):
        self.calls = []
        client = self

        class Stream:
            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

            def get_final_message(self):
                return message

        class Messages:
            def stream(self, **kwargs):
                client.calls.append(kwargs)
                return Stream()

        self.beta = SimpleNamespace(messages=Messages())


def message(stop_reason="end_turn", parsed=EXTRACTED, model="claude-opus-5-5", category=None):
    return SimpleNamespace(stop_reason=stop_reason, parsed_output=parsed, model=model,
                           stop_details=SimpleNamespace(category=category) if category else None)


def test_extract_makes_one_structured_call_with_fallbacks():
    client = FakeClient(message())
    result, model = ds.extract_debt_structure("FILING TEXT", "AAPL", client=client)

    assert result == EXTRACTED and model == "claude-opus-5-5"
    assert len(client.calls) == 1
    call = client.calls[0]
    assert call["model"] == ds.DEBT_MODEL
    assert call["output_format"] is ds.ExtractedDebtStructure
    assert call["fallbacks"] == "default"
    assert "server-side-fallback-2026-07-01" in call["betas"]
    assert "FILING TEXT" in call["messages"][0]["content"]


def test_extract_reports_the_fallback_model_that_answered():
    _, model = ds.extract_debt_structure("x", "AAPL", client=FakeClient(message(model="claude-opus-4-8")))
    assert model == "claude-opus-4-8"


@pytest.mark.parametrize("msg, error", [
    (message(stop_reason="refusal", parsed=None, category="cyber"), "declined"),
    (message(stop_reason="max_tokens", parsed=None), "cut off"),
    (message(parsed=None), "no structured"),
])
def test_extract_raises_instead_of_returning_bad_data(msg, error):
    with pytest.raises(RuntimeError, match=error):
        ds.extract_debt_structure("x", "AAPL", client=FakeClient(msg))


def test_schema_allows_null_for_undisclosed_amounts():
    schema = ds.ExtractedDebtStructure.model_json_schema()
    year_1 = schema["properties"]["principal_year_1"]
    assert {"type": "null"} in year_1["anyOf"]
    assert set(schema["required"]) >= {"principal_year_1", "commercial_paper", "notes"}


def test_maturity_schedule_for_future_barrier():
    row = DebtStructure(period_end=date(2026, 9, 26), accession_number="a", filing_date=None,
                        model="m", **EXTRACTED.model_dump())
    assert row.maturity_schedule() == [(1.0, 1), (2.0, 2), (3.0, 3), (4.0, 4), (5.0, 5), (float("inf"), 6)]
    assert row.short_term_borrowings == 7      # revolver None counts as nothing known, CP = 7
