"""Debt-structure research, with EDGAR and the Claude API replaced by fakes (no network, no cost)."""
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


PERIOD_END = date(2026, 9, 26)


class FakeClient:
    """Stands in for anthropic.Anthropic: records each request, returns canned messages in order."""

    def __init__(self, *messages):
        self.calls = []
        replies = list(messages)
        client = self

        class Stream:
            def __init__(self, message):
                self.message = message

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

            def get_final_message(self):
                return self.message

        class Messages:
            def stream(self, **kwargs):
                client.calls.append(kwargs)
                return Stream(replies.pop(0))

        self.beta = SimpleNamespace(messages=Messages())


def record_block(data=None):
    return SimpleNamespace(type="tool_use", name=ds.RECORD_TOOL_NAME,
                           input=(EXTRACTED if data is None else data).model_dump()
                           if not isinstance(data, dict) else data)


def message(stop_reason="tool_use", content=None, model="claude-opus-5-5", category=None):
    if content is None:
        content = [SimpleNamespace(type="server_tool_use", name="web_search"), record_block()]
    return SimpleNamespace(stop_reason=stop_reason, content=content, model=model,
                           stop_details=SimpleNamespace(category=category) if category else None)


def test_extract_asks_claude_to_search_the_web_and_record_the_answer():
    client = FakeClient(message())
    result, model = ds.extract_debt_structure("AAPL", PERIOD_END, client=client)

    assert result == EXTRACTED and model == "claude-opus-5-5"
    assert len(client.calls) == 1
    call = client.calls[0]
    assert call["model"] == ds.DEBT_MODEL
    assert call["fallbacks"] == "default"
    assert "server-side-fallback-2026-07-01" in call["betas"]
    assert "output_format" not in call and "format" not in call["output_config"]   # citations conflict
    tool_types = {t.get("type") for t in call["tools"]}
    assert {"web_search_20260209", "web_fetch_20260209"} <= tool_types
    record = next(t for t in call["tools"] if t.get("name") == ds.RECORD_TOOL_NAME)
    assert record["strict"] is True and record["input_schema"]["additionalProperties"] is False
    prompt = call["messages"][0]["content"]
    assert "AAPL" in prompt and "2026-09-26" in prompt


def test_extract_resumes_a_paused_turn_without_a_new_user_message():
    paused = message(stop_reason="pause_turn", content=[SimpleNamespace(type="server_tool_use", name="web_search")])
    client = FakeClient(paused, message())
    result, _ = ds.extract_debt_structure("AAPL", PERIOD_END, client=client)

    assert result == EXTRACTED
    resumed = client.calls[1]["messages"]
    assert [m["role"] for m in resumed] == ["user", "assistant"]
    assert resumed[1]["content"] is paused.content


def test_extract_gives_up_after_the_continuation_limit():
    paused = [message(stop_reason="pause_turn", content=[]) for _ in range(ds.MAX_CONTINUATIONS + 1)]
    with pytest.raises(RuntimeError, match="still searching"):
        ds.extract_debt_structure("AAPL", PERIOD_END, client=FakeClient(*paused))


def test_extract_reports_the_fallback_model_that_answered():
    _, model = ds.extract_debt_structure("AAPL", PERIOD_END,
                                         client=FakeClient(message(model="claude-opus-4-8")))
    assert model == "claude-opus-4-8"


@pytest.mark.parametrize("msg, error", [
    (message(stop_reason="refusal", content=[], category="cyber"), "declined"),
    (message(stop_reason="max_tokens", content=[]), "cut off"),
    (message(stop_reason="end_turn", content=[SimpleNamespace(type="text", text="I could not find it.")]),
     "without recording"),
])
def test_extract_raises_instead_of_returning_bad_data(msg, error):
    with pytest.raises(RuntimeError, match=error):
        ds.extract_debt_structure("AAPL", PERIOD_END, client=FakeClient(msg))


def test_extract_rejects_tool_input_that_does_not_match_the_schema():
    bad = message(content=[record_block({"principal_year_1": "lots"})])
    with pytest.raises(Exception):
        ds.extract_debt_structure("AAPL", PERIOD_END, client=FakeClient(bad))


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
