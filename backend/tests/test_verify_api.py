"""
End-to-end tests of POST /verify with the retrieval layer replaced by canned
evidence, so every result is deterministic.
"""

import httpx
import pytest
from fastapi.testclient import TestClient

import evidence_llm_evaluator as ev
import main
from evidence import Evidence
from retrieval import WikipediaUnavailableError


@pytest.fixture(autouse=True)
def reset_state():
    ev.reset_ollama_state()
    yield
    ev.reset_ollama_state()


@pytest.fixture
def client():
    return TestClient(main.app)


@pytest.fixture
def no_llm(monkeypatch):
    def _fail(claim, sentence):
        raise AssertionError(f"LLM must not be called for: {sentence}")

    monkeypatch.setattr(ev, "evaluate_with_ollama", _fail)


def page(title, content, source="Wikipedia", url=None):
    return Evidence(
        source=source,
        title=title,
        url=url or f"https://en.wikipedia.org/wiki/{title.replace(' ', '_')}",
        content=content,
        published_date=None,
    )


def serve(monkeypatch, wikipedia=(), news=()):
    async def fake_wikipedia(claim, raise_on_error=False):
        return list(wikipedia)

    async def fake_news(claim):
        return list(news)

    monkeypatch.setattr(main, "search_wikipedia", fake_wikipedia)
    monkeypatch.setattr(main, "search_news", fake_news)


def verify(client, claim):
    response = client.post("/verify", json={"claim": claim})
    assert response.status_code == 200, response.text
    return response.json()


# ---------- required case 1 ----------

def test_case1_boils_at_100_at_1_atm_is_verified(client, monkeypatch, no_llm):
    serve(monkeypatch, wikipedia=[
        page("Boiling point", "At standard atmospheric pressure, water boils at 100 \u00b0C (212 \u00b0F)."),
    ])
    body = verify(client, "Water boils at 100 \u00b0C at 1 atm pressure.")
    assert body["verdict"] == "VERIFIED"
    assert body["confidence"] == 80
    assert body["supporting_sources"] == ["Boiling point"]
    assert "100" in body["reasoning"]
    assert body["evidence"][0]["url"].startswith("https://en.wikipedia.org/wiki/")


# ---------- required case 2 ----------

def test_case2_freezes_at_100_is_contradicted(client, monkeypatch, no_llm):
    serve(monkeypatch, wikipedia=[
        page("Freezing", "At standard atmospheric pressure, the normal freezing point of water is 0 \u00b0C."),
    ])
    body = verify(client, "Water freezes at 100 \u00b0C at 1 atm pressure.")
    assert body["verdict"] == "CONTRADICTED"
    assert body["confidence"] >= 80
    assert "0 \u00b0C" in body["reasoning"]


# ---------- required case 3 ----------

def test_case3_always_exactly_100_at_every_altitude_is_contradicted(client, monkeypatch, no_llm):
    serve(monkeypatch, wikipedia=[
        page(
            "Boiling point",
            "The boiling point of a liquid varies with the surrounding pressure. "
            "At higher altitudes the boiling point of water is lower because "
            "atmospheric pressure decreases.",
        ),
    ])
    body = verify(client, "Water always boils at exactly 100 degrees Celsius at every altitude.")
    assert body["verdict"] == "CONTRADICTED"
    assert body["confidence"] >= 68


# ---------- required case 4 ----------

def test_case4_unrelated_claim_and_unrelated_articles(client, monkeypatch, no_llm):
    serve(
        monkeypatch,
        wikipedia=[
            page("Boiling Point (album)", "Boiling Point is the third studio album by a band."),
            page("Water", "Water boils at 100 \u00b0C at sea level. Water is a solvent."),
        ],
        news=[
            page("Local team wins", "Local team wins", source="Google News"),
        ],
    )
    body = verify(client, "The Eiffel Tower is located in Paris.")
    assert body["verdict"] == "INSUFFICIENT EVIDENCE"
    assert body["confidence"] == 0
    assert body["evidence"] == []
    assert body["supporting_sources"] == []


# ---------- required case 5 ----------

def test_case5_historical_and_current_facts(client, monkeypatch, no_llm):
    serve(monkeypatch, wikipedia=[
        page(
            "Celsius",
            "In 1742, Anders Celsius created a scale that was the reverse of "
            "the modern Celsius scale, in which 0 represented the boiling point "
            "of water, while 100 represented the freezing point of water. "
            "Today, water boils at 100 \u00b0C at 1 atm.",
        ),
    ])
    body = verify(client, "Water boils at 100 degrees Celsius.")
    assert body["verdict"] == "VERIFIED"
    assert "historical" in body["reasoning"]


# ---------- the reported bug, end to end ----------

def test_reported_bug_historical_only_is_not_contradicted(client, monkeypatch, no_llm):
    serve(monkeypatch, wikipedia=[
        page(
            "Celsius",
            "In 1742, Swedish astronomer Anders Celsius created a temperature "
            "scale that was the reverse of the modern Celsius scale, in which "
            "0 represented the boiling point of water, while 100 represented "
            "the freezing point of water. Throughout the 19th and the first "
            "half of the 20th centuries, the scale was based on 0 \u00b0C for "
            "the freezing point of water and 100 \u00b0C for the boiling point "
            "of water at 1 atm pressure.",
        ),
    ])
    body = verify(client, '"water boils at 100 degree celcius"')
    assert body["verdict"] != "CONTRADICTED"
    assert body["verdict"] == "INSUFFICIENT EVIDENCE"
    assert body["claim"] == "water boils at 100 degree celcius"
    assert "historical" in body["reasoning"]


# ---------- required case 6 : Ollama unavailable ----------

LLM_ONLY_PAGE = page("Boiling", "Boiling water is used to sterilise surgical instruments.")


@pytest.mark.parametrize(
    "error", [httpx.ConnectError("refused"), httpx.ReadTimeout("timeout")]
)
def test_case6_ollama_down_never_fabricates_a_verdict(client, monkeypatch, error):
    def boom(*args, **kwargs):
        raise error

    monkeypatch.setattr(ev.httpx, "post", boom)
    serve(monkeypatch, wikipedia=[LLM_ONLY_PAGE])
    body = verify(client, "Boiling water sterilises surgical instruments.")
    assert body["verdict"] == "INSUFFICIENT EVIDENCE"
    assert body["confidence"] == 0
    assert "unavailable" in body["reasoning"]


def test_ollama_down_does_not_block_rule_based_verdicts(client, monkeypatch):
    def boom(*args, **kwargs):
        raise httpx.ConnectError("refused")

    monkeypatch.setattr(ev.httpx, "post", boom)
    serve(monkeypatch, wikipedia=[
        page("Boiling point", "At standard atmospheric pressure, water boils at 100 \u00b0C."),
        LLM_ONLY_PAGE,
    ])
    body = verify(client, "Water boils at 100 \u00b0C at 1 atm pressure.")
    assert body["verdict"] == "VERIFIED"


def test_single_llm_judgement_is_not_enough(client, monkeypatch):
    class Reply:
        status_code = 200

        def raise_for_status(self):
            pass

        def json(self):
            return {"response": '{"classification": "SUPPORT", "strength": "STRONG", "reason": "yes"}'}

    monkeypatch.setattr(ev.httpx, "post", lambda *a, **k: Reply())
    serve(monkeypatch, wikipedia=[LLM_ONLY_PAGE])
    body = verify(client, "Boiling water sterilises surgical instruments.")
    assert body["verdict"] == "INSUFFICIENT EVIDENCE"
    assert "single semantic" in body["reasoning"]


def test_two_llm_judgements_can_decide_with_reduced_confidence(client, monkeypatch):
    class Reply:
        status_code = 200

        def raise_for_status(self):
            pass

        def json(self):
            return {"response": '{"classification": "SUPPORT", "strength": "STRONG", "reason": "yes"}'}

    monkeypatch.setattr(ev.httpx, "post", lambda *a, **k: Reply())
    serve(monkeypatch, wikipedia=[
        page("Boiling", "Boiling water is used to sterilise surgical instruments."),
        page(
            "Surgery",
            "Hospitals sterilise surgical instruments in boiling water for at least ten minutes.",
        ),
    ])
    body = verify(client, "Boiling water sterilises surgical instruments.")
    assert body["verdict"] == "VERIFIED"
    assert body["confidence"] == 55


# ---------- confidence and independence ----------

SAME_FACT = "At standard atmospheric pressure, water boils at 100 \u00b0C."


def test_confidence_is_not_driven_by_article_count(client, monkeypatch, no_llm):
    one = [page("Boiling point", SAME_FACT)]
    five = [page(f"Page {i}", SAME_FACT) for i in range(5)]

    serve(monkeypatch, wikipedia=one)
    single = verify(client, "Water boils at 100 \u00b0C at 1 atm pressure.")

    serve(monkeypatch, wikipedia=five)
    repeated = verify(client, "Water boils at 100 \u00b0C at 1 atm pressure.")

    assert single["confidence"] == repeated["confidence"] == 80
    assert "single source family" in repeated["reasoning"]


def test_independent_sources_raise_confidence_modestly(client, monkeypatch, no_llm):
    serve(
        monkeypatch,
        wikipedia=[page("Boiling point", SAME_FACT)],
        news=[
            page(
                "Why water boils",
                "A chemistry explainer says that under normal atmospheric pressure "
                "water boils at 100 \u00b0C, a fact used to calibrate thermometers. "
                "The article goes on to describe many other properties of water "
                "and why cooks and scientists rely on the figure every day, "
                "including how altitude changes the cooking time of pasta.",
                source="Science Weekly",
                url="https://example.org/boil",
            ),
        ],
    )
    body = verify(client, "Water boils at 100 \u00b0C at 1 atm pressure.")
    assert body["verdict"] == "VERIFIED"
    assert body["confidence"] == 85


def test_conflicting_decisive_evidence_is_insufficient(client, monkeypatch, no_llm):
    serve(monkeypatch, wikipedia=[
        page("A", "At standard atmospheric pressure, water boils at 100 \u00b0C."),
        page("B", "At standard atmospheric pressure, water boils at 50 \u00b0C."),
    ])
    body = verify(client, "Water boils at 100 \u00b0C at 1 atm pressure.")
    assert body["verdict"] == "INSUFFICIENT EVIDENCE"
    assert body["confidence"] == 0
    assert "both directions" in body["reasoning"]


def test_news_headline_alone_is_not_evidence(client, monkeypatch, no_llm):
    serve(monkeypatch, news=[
        page(
            "Water boils at 100 degrees Celsius, scientists confirm",
            "Water boils at 100 degrees Celsius, scientists confirm Reuters",
            source="Google News",
        ),
    ])
    body = verify(client, "Water boils at 100 degrees Celsius.")
    assert body["verdict"] == "INSUFFICIENT EVIDENCE"
    assert "headline" in body["reasoning"]


# ---------- response contract / errors ----------

def test_response_has_all_fields_the_frontend_reads(client, monkeypatch, no_llm):
    serve(monkeypatch, wikipedia=[page("Boiling point", SAME_FACT)])
    body = verify(client, "Water boils at 100 \u00b0C at 1 atm pressure.")
    assert set(body) == {
        "claim", "evidence", "verdict", "confidence", "reasoning", "supporting_sources",
    }
    assert body["verdict"] in {"VERIFIED", "CONTRADICTED", "INSUFFICIENT EVIDENCE"}
    assert 0 <= body["confidence"] <= 100
    item = body["evidence"][0]
    assert item["title"] and item["url"] and item["content"] and item["source"]


def test_empty_claim_returns_insufficient(client, monkeypatch):
    serve(monkeypatch)
    body = verify(client, "   ")
    assert body["verdict"] == "INSUFFICIENT EVIDENCE"
    assert body["confidence"] == 0


def test_wikipedia_outage_returns_clear_503(client, monkeypatch):
    async def down(claim, raise_on_error=False):
        raise WikipediaUnavailableError("down")

    async def empty(claim):
        return []

    monkeypatch.setattr(main, "search_wikipedia", down)
    monkeypatch.setattr(main, "search_news", empty)
    response = client.post("/verify", json={"claim": "Water boils at 100 \u00b0C."})
    assert response.status_code == 503
    assert "unreachable" in response.json()["detail"]


def test_wikipedia_outage_with_news_still_answers(client, monkeypatch, no_llm):
    async def down(claim, raise_on_error=False):
        raise WikipediaUnavailableError("down")

    async def some_news(claim):
        return [page("X", "x " * 200, source="Daily News")]

    monkeypatch.setattr(main, "search_wikipedia", down)
    monkeypatch.setattr(main, "search_news", some_news)
    body = verify(client, "Water boils at 100 \u00b0C.")
    assert body["verdict"] == "INSUFFICIENT EVIDENCE"
    assert "Wikipedia could not be reached" in body["reasoning"]
