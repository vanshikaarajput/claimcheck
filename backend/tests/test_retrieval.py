"""
Retrieval tests against a MOCKED Wikipedia API (no network needed).
"""

import asyncio

import httpx
import pytest

import retrieval

_REAL_CLIENT = httpx.AsyncClient


def install(monkeypatch, handler):
    def factory(*args, **kwargs):
        kwargs["transport"] = httpx.MockTransport(handler)
        return _REAL_CLIENT(*args, **kwargs)

    monkeypatch.setattr(retrieval.httpx, "AsyncClient", factory)


SEARCH_RESULTS = [
    {"title": "Boiling point", "snippet": "boiling"},
    {"title": "Water", "snippet": "water"},
    {"title": "Banana", "snippet": "fruit"},
    {"title": "Boil (disambiguation)", "snippet": "may refer to"},
]

INTROS = {
    "Boiling point": (
        "The boiling point of a substance is the temperature at which it boils. "
        "It depends on the surrounding pressure."
    ),
    "Water": "Water is an inorganic compound that boils and freezes at familiar temperatures.",
    "Banana": "A banana is an elongated edible fruit.",
    "Boil (disambiguation)": "Boil may refer to: a skin infection, or heating water.",
}

WATER_FULL_TEXT = (
    "Water is an inorganic compound that boils and freezes at familiar temperatures.\n"
    "Properties\n"
    "Water boils at 100 \u00b0C at standard atmospheric pressure. "
    "Bananas are rich in potassium and grow in tropical regions. "
    "The Roman aqueducts carried water over long distances.\n"
)


def wikipedia_handler(request: httpx.Request) -> httpx.Response:
    params = dict(request.url.params)

    if params.get("list") == "search":
        return httpx.Response(200, json={"query": {"search": SEARCH_RESULTS}})

    if params.get("prop") == "extracts|info":
        pages = [
            {
                "title": title,
                "extract": INTROS[title],
                "fullurl": f"https://en.wikipedia.org/wiki/{title.replace(' ', '_')}",
            }
            for title in params["titles"].split("|")
            if title in INTROS
        ]
        return httpx.Response(200, json={"query": {"pages": pages}})

    if params.get("prop") == "extracts":
        title = params["titles"]
        text = WATER_FULL_TEXT if title == "Water" else INTROS.get(title, "")
        return httpx.Response(
            200, json={"query": {"pages": [{"title": title, "extract": text}]}}
        )

    return httpx.Response(404)


# ---------- query construction ----------

def test_queries_fix_typos_strip_quotes_and_use_property_noun():
    queries = retrieval.build_search_queries('"water boils at 100 degree celcius"')
    assert queries[0] == "water boiling point"
    assert queries[1] == "water boils at 100 degree celsius"


def test_queries_for_freezing_and_empty_claim():
    assert retrieval.build_search_queries("Water freezes at 100 \u00b0C at 1 atm")[0] == (
        "water freezing point"
    )
    assert retrieval.build_search_queries("   ") == []


# ---------- relevance filtering ----------

def test_unrelated_and_disambiguation_pages_are_dropped(monkeypatch):
    install(monkeypatch, wikipedia_handler)
    results = asyncio.run(retrieval.search_wikipedia("Water boils at 100 degrees Celsius"))
    titles = [item.title for item in results]
    assert "Banana" not in titles
    assert "Boil (disambiguation)" not in titles
    assert set(titles) == {"Boiling point", "Water"}


def test_body_sentences_about_the_claim_are_added(monkeypatch):
    install(monkeypatch, wikipedia_handler)
    results = asyncio.run(retrieval.search_wikipedia("Water boils at 100 degrees Celsius"))
    water = next(item for item in results if item.title == "Water")
    assert "Water boils at 100 \u00b0C at standard atmospheric pressure." in water.content
    assert "potassium" not in water.content
    assert "aqueducts" not in water.content


def test_titles_urls_and_source_are_preserved(monkeypatch):
    install(monkeypatch, wikipedia_handler)
    results = asyncio.run(retrieval.search_wikipedia("Water boils at 100 degrees Celsius"))
    for item in results:
        assert item.source == "Wikipedia"
        assert item.url == f"https://en.wikipedia.org/wiki/{item.title.replace(' ', '_')}"
        assert item.content


def test_url_fallback_is_percent_encoded():
    assert retrieval.wikipedia_url("AC/DC") == "https://en.wikipedia.org/wiki/AC%2FDC"
    assert retrieval.wikipedia_url("Boiling point") == "https://en.wikipedia.org/wiki/Boiling_point"
    assert retrieval.wikipedia_url("X", "https://example.org/x") == "https://example.org/x"


# ---------- failures ----------

def test_total_outage_raises_only_when_asked(monkeypatch):
    def down(request):
        raise httpx.ConnectError("offline")

    install(monkeypatch, down)

    assert asyncio.run(retrieval.search_wikipedia("Water boils at 100 degrees")) == []

    with pytest.raises(retrieval.WikipediaUnavailableError):
        asyncio.run(
            retrieval.search_wikipedia("Water boils at 100 degrees", raise_on_error=True)
        )


def test_one_failing_query_does_not_lose_the_other(monkeypatch):
    calls = {"search": 0}

    def flaky(request):
        params = dict(request.url.params)
        if params.get("list") == "search":
            calls["search"] += 1
            if calls["search"] == 1:
                raise httpx.ConnectError("blip")
        return wikipedia_handler(request)

    install(monkeypatch, flaky)
    results = asyncio.run(
        retrieval.search_wikipedia("Water boils at 100 degrees", raise_on_error=True)
    )
    assert results
