import asyncio
import re
from urllib.parse import quote

import httpx

from evidence import Evidence
from cleaner import clean_text
from text_utils import (
    CONDITION_WORDS,
    GENERIC_WORDS,
    STOPWORDS,
    UNIT_WORDS,
    clean_claim_text,
    content_terms,
    fix_typos,
    required_terms,
    split_sentences,
)


WIKIPEDIA_API_URL = "https://en.wikipedia.org/w/api.php"

HEADERS = {
    "User-Agent": (
        "ClaimCheck/1.0 "
        "(https://github.com/vanshikaarajput/claimcheck) "
        "httpx"
    )
}

SEARCH_LIMIT = 6
MAX_PAGES = 5
FULL_TEXT_PAGES = 3
INTRO_SENTENCES = 4
BODY_SENTENCES = 6
MAX_SENTENCE_CHARS = 600


class WikipediaUnavailableError(Exception):
    """Wikipedia could not be reached (every request failed)."""


# ============================================================
# QUERY CONSTRUCTION
# ============================================================

_PROPERTY_PHRASES = (
    (re.compile(r"^boil"), "boiling point"),
    (re.compile(r"^(?:freez|frozen)"), "freezing point"),
    (re.compile(r"^melt"), "melting point"),
)


def build_search_queries(claim: str) -> list[str]:
    """
    Build Wikipedia search queries for a claim.

    1. A keyword query: the subject words plus the property as a noun
       ("water boils at 100 degrees" -> "water boiling point").
    2. The typo-corrected claim itself, as a fallback.
    """

    cleaned = fix_typos(clean_claim_text(claim))
    cleaned = re.sub(r"[^\w\s'\-]", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()

    if not cleaned:
        return []

    keywords: list[str] = []
    phrases: list[str] = []

    for word in cleaned.lower().split():

        word = word.strip("'-")

        # single letters are leftovers such as the "C" of "100 \u00b0C"
        if len(word) < 2 or word.isdigit():
            continue

        if (
            word in STOPWORDS
            or word in UNIT_WORDS
            or word in GENERIC_WORDS
            or word in CONDITION_WORDS
        ):
            continue

        phrase = next(
            (
                text
                for pattern, text in _PROPERTY_PHRASES
                if pattern.match(word)
            ),
            None,
        )

        if phrase:
            if phrase not in phrases:
                phrases.append(phrase)
            continue

        if word not in keywords:
            keywords.append(word)

    queries: list[str] = []

    keyword_query = " ".join(keywords[:5] + phrases[:1]).strip()

    if keyword_query:
        queries.append(keyword_query)

    if cleaned.lower() not in {query.lower() for query in queries}:
        queries.append(cleaned)

    return queries


# ============================================================
# WIKIPEDIA REQUESTS
# ============================================================

async def get_wikipedia_extract(
    client: httpx.AsyncClient,
    title: str
) -> str:
    """Fetch a plain-text introduction from a Wikipedia page."""

    params = {
        "action": "query",
        "prop": "extracts",
        "exintro": "1",
        "explaintext": "1",
        "redirects": "1",
        "titles": title,
        "format": "json"
    }

    try:

        response = await client.get(
            WIKIPEDIA_API_URL,
            params=params
        )

        response.raise_for_status()

        data = response.json()

        pages = data.get("query", {}).get("pages", {})

        for page in pages.values():

            extract = page.get("extract", "")

            if extract:
                return clean_text(extract)

    except httpx.HTTPError as error:

        print(
            f"Wikipedia extract failed for "
            f"{title}: {error}"
        )

    return ""


async def _search_titles(
    client: httpx.AsyncClient,
    query: str,
) -> list[dict]:
    """Run one Wikipedia search. Raises httpx.HTTPError on failure."""

    response = await client.get(
        WIKIPEDIA_API_URL,
        params={
            "action": "query",
            "list": "search",
            "srsearch": query,
            "srnamespace": "0",
            "srlimit": SEARCH_LIMIT,
            "format": "json",
        },
    )

    response.raise_for_status()

    return response.json().get("query", {}).get("search", [])


async def _fetch_page_details(
    client: httpx.AsyncClient,
    titles: list[str],
) -> dict[str, dict]:
    """
    One request for the introductions and canonical URLs of many pages.
    Returns {title: {"extract": str, "url": str}}.
    """

    if not titles:
        return {}

    try:

        response = await client.get(
            WIKIPEDIA_API_URL,
            params={
                "action": "query",
                "prop": "extracts|info",
                "exintro": "1",
                "explaintext": "1",
                "exlimit": "max",
                "inprop": "url",
                "redirects": "1",
                "titles": "|".join(titles),
                "format": "json",
                "formatversion": "2",
            },
        )

        response.raise_for_status()

        pages = response.json().get("query", {}).get("pages", [])

    except httpx.HTTPError as error:

        print(f"Wikipedia page details failed: {error}")

        return {}

    details = {}

    for page in pages:

        if page.get("missing"):
            continue

        title = page.get("title", "")

        if title:
            details[title] = {
                "extract": clean_text(page.get("extract", "") or ""),
                "url": page.get("fullurl", ""),
            }

    return details


async def get_wikipedia_full_text(
    client: httpx.AsyncClient,
    title: str,
) -> str:
    """Fetch the complete plain text of one page ('' on failure)."""

    try:

        response = await client.get(
            WIKIPEDIA_API_URL,
            params={
                "action": "query",
                "prop": "extracts",
                "explaintext": "1",
                "exsectionformat": "plain",
                "redirects": "1",
                "titles": title,
                "format": "json",
                "formatversion": "2",
            },
        )

        response.raise_for_status()

        pages = response.json().get("query", {}).get("pages", [])

        for page in pages:

            extract = page.get("extract", "")

            if extract:
                return extract

    except httpx.HTTPError as error:

        print(f"Wikipedia full text failed for {title}: {error}")

    return ""


# ============================================================
# RELEVANCE
# ============================================================

def is_disambiguation(title: str, extract: str) -> bool:
    """Disambiguation / list pages carry no factual evidence."""

    if title.lower().endswith("(disambiguation)"):
        return True

    return "may refer to" in extract[:250].lower()


def page_relevance(claim_terms: set[str], title: str, extract: str) -> float:
    """Share of the claim's terms found in the page title and introduction."""

    if not claim_terms:
        return 0.0

    found = claim_terms & content_terms(f"{title} {extract}")

    return len(found) / len(claim_terms)


def select_body_sentences(
    claim: str,
    full_text: str,
    exclude: set[str],
) -> list[str]:
    """
    Pick the sentences of a long article that actually talk about the claim.
    """

    claim_terms = content_terms(claim)

    if not claim_terms:
        return []

    needed = required_terms(len(claim_terms))
    claim_numbers = set(re.findall(r"\d+(?:\.\d+)?", claim))

    candidates = []

    position = 0

    for paragraph in full_text.split("\n"):

        paragraph = paragraph.strip()

        # Plain-format section headings are short lines without a full stop.
        if len(paragraph) < 40:
            continue

        for sentence in split_sentences(clean_text(paragraph)):

            if len(sentence) > MAX_SENTENCE_CHARS or sentence in exclude:
                continue

            hits = len(claim_terms & content_terms(sentence))

            if hits < needed:
                continue

            score = hits

            if claim_numbers and any(
                number in sentence for number in claim_numbers
            ):
                score += 1

            candidates.append((score, position, sentence))

            position += 1

    best = sorted(candidates, key=lambda item: (-item[0], item[1]))
    best = best[:BODY_SENTENCES]

    return [sentence for _, _, sentence in sorted(best, key=lambda i: i[1])]


def wikipedia_url(title: str, canonical_url: str = "") -> str:
    """A working article link; titles are percent-encoded."""

    if canonical_url:
        return canonical_url

    return (
        "https://en.wikipedia.org/wiki/"
        + quote(title.replace(" ", "_"), safe="_()',:;@$!*-.~")
    )


# ============================================================
# PUBLIC SEARCH
# ============================================================

async def search_wikipedia(
    claim: str,
    raise_on_error: bool = False,
) -> list[Evidence]:
    """
    Search Wikipedia for evidence about a claim.

    * builds keyword queries (typos fixed, property turned into a noun)
    * drops disambiguation pages and pages unrelated to the claim
    * returns each page's introduction plus the body sentences that
      actually discuss the claim
    * keeps real titles and working URLs

    With raise_on_error=True a total outage raises WikipediaUnavailableError;
    otherwise failures return [] (the previous behaviour).
    """

    claim = clean_claim_text(claim)
    queries = build_search_queries(claim)

    if not queries:
        return []

    claim_terms = content_terms(claim)

    try:

        async with httpx.AsyncClient(
            timeout=15.0,
            headers=HEADERS,
            follow_redirects=True,
        ) as client:

            outcomes = await asyncio.gather(
                *(_search_titles(client, query) for query in queries),
                return_exceptions=True,
            )

            results: list[dict] = []
            failures = 0
            seen_titles: set[str] = set()

            for outcome in outcomes:

                if isinstance(outcome, BaseException):
                    failures += 1
                    print(f"Wikipedia search failed: {outcome}")
                    continue

                for result in outcome:

                    title = clean_text(result.get("title", ""))

                    if title and title not in seen_titles:
                        seen_titles.add(title)
                        results.append({
                            "title": title,
                            "snippet": clean_text(
                                result.get("snippet", "")
                            ),
                        })

            if failures == len(queries):

                if raise_on_error:
                    raise WikipediaUnavailableError(
                        "Wikipedia could not be reached."
                    )

                return []

            details = await _fetch_page_details(
                client,
                [result["title"] for result in results[:MAX_PAGES * 2]],
            )

            pages = []

            for result in results:

                title = result["title"]

                detail = details.get(title, {})
                extract = detail.get("extract") or result["snippet"]

                if not extract or is_disambiguation(title, extract):
                    continue

                relevance = page_relevance(claim_terms, title, extract)

                if relevance < 0.5:
                    continue

                pages.append({
                    "title": title,
                    "extract": extract,
                    "url": detail.get("url", ""),
                    "relevance": relevance,
                })

            pages.sort(key=lambda page: -page["relevance"])
            pages = pages[:MAX_PAGES]

            full_texts = await asyncio.gather(
                *(
                    get_wikipedia_full_text(client, page["title"])
                    for page in pages[:FULL_TEXT_PAGES]
                )
            )

            evidence = []

            for index, page in enumerate(pages):

                intro = split_sentences(page["extract"])[:INTRO_SENTENCES]

                body = []

                if index < len(full_texts) and full_texts[index]:
                    body = select_body_sentences(
                        claim,
                        full_texts[index],
                        set(intro),
                    )

                content = " ".join(intro + body).strip()

                if not content:
                    continue

                evidence.append(
                    Evidence(
                        source="Wikipedia",
                        title=page["title"],
                        url=wikipedia_url(page["title"], page["url"]),
                        content=content,
                        published_date=None
                    )
                )

            return evidence

    except WikipediaUnavailableError:

        raise

    except httpx.TimeoutException:

        print("Wikipedia request timed out.")

        if raise_on_error:
            raise WikipediaUnavailableError("Wikipedia timed out.")

        return []

    except httpx.HTTPError as error:

        print(f"Wikipedia request failed: {error}")

        if raise_on_error:
            raise WikipediaUnavailableError(str(error))

        return []
