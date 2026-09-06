from cleaner import clean_text
import httpx
from evidence import Evidence


WIKIPEDIA_API_URL = "https://en.wikipedia.org/w/api.php"

HEADERS = {
    "User-Agent": (
        "ClaimCheck/1.0 "
        "(https://github.com/vanshikaarajput/claimcheck) "
        "httpx"
    )
}


async def search_wikipedia(claim: str) -> list[Evidence]:
    params = {
        "action": "query",
        "list": "search",
        "srsearch": claim,
        "format": "json",
        "srlimit": 3
    }

    async with httpx.AsyncClient(
        timeout=10.0,
        headers=HEADERS
    ) as client:

        response = await client.get(
            WIKIPEDIA_API_URL,
            params=params
        )

        response.raise_for_status()

        data = response.json()

    results = data.get("query", {}).get("search", [])

    evidence = []

    for result in results:
        title = result.get("title", "")

        evidence.append(
            Evidence(
                source="Wikipedia",
                title=title,
                url=f"https://en.wikipedia.org/wiki/{title.replace(' ', '_')}",
                content=clean_text(result.get("snippet", "")),
                published_date=None
            )
        )

    return evidence