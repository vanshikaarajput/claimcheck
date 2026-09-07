import httpx

from evidence import Evidence
from cleaner import clean_text


WIKIPEDIA_API_URL = "https://en.wikipedia.org/w/api.php"

HEADERS = {
    "User-Agent": (
        "ClaimCheck/1.0 "
        "(https://github.com/vanshikaarajput/claimcheck) "
        "httpx"
    )
}


async def get_wikipedia_extract(
    client: httpx.AsyncClient,
    title: str
) -> str:
    """
    Fetch a useful plain-text introduction
    from a Wikipedia page.
    """

    params = {
        "action": "query",
        "prop": "extracts",
        "exintro": "1",
        "explaintext": "1",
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

        pages = data.get(
            "query",
            {}
        ).get(
            "pages",
            {}
        )

        for page in pages.values():

            extract = page.get(
                "extract",
                ""
            )

            if extract:
                return clean_text(extract)

    except httpx.HTTPError as error:

        print(
            f"Wikipedia extract failed for "
            f"{title}: {error}"
        )

    return ""


async def search_wikipedia(
    claim: str
) -> list[Evidence]:
    """
    Search Wikipedia and enrich each result
    with the page introduction.
    """

    search_params = {
        "action": "query",
        "list": "search",
        "srsearch": claim,
        "format": "json",
        "srlimit": 5
    }

    try:

        async with httpx.AsyncClient(
            timeout=15.0,
            headers=HEADERS
        ) as client:

            response = await client.get(
                WIKIPEDIA_API_URL,
                params=search_params
            )

            response.raise_for_status()

            data = response.json()

            results = data.get(
                "query",
                {}
            ).get(
                "search",
                []
            )

            evidence = []

            for result in results:

                title = clean_text(
                    result.get("title", "")
                )

                snippet = clean_text(
                    result.get("snippet", "")
                )

                if not title:
                    continue

                # Fetch actual Wikipedia introduction
                extract = await get_wikipedia_extract(
                    client,
                    title
                )

                # Prefer the longer, richer extract
                content = extract or snippet

                evidence.append(
                    Evidence(
                        source="Wikipedia",
                        title=title,
                        url=(
                            "https://en.wikipedia.org/wiki/"
                            + title.replace(" ", "_")
                        ),
                        content=content,
                        published_date=None
                    )
                )

            return evidence

    except httpx.TimeoutException:

        print("Wikipedia request timed out.")
        return []

    except httpx.HTTPError as error:

        print(
            f"Wikipedia request failed: {error}"
        )

        return []