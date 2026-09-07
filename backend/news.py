import httpx
import xml.etree.ElementTree as ET
from urllib.parse import quote

from evidence import Evidence


GOOGLE_NEWS_URL = (
    "https://news.google.com/rss/search"
    "?q={}&hl=en-IN&gl=IN&ceid=IN:en"
)


async def search_news(claim: str) -> list[Evidence]:

    url = GOOGLE_NEWS_URL.format(quote(claim))

    try:

        async with httpx.AsyncClient(
            timeout=20.0,
            headers={
                "User-Agent": "Mozilla/5.0"
            }
        ) as client:

            response = await client.get(url)

            response.raise_for_status()

    except httpx.TimeoutException:

        print("Google News request timed out.")
        return []

    except httpx.HTTPError as error:

        print(f"Google News request failed: {error}")
        return []

    try:

        root = ET.fromstring(response.text)

    except ET.ParseError:

        print("Google News returned invalid XML.")
        return []

    evidence = []

    for item in root.findall(".//item")[:5]:

        title = item.findtext("title", "")
        link = item.findtext("link", "")
        published_date = item.findtext("pubDate", "")

        evidence.append(
            Evidence(
                source="Google News",
                title=title,
                url=link,
                content=title,
                published_date=published_date
            )
        )

    return evidence