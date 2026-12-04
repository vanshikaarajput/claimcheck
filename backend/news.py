
import asyncio
import httpx
import xml.etree.ElementTree as ET
from urllib.parse import quote, urlparse

from evidence import Evidence


GOOGLE_NEWS_URL = (
    "https://news.google.com/rss/search"
    "?q={}&hl=en-IN&gl=IN&ceid=IN:en"
)

HEADERS = {
    "User-Agent": "Mozilla/5.0 (compatible; ClaimCheck/1.0)"
}

MAX_RESULTS = 5
ARTICLE_TIMEOUT = 12.0
MAX_ARTICLE_CHARS = 12000


def clean_html_text(html: str) -> str:
    """Remove HTML tags and decode common HTML entities."""
    import re
    from html import unescape

    text = re.sub(r"<script[\s\S]*?</script>", " ", html, flags=re.I)
    text = re.sub(r"<style[\s\S]*?</style>", " ", text, flags=re.I)
    text = re.sub(r"<[^>]+>", " ", text)
    text = unescape(text)
    return re.sub(r"\s+", " ", text).strip()


def is_valid_article_url(url: str) -> bool:
    """Accept only normal HTTP/HTTPS article links."""
    try:
        parsed = urlparse(url)
        return parsed.scheme in {"http", "https"} and bool(parsed.netloc)
    except Exception:
        return False


async def fetch_article_content(
    client: httpx.AsyncClient,
    url: str
) -> str:
    """
    Attempt to retrieve article text.

    If the publisher blocks access or returns unusable content,
    return an empty string. A headline is never treated as article text.
    """
    if not is_valid_article_url(url):
        return ""

    try:
        response = await client.get(url, follow_redirects=True)
        response.raise_for_status()

        content_type = response.headers.get("content-type", "").lower()

        if "html" not in content_type:
            return ""

        text = clean_html_text(response.text)

        if len(text) < 300:
            return ""

        return text[:MAX_ARTICLE_CHARS]

    except (httpx.HTTPError, httpx.TimeoutException):
        return ""

    except Exception as error:
        print(f"Article extraction failed: {error}")
        return ""


async def search_news(claim: str) -> list[Evidence]:
    """
    Search Google News RSS and attempt to fetch actual publisher articles.

    Important:
    - Headlines are retained as metadata.
    - Headline-only results are not counted as full article evidence.
    - Article access failures do not create fabricated evidence.
    """

    if not claim or not claim.strip():
        return []

    url = GOOGLE_NEWS_URL.format(quote(claim.strip()))

    try:
        async with httpx.AsyncClient(
            timeout=ARTICLE_TIMEOUT,
            headers=HEADERS,
            follow_redirects=True
        ) as client:

            response = await client.get(url)
            response.raise_for_status()

            try:
                root = ET.fromstring(response.text)
            except ET.ParseError:
                print("Google News returned invalid XML.")
                return []

            items = root.findall(".//item")[:MAX_RESULTS]

            async def process_item(item):
                title = item.findtext("title", "").strip()
                link = item.findtext("link", "").strip()
                published_date = item.findtext("pubDate", "").strip()

                if not title or not link:
                    return None

                content = await fetch_article_content(client, link)

                # Do not present a headline as if it were article evidence.
                if not content:
                    print(f"Article content unavailable: {title}")
                    return None

                return Evidence(
                    source="Google News",
                    title=title,
                    url=link,
                    content=content,
                    published_date=published_date or None
                )

            results = await asyncio.gather(
                *(process_item(item) for item in items),
                return_exceptions=True
            )

            evidence = []

            for result in results:
                if isinstance(result, Evidence):
                    evidence.append(result)
                elif isinstance(result, Exception):
                    print(f"News item processing failed: {result}")

            return evidence

    except httpx.TimeoutException:
        print("Google News request timed out.")
        return []

    except httpx.HTTPError as error:
        print(f"Google News request failed: {error}")
        return []

    except Exception as error:
        print(f"Unexpected news retrieval error: {error}")
        return []
