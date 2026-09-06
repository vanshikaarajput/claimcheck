import html
import re


def clean_text(text: str) -> str:
    """
    Removes HTML tags and decodes HTML entities.
    """

    if not text:
        return ""

    # Remove HTML tags
    text = re.sub(r"<[^>]+>", "", text)

    # Convert HTML entities such as &quot; or &amp;
    text = html.unescape(text)

    # Remove unnecessary whitespace
    text = re.sub(r"\s+", " ", text)

    return text.strip()