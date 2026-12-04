from pydantic import BaseModel
from typing import Optional


class Evidence(BaseModel):
    source: str
    title: str
    url: str
    content: str
    published_date: Optional[str] = None