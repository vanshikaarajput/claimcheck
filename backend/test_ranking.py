
import asyncio

from retrieval import search_wikipedia
from news import search_news
from evidence_ranker import rank_evidence


async def main():
    claim = "Water boils at 100 degrees Celsius at standard atmospheric pressure."

    wikipedia, news = await asyncio.gather(
        search_wikipedia(claim),
        search_news(claim),
    )

    all_evidence = wikipedia + news
    ranked = rank_evidence(claim, all_evidence)

    print("\nRetrieved evidence:", len(all_evidence))
    print("Ranked evidence:", len(ranked))

    for item in ranked:
        print("\nSource:", item.source)
        print("Title:", item.title)
        print("Content:", item.content[:250])


if __name__ == "__main__":
    asyncio.run(main())
