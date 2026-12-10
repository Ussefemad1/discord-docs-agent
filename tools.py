from datetime import datetime
from typing import Annotated
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from langchain_core.tools import tool

from vectorstore import search

SEARCH_DESCRIPTION = (
    "Search the official Discord developer documentation for Activities "
    "(the Embedded App SDK, URL mappings, the Discord proxy, local development, "
    "multiplayer, layout, mobile, growth) and the developer tutorials "
    "(Linked Roles, user-installable apps, Cloudflare Workers hosting, community invites). "
    "Use it for any question about building Discord Activities or following these tutorials. "
    "Pass a detailed, self-contained query, not just keywords. "
    "Returns the most relevant documentation excerpts with their source URLs."
)

RESULTS_FOOTER = (
    "\n\n---\n\nAnswer only from the results above and cite their Source URLs. "
    "If they do not answer the question, say it is not covered in the documentation "
    "you have access to, and stop."
)

TIME_DESCRIPTION = (
    "Get the current date and time in a given IANA timezone. "
    "Use it whenever the answer depends on today's date or the current time."
)


@tool(description=SEARCH_DESCRIPTION)
def search_discord_docs(
    query: Annotated[str, "A full natural-language question or description of what to look up"],
) -> str:
    hits = search(query, k=4)
    if not hits:
        return "No matching documentation found."
    blocks = []
    for i, hit in enumerate(hits, 1):
        blocks.append(
            f"Result {i} (distance {hit['distance']})\n"
            f"Source: {hit['url']}\n"
            f"{hit['text']}"
        )
    return "\n\n---\n\n".join(blocks) + RESULTS_FOOTER


@tool(description=TIME_DESCRIPTION)
def get_time(
    timezone: Annotated[str, "IANA timezone name such as 'Africa/Cairo', 'UTC' or 'America/New_York'"] = "UTC",
) -> str:
    try:
        now = datetime.now(ZoneInfo(timezone))
    except (ZoneInfoNotFoundError, ValueError):
        return f"Unknown timezone '{timezone}'. Use an IANA name like 'Africa/Cairo' or 'UTC'."
    return now.strftime(f"%A, %d %B %Y, %H:%M:%S ({timezone}, UTC%z)")


TOOLS = [search_discord_docs, get_time]


if __name__ == "__main__":
    for t in TOOLS:
        print(t.name, t.args)
    print()
    print(get_time.invoke({"timezone": "Africa/Cairo"}))
    print(get_time.invoke({"timezone": "Mars/Olympus"}))
    print()
    print(search_discord_docs.invoke({"query": "What .env variables does the Linked Roles tutorial need?"})[:1500])
