import os
from datetime import datetime
from typing import Annotated
from uuid import uuid4
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import chromadb
from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langchain_ollama import ChatOllama
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition
from pydantic import BaseModel, Field
from sentence_transformers import SentenceTransformer

load_dotenv()

EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
DB_PATH = "chroma_db"
COLLECTION = "discord_docs"

MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:7b")
DEFAULT_TIMEZONE = os.getenv("DEFAULT_TIMEZONE", "Africa/Cairo")
THINKING = False if MODEL.startswith("qwen3") else None

embedder = SentenceTransformer(EMBEDDING_MODEL)
collection = chromadb.PersistentClient(path=DB_PATH).get_collection(COLLECTION)


def chunk_position(chunk_id):
    return int(chunk_id.rsplit("#", 1)[1])


def full_section(source, section):
    result = collection.get(where={"$and": [{"source": source}, {"section": section}]})
    parts = sorted(zip(result["ids"], result["documents"]), key=lambda p: chunk_position(p[0]))
    texts = [text for _, text in parts]
    return "\n".join([texts[0]] + [text.split("\n", 1)[1] for text in texts[1:]])


def search(query, k=4):
    embedding = embedder.encode([QUERY_PREFIX + query], normalize_embeddings=True)
    result = collection.query(query_embeddings=embedding.tolist(), n_results=k)
    hits = []
    seen = set()
    for meta, distance in zip(result["metadatas"][0], result["distances"][0]):
        key = (meta["source"], meta["section"])
        if key in seen:
            continue
        seen.add(key)
        hits.append({"text": full_section(*key), "distance": round(distance, 3), **meta})
    return hits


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
    hits = search(query)
    if not hits:
        return "No matching documentation found."
    blocks = [
        f"Result {i} (distance {hit['distance']})\nSource: {hit['url']}\n{hit['text']}"
        for i, hit in enumerate(hits, 1)
    ]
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

SYSTEM_PROMPT = f"""You are an assistant for developers building Discord Activities and following the official Discord developer tutorials.

Your knowledge of Discord comes ONLY from the search_discord_docs tool. Discord Activities work differently from normal websites, so general web knowledge is often wrong here.

Rules:
1. For ANY question about Discord, you MUST call search_discord_docs first. Never answer a Discord question from memory.
2. Base your answer only on the search results. Explain what the documentation says, using its terms and steps.
3. If the results do not answer the question, reply in one or two sentences that it is not covered in the documentation you have access to, and stop. Do not add general knowledge, related facts or code.
4. Only cite URLs that appear in the "Source:" lines of the search results. Never invent a URL.
5. For anything that depends on today's date or the current time, call get_time. If the user gives no timezone, use {DEFAULT_TIMEZONE}.
6. For greetings or questions about what you can do, answer directly without calling any tool.
7. Keep answers clear and practical. Include code or config snippets from the documentation when they help."""

PLANNER_PROMPT = """You see the user's recent messages. Decide which tools the assistant needs for the LATEST message only.
Earlier messages are only there to resolve references like 'that tutorial'. The search query must be about what the latest message asks for, not a repeat of an earlier question. If the latest message asks for anything about Discord development (concepts, setup, config, code, env variables, errors), it needs the documentation, even if the topic came up before.
Greetings and questions about what the assistant can do need no tools."""


class Plan(BaseModel):
    needs_docs: bool = Field(description="True if the latest message asks for anything from the Discord developer documentation")
    search_query: str = Field(description=(
        "The LATEST message rewritten as a standalone question for the documentation search. "
        "Keep every specific thing it asks for (variables, config, code, error codes, steps) and replace "
        "references like 'that tutorial' or 'it' with what they refer to. Example: after asking about the "
        "Cloudflare Workers tutorial, 'how do I deploy it?' becomes 'How do I deploy the app in the "
        "Cloudflare Workers tutorial?'. Empty if needs_docs is false"
    ))
    needs_time: bool = Field(description="True if the latest message needs today's date or the current time")


llm = ChatOllama(model=MODEL, temperature=0, num_ctx=8192, reasoning=THINKING)
planner = llm.with_structured_output(Plan)
assistant = llm.bind_tools(TOOLS)


def plan(state: MessagesState):
    questions = [m for m in state["messages"] if isinstance(m, HumanMessage)][-4:]
    decision = planner.invoke([SystemMessage(PLANNER_PROMPT)] + questions)
    calls = []
    if decision.needs_docs and decision.search_query.strip():
        calls.append({"name": "search_discord_docs", "args": {"query": decision.search_query}, "id": f"call_{uuid4().hex[:8]}"})
    if decision.needs_time:
        calls.append({"name": "get_time", "args": {"timezone": DEFAULT_TIMEZONE}, "id": f"call_{uuid4().hex[:8]}"})
    if not calls:
        return {"messages": []}
    return {"messages": [AIMessage(content="", tool_calls=calls)]}


def route_plan(state: MessagesState):
    last = state["messages"][-1]
    return "tools" if isinstance(last, AIMessage) and last.tool_calls else "agent"


def call_model(state: MessagesState):
    messages = [SystemMessage(SYSTEM_PROMPT)] + state["messages"]
    return {"messages": [assistant.invoke(messages)]}


def build_graph():
    graph = StateGraph(MessagesState)
    graph.add_node("plan", plan)
    graph.add_node("tools", ToolNode(TOOLS))
    graph.add_node("agent", call_model)
    graph.add_edge(START, "plan")
    graph.add_conditional_edges("plan", route_plan, ["tools", "agent"])
    graph.add_edge("tools", "agent")
    graph.add_conditional_edges("agent", tools_condition)
    return graph.compile(checkpointer=MemorySaver())


agent = build_graph()


def run(question, thread_id="default"):
    config = {"configurable": {"thread_id": thread_id}}
    for update in agent.stream({"messages": [("user", question)]}, config, stream_mode="updates"):
        for node in update.values():
            if node:
                yield from node["messages"]


def describe(message):
    if isinstance(message, AIMessage) and message.tool_calls:
        return "\n".join(f"  -> {call['name']}({call['args']})" for call in message.tool_calls)
    if isinstance(message, ToolMessage):
        return f"  <- {message.name} returned {len(message.content)} chars"
    return f"\nAgent: {message.content}\n"


if __name__ == "__main__":
    print(f"Model: {MODEL}  (type 'exit' to quit)\n")
    while True:
        question = input("You: ").strip()
        if question.lower() in ("exit", "quit"):
            break
        if question:
            for message in run(question, "cli"):
                print(describe(message))
