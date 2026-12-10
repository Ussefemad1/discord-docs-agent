import os
from uuid import uuid4

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, SystemMessage, ToolMessage
from langchain_ollama import ChatOllama
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition
from pydantic import BaseModel, Field

from tools import TOOLS

load_dotenv()

MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:7b")
DEFAULT_TIMEZONE = os.getenv("DEFAULT_TIMEZONE", "Africa/Cairo")
THINKING = False if MODEL.startswith("qwen3") else None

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

PLANNER_PROMPT = """Decide which tools the assistant needs for the user's LATEST message only.
Earlier answers in the conversation do not count as documentation. If the latest message asks for anything about Discord development (concepts, setup, config, code, env variables, errors), it needs the documentation, even if the topic came up before.
Greetings and questions about what the assistant can do need no tools."""


class Plan(BaseModel):
    needs_docs: bool = Field(description="True if the latest message asks for anything from the Discord developer documentation")
    search_query: str = Field(description="A detailed, standalone search query for the documentation. Replace references like 'that tutorial' with what they refer to. Empty if needs_docs is false")
    needs_time: bool = Field(description="True if the latest message needs today's date or the current time")


llm = ChatOllama(model=MODEL, temperature=0, num_ctx=8192, reasoning=THINKING)
planner = llm.with_structured_output(Plan)
assistant = llm.bind_tools(TOOLS)


def plan(state: MessagesState):
    decision = planner.invoke([SystemMessage(PLANNER_PROMPT)] + state["messages"])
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
