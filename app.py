from uuid import uuid4

import streamlit as st
from langchain_core.messages import AIMessage, ToolMessage

from rag_agent import MODEL, run

SAMPLES = {
    "Hi, what can you help me with?": "Hi, what can you help me with?",
    "What's today's date?": "What's today's date?",
    "CSP blocks my backend API": (
        "My embedded web app inside Discord gets blocked by the browser's Content Security Policy "
        "whenever it tries to fetch data from my external backend API. Why is this happening and how do I fix it?"
    ),
    "Invalid Shard close code": "What is the Gateway Close Event code for Invalid Shard, and can you reconnect?",
    "What are Linked Roles?": "What are Linked Roles in Discord?",
    ".env for that tutorial + date": (
        "Give me the .env variables needed for that tutorial, with a comment header containing today's date."
    ),
}

st.set_page_config(page_title="Discord Activities Docs Agent", layout="centered")

if "thread_id" not in st.session_state:
    st.session_state.thread_id = uuid4().hex
    st.session_state.history = []


def describe_step(message):
    if isinstance(message, AIMessage) and message.tool_calls:
        return [f"Called `{call['name']}` with `{call['args']}`" for call in message.tool_calls]
    if isinstance(message, ToolMessage):
        return [f"`{message.name}` returned {len(message.content):,} characters"]
    return []


def show_steps(steps):
    if steps:
        with st.expander(f"Tool calls ({sum(s.startswith('Called') for s in steps)})"):
            for step in steps:
                st.markdown(f"- {step}")


with st.sidebar:
    st.header("Discord Docs Agent")
    st.caption(f"LLM: {MODEL} via Ollama")
    st.caption("Embeddings: BAAI/bge-small-en-v1.5 | Vector DB: Chroma (cosine)")
    if st.button("New conversation", width="stretch"):
        st.session_state.thread_id = uuid4().hex
        st.session_state.history = []
        st.rerun()
    st.subheader("Sample questions")
    for label, question in SAMPLES.items():
        if st.button(label, width="stretch"):
            st.session_state.pending = question

st.title("Discord Activities & Tutorials Assistant")
st.caption("Answers come from the official Discord developer docs. Tool calls are shown under each answer.")

for entry in st.session_state.history:
    with st.chat_message(entry["role"]):
        st.markdown(entry["content"])
        show_steps(entry.get("steps"))

question = st.chat_input("Ask about building Discord Activities or the tutorials") or st.session_state.pop("pending", None)

if question:
    st.session_state.history.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        status = st.status("Thinking...")
        steps = []
        answer = ""
        for message in run(question, st.session_state.thread_id):
            for step in describe_step(message):
                steps.append(step)
                status.write(step)
            if isinstance(message, AIMessage) and not message.tool_calls:
                answer = message.content
        calls = sum(s.startswith("Called") for s in steps)
        status.update(label=f"Used {calls} tool call(s)" if calls else "No tools needed", state="complete", expanded=False)
        st.markdown(answer)

    st.session_state.history.append({"role": "assistant", "content": answer, "steps": steps})
