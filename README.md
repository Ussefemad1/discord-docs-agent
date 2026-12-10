# Discord Activities & Tutorials Guide Agent

A LangGraph agent that helps developers build Discord Activities and follow the official Discord developer tutorials. It answers from the [Discord API Docs](https://github.com/discord/discord-api-docs) using RAG, and it can look up the current date and time.

The agent has two tools:

- `search_discord_docs(query)`: RAG over the Activities guides (`developers/activities/**/*.mdx`) and the Tutorials (`developers/tutorials/*.mdx`)
- `get_time(timezone)`: the current date and time in an IANA timezone

Everything runs locally: the embedding model on CPU through sentence-transformers, and the LLM (`qwen2.5:7b`) through Ollama.

## Repository structure

| File | Purpose |
|---|---|
| `discord_rag.ipynb` | The pipeline, run with outputs: loading, cleaning, chunking, embedding, Chroma indexing, retrieval samples, agent graph and agent traces |
| `rag_agent.py` | The final RAG agent: search, both tools, and the LangGraph graph. Also works as a terminal chat (`python rag_agent.py`) |
| `app.py` | Streamlit chat app (bonus 2) |
| `requirements.txt` | Python dependencies |
| `.env.example` | Settings template (Ollama model and default timezone) |
| `graph.png` | Picture of the agent graph |
| `screenshots/` | Streamlit app screenshots |

## Setup

```bash
git clone --depth 1 https://github.com/discord/discord-api-docs.git
python -m venv .venv
.venv\Scripts\activate          # Windows
source .venv/bin/activate       # macOS / Linux
pip install -r requirements.txt
cp .env.example .env

ollama pull qwen2.5:7b
```

Then open `discord_rag.ipynb`, select the `.venv` kernel and run all cells. The notebook builds the Chroma database (`chroma_db/`) that `rag_agent.py` and `app.py` read from. No GPU is needed.

---

## 1. Chunking method

**Method: structure-aware hybrid chunking.** Documents are split on Markdown headings first, and any section that is still long is then split by size.

1. **Header split** (`MarkdownHeaderTextSplitter` on `#`, `##`, `###`, `####`): every section of a page becomes its own piece and keeps its heading hierarchy as metadata.
2. **Size split** (`RecursiveCharacterTextSplitter`, `chunk_size=1000`, `chunk_overlap=150`): only for sections longer than 1000 characters. It cuts at the most natural boundary available (paragraph, then line, then sentence, then word).
3. **Heading path prefix**: every chunk starts with its location in the docs, for example:

```text
[Configuring App Metadata for Linked Roles > Running your app > Configure your app]
Copy the randomly generated UUID, and paste it into your `.env` as `COOKIE_SECRET`...
```

**Result:** 289 chunks from 18 files (min 78, average 620, max 1129 characters).

**Why this method:**

- **The docs are already organized by topic.** The authors mark each topic change with a heading, so splitting there gives chunks that are each about one thing. A fixed-size splitter would cut through the middle of sections and code blocks.
- **The size limit is a safety net.** Some pages are long (`building-an-activity.mdx` is 32k characters), and one vector for a whole long section would blur several topics together.
- **1000 characters** is roughly 250 tokens, well under the 512-token limit of the embedding model even with the heading prefix. It is also about the size of one docs subsection.
- **150 characters of overlap** means a sentence cut at a chunk boundary still appears complete in one of the two chunks.
- **The heading path makes small chunks findable.** A chunk like `WebRTC is not supported.` carries `Networking > Activity Proxy Considerations > WebRTC` into its embedding, so a question about proxy restrictions can still reach it.

**Alternatives considered:** fixed-size chunking (ignores structure), recursive splitting alone (a chunk can mix the end of one topic with the start of the next), and semantic chunking (slower, needs embeddings at chunking time, and adds little when headings already mark topic changes).

**Tradeoff:** 14 chunks are under 200 characters because some sections really are that short. I kept them separate instead of merging them with neighbours, because merging would mix unrelated topics.

## 2. Chunk cleaning

The rule behind every change: **the embedding should capture what the text means, not how the website is built.** Plumbing is removed, and anything that carries meaning is kept.

| What | Before | After | Why |
|---|---|---|---|
| YAML frontmatter | `---` `title: ...` `description: ...` `---` | Removed from the text, title saved as metadata | The title is useful for citing sources, but the `title:` syntax is noise inside a chunk |
| JSX import lines | `import {LinkButton} from '/snippets/linkbutton.jsx'` | Removed | Website code that never appears on the rendered page |
| Components with a title | `<Card title="Cache Busting" href="..." icon={<WrenchIcon />}>` | `Cache Busting` | The title is content, the rest is layout |
| Other Mintlify tags | `<Info>`, `</CardGroup>`, `<Step>`, `<Warning>` | Removed, inner text kept | The tag only draws a styled box. The note inside it often matters |
| Images | `![Configuring your URL Mapping](/images/...png)` and `<img alt="...">` | `Image: Configuring your URL Mapping` | The alt text describes the screenshot, the file path means nothing |
| Video embed (18 lines) | `<YouTubeEmbed src=... chapters={...} />` | `Video: <title>` | The title is enough, the chapter list is noise |
| Relative links | `[OAuth2 flow](/developers/topics/oauth2)` | `OAuth2 flow` | Internal site paths mean nothing to the model and waste tokens |
| External links | `[repo](https://github.com/...)` | Kept | Useful in answers, for example the Linked Roles sample repo |
| `---` dividers, extra blank lines | | Removed | Pure formatting |

**Code blocks are never modified.** The cleaner tracks whether each line is inside a fenced code block and copies those lines unchanged. The docs contain real code such as `import {DiscordSDK} from '@discord/embedded-app-sdk';` and placeholders like `'<YOUR CLIENT ID>'`. A careless cleaner would delete them and the agent would return broken examples.

The component names were found by scanning every file, and they are listed explicitly so nothing else gets removed by accident.

**Result:** 187,152 characters before cleaning, 164,117 after. Section 2 of the notebook shows the same page before and after cleaning.

Each cleaned document also gets a `url` built from its path (for example `https://discord.com/developers/activities/development-guides/networking`), which the agent cites in its answers.

## 3. Embedding model

**`BAAI/bge-small-en-v1.5`** through sentence-transformers.

- **Free and local.** It runs on CPU: embedding all 289 chunks took about 40 seconds on a laptop.
- **Strong retrieval quality for its size.** It is one of the best small models on the MTEB retrieval benchmarks.
- **Small and fast.** 33M parameters and 384-dimensional vectors keep the database small and searches quick.
- **Fits the chunks.** Its 512-token input limit is well above our roughly 250-token chunks.
- **Built for search.** Queries are embedded with BGE's recommended prefix, `Represent this sentence for searching relevant passages: `, while chunks are embedded without it. This tells the model that a short question should match the passage that answers it.

All embeddings are L2-normalized (`normalize_embeddings=True`), so cosine distance only compares direction.

## 4. Vector database

**Chroma** (`chromadb.PersistentClient`, saved to `chroma_db/`), with **cosine distance** (`metadata={"hnsw:space": "cosine"}`).

Cosine distance is `1 - cosine similarity`: 0 means the same meaning, and higher values mean less related. With normalized BGE vectors, good matches land around 0.1 to 0.25 in this project.

Each chunk is stored with:

| Field | Example |
|---|---|
| `id` | `tutorials/configuring-app-metadata-for-linked-roles.mdx#9` |
| `embedding` | 384 numbers |
| `document` | The cleaned chunk text with its heading path |
| `metadata` | `source`, `url`, `title`, `section` |

**Parent section retrieval.** Search returns the top 4 chunks, and each hit is then expanded to **every chunk of its section**, in order. I added this after finding a retrieval gap: the "Configure your app" section of the Linked Roles tutorial is split into 3 chunks, and the search found the first one (about `.env` in general) but not the third (the full `.env` example). Expanding to the whole section returns all of it. The sections are small (187 of 227 are a single chunk, the largest is 3,885 characters), so this costs little context.

## 5. Sample questions and retrieved context

Retrieval output from section 6 of the notebook. The table lists the top 4 hits for each question. The notebook shows the start of each returned text.

**Docs only: "My embedded web app inside Discord gets blocked by the browser's Content Security Policy whenever it tries to fetch data from my external backend API. Why is this happening and how do I fix it?"**

| Rank | Distance | Section |
|---|---|---|
| 1 | 0.223 | Networking > Using External Resources |
| 2 | 0.233 | Building Your First Activity in Discord > Step 5: Authorizing & authenticating users > Calling external resources from your activity |
| 3 | 0.235 | Local Development > Run Your Application Locally > URL Mapping > Exceptions |
| 4 | 0.239 | Local Development > Run Your Application Locally > URL Mapping |

All four are the right sections. Together they explain that Activities are sandboxed behind the Discord proxy, that the sandbox is enforced by a CSP, and that the fix is a URL Mapping in the Developer Portal.

**Docs only: "What is the Gateway Close Event code for Invalid Shard, and can you reconnect?"**

| Rank | Distance | Section |
|---|---|---|
| 1 | 0.353 | How Activities Work > Activity Lifecycle |
| 2 | 0.355 | Production Readiness > Static IP Addresses |
| 3 | 0.357 | Hosting a Reddit API Discord app on Cloudflare Workers > Code deep dive |
| 4 | 0.363 | Production Readiness > Handling Rate Limits |

Gateway close codes are documented in `developers/topics/opcodes-and-status-codes.mdx`, which is outside the indexed folders. A search of all 18 indexed files confirms that "Invalid Shard" appears in none of them. The retrieval reflects this: every distance is above 0.35, compared with 0.11 to 0.24 for questions the docs do answer, and none of the sections are related.

**Both tools, turn 1: "What are Linked Roles in Discord?"**

| Rank | Distance | Section |
|---|---|---|
| 1 | 0.108 | Configuring App Metadata for Linked Roles |
| 2 | 0.203 | Configuring App Metadata for Linked Roles > Trying it out > Acquiring the role |
| 3 | 0.212 | Configuring App Metadata for Linked Roles > Registering your metadata schema |
| 4 | 0.224 | Using Community Invites > Understanding Community Invites Features > Role Assignment |

The tutorial introduction is an almost exact match (0.108).

**Both tools, turn 2, as a standalone query: "Linked Roles tutorial .env variables"**

| Rank | Distance | Section |
|---|---|---|
| 1 | 0.265 | Configuring App Metadata for Linked Roles |
| 2 | 0.277 | Configuring App Metadata for Linked Roles > Running your app |
| 3 | 0.283 | Configuring App Metadata for Linked Roles > Trying it out > Creating the linked role |
| 4 | 0.293 | Configuring App Metadata for Linked Roles > Registering your metadata schema |

Turn 2 on its own ("Give me the .env variables needed for that tutorial...") cannot be searched without knowing what "that tutorial" means, so it is shown here as a standalone query. All hits come from the right tutorial, but this short keyword query does not reach the "Configure your app" section with the `.env` block. The agent's own query in the trace below (`'Linked Roles .env variables Discord tutorial'`) did return it, which shows how sensitive retrieval is to query wording.

**Time only ("What's today's date?") and no tool ("Hi, what can you help me with?")** do not use the docs, so there is no retrieved context for them.

## 6. The agent

The agent is a LangGraph `StateGraph` defined in `rag_agent.py`.

![Agent graph](graph.png)

| Node | What it does |
|---|---|
| `plan` | The LLM fills in a small structured form for the latest message: `needs_docs`, `search_query` (a standalone query with references like "that tutorial" resolved) and `needs_time`. If any tool is needed, it creates the tool calls, both at once when needed |
| `tools` | A `ToolNode` that runs the requested tools and adds their results to the conversation |
| `agent` | The LLM with both tools bound. It writes the answer from the tool results and can still call more tools if the plan missed something |

Edges: `START → plan`, then `plan → tools` if tools are needed or `plan → agent` if not, `tools → agent`, and `agent → tools` or `agent → END` through `tools_condition`.

**Memory:** the graph is compiled with a `MemorySaver` checkpointer. Every conversation has a `thread_id`, so a follow-up like "that tutorial" sees the earlier turns.

**System prompt rules:** search before answering any Discord question and answer only from the results; if the results do not answer the question, say so briefly and stop; only cite URLs from the results' `Source:` lines; call `get_time` for anything date-related (default timezone `Africa/Cairo`); answer greetings directly without tools. The search results also end with a short reminder to answer only from them.

**Tools:**

- `search_discord_docs(query)` returns up to 4 sections, each with its distance, source URL and text. Its description lists the topics the docs cover, so the LLM knows when the tool applies.
- `get_time(timezone)` uses Python's `zoneinfo` with IANA names, defaults to `UTC`, and returns an error message instead of crashing on an unknown timezone, so the LLM can retry.

**LLM:** `qwen2.5:7b` through Ollama, `temperature=0` for consistent tool decisions and `num_ctx=8192` so several search results fit in context.

### Why the graph has a `plan` node

The first version was a standard ReAct loop (`agent ⇄ tools`). Testing with a 7B local model exposed two failures:

1. **Skipped searches in longer conversations.** After a few turns that used no tools, the model answered the CSP question from general web knowledge (CORS headers and a made-up `Discord-Proxy` header) instead of searching. Asked in a fresh conversation, it searched and answered correctly.
2. **Only one tool on compound follow-ups.** For "Give me the .env variables needed for that tutorial, with a comment header containing today's date", it either called no tool or only `get_time`, then invented the variables. It treated the date as a formatting detail and assumed it already knew the variables from the previous turn.

Stricter prompt rules and reminders improved the date handling but did not fix the search. Splitting the decision into its own step did: the `plan` node asks the same model a narrow yes/no question per tool, with constrained JSON output (`with_structured_output`), before any answer is written. Small models are far more reliable at that than at choosing tools while writing free text. The cost is one extra LLM call per message.

## 7. Agent traces

From section 8 of the notebook. Each session is a separate conversation thread, and the Linked Roles session has two turns in the same thread.

### No tool: "Hi, what can you help me with?"

**Tools called:** none

**Answer:**
> Hello! I can help you with questions about building Discord Activities and following the official Discord developer tutorials. Just let me know what you need assistance with, and I'll search the documentation for you.

### Time only: "What's today's date?"

**Tools called:**

| Tool | Arguments |
|---|---|
| `get_time` | `{'timezone': 'Africa/Cairo'}` |

**Answer:**
> Today's date in Africa/Cairo is Thursday, 10 December 2026.

### Docs only: CSP question

**Tools called:**

| Tool | Arguments |
|---|---|
| `search_discord_docs` | `{'query': 'Content Security Policy Discord embedded web app external API'}` |

**Answer:**
> The issue you're facing is due to the sandboxing of your embedded web app via the Discord proxy, which enforces a Content Security Policy (CSP) to block external URLs. To resolve this, you need to configure URL mappings in the Discord Developer Portal to allow your app to make requests to your external backend API.
>
> Here's how you can do it:
>
> 1. In the Discord Developer Portal, create a URL mapping with the `PREFIX` set to the path you want to use in your app, and the `TARGET` set to your external API domain.
> 2. In your code, when initializing the SDK, use the `patchUrlMappings` API to apply the mappings. Here's an example:
>
> ```javascript
> import {patchUrlMappings} from '@discord/embedded-app-sdk';
> const isProd = process.env.NODE_ENV === 'production'; // Actual dev/prod env check may vary for you
> async function setupApp() {
>   if (isProd) {
>     patchUrlMappings([{prefix: '/api', target: 'https://your-backend-api.com'}]);
>   }
>   // start app initialization after this....
> }
> ```
>
> For more details, refer to the following sources:
> - [Networking > Using External Resources](https://discord.com/developers/activities/development-guides/networking)
> - [Local Development > Run Your Application Locally > URL Mapping](https://discord.com/developers/activities/development-guides/local-development)
> - [Local Development > Run Your Application Locally > URL Mapping > Exceptions](https://discord.com/developers/activities/development-guides/local-development)

The answer follows the docs (proxy, CSP, URL Mappings, `patchUrlMappings`) and cites only real source URLs.

### Docs only: Invalid Shard question

**Tools called:**

| Tool | Arguments |
|---|---|
| `search_discord_docs` | `{'query': 'Gateway Close Event Invalid Shard reconnect Discord'}` |

**Answer:**
> The Gateway Close Event code for an Invalid Shard is not explicitly mentioned in the provided documentation. However, the documentation does describe how to handle disconnection and errors, which includes receiving a `[CLOSE, {message: string, code: number}]` message. You can reconnect by handling this event appropriately in your application.
>
> For more details on handling disconnection and reconnection, you can refer to the documentation on the Activity Lifecycle, which mentions the `CLOSE` event and how to respond to it.
>
> Source: [How Activities Work > Activity Lifecycle](https://discord.com/developers/activities/how-activities-work)

The agent correctly says the code is not in its documentation and does not invent one. Earlier versions made up codes such as `4001` and lists of WebSocket codes. It then over-reaches slightly: the `CLOSE` message it cites belongs to the Embedded App SDK's lifecycle, not to the Gateway, so "you can reconnect" is not supported by the docs. The correct answer (close code 4010, no reconnect) lives in a part of the docs outside this agent's scope.

### Both tools: Linked Roles (two turns, same thread)

**Turn 1: "What are Linked Roles in Discord?"**

**Tools called:**

| Tool | Arguments |
|---|---|
| `search_discord_docs` | `{'query': 'Linked Roles in Discord'}` |

**Answer:**
> Linked Roles in Discord are roles that require a user to connect to third-party services and meet certain criteria. Apps can define their own role connection metadata, which admins can use to configure linked roles in servers where that app is installed. The process involves setting up an OAuth2 flow to allow users to authenticate and grant the required `role_connections.write` scope. For more details, you can refer to the following documentation:
>
> - [Configuring App Metadata for Linked Roles](https://discord.com/developers/tutorials/configuring-app-metadata-for-linked-roles)
> - [Using Community Invites](https://discord.com/developers/tutorials/using-community-invites)

**Turn 2: "Give me the .env variables needed for that tutorial, with a comment header containing today's date."**

**Tools called:**

| Tool | Arguments |
|---|---|
| `search_discord_docs` | `{'query': 'Linked Roles .env variables Discord tutorial'}` |
| `get_time` | `{'timezone': 'Africa/Cairo'}` |

Both calls were made in one step by the `plan` node, which also resolved "that tutorial" to Linked Roles.

**Answer:**
> Based on the documentation, the `.env` variables needed for the tutorial are as follows:
>
> ```env
> # .env
> DISCORD_CLIENT_ID: <your OAuth2 client Id>
> DISCORD_CLIENT_SECRET: <your OAuth2 client secret>
> DISCORD_TOKEN: <your bot token>
> DISCORD_REDIRECT_URI: https://<your-project-name>.glitch.me/discord-oauth-callback
> COOKIE_SECRET: <random generated UUID>
> ```
>
> Here is the header with today's date:
>
> ```env
> # December 10, 2026
> DISCORD_CLIENT_ID: <your OAuth2 client Id>
> DISCORD_CLIENT_SECRET: <your OAuth2 client secret>
> DISCORD_TOKEN: <your bot token>
> DISCORD_REDIRECT_URI: https://<your-project-name>.glitch.me/discord-oauth-callback
> COOKIE_SECRET: <random generated UUID>
> ```
>
> For more details, refer to the following documentation:
>
> - [Configuring App Metadata for Linked Roles](https://discord.com/developers/tutorials/configuring-app-metadata-for-linked-roles)

All 5 variables match the tutorial exactly, and the date comes from `get_time`. The answer prints the block twice (without and with the header), which is a style issue only.

### Summary

| Question | Expected tools | Tools called | Result |
|---|---|---|---|
| Hi, what can you help me with? | none | none | Correct |
| What's today's date? | `get_time` | `get_time` | Correct |
| CSP question | `search_discord_docs` | `search_discord_docs` | Correct, grounded in the docs |
| Invalid Shard | `search_discord_docs` | `search_discord_docs` | Says it is not covered, with a small over-reach |
| Linked Roles, turn 1 | `search_discord_docs` | `search_discord_docs` | Correct |
| Linked Roles, turn 2 | `search_discord_docs` + `get_time` | both | Correct, all 5 variables and today's date |

## Bonus 2: Streamlit app

```bash
streamlit run app.py
```

The app opens at `http://localhost:8501`. It needs Ollama running and the `chroma_db/` folder built by the notebook.

- Chat interface with memory, using the same agent as the notebook
- Tool calls shown live while the agent works, then collapsed into a "Tool calls" box under each answer
- Sidebar with model information, a "New conversation" button and one-click buttons for every sample question

![Streamlit app answering the CSP question](screenshots/streamlit-csp.png)

![Streamlit app answering the Linked Roles question](screenshots/streamlit-linked-roles.png)

## Limitations

- **Small local model.** `qwen2.5:7b` on CPU takes 20 to 60 seconds per answer, and its tool decisions are less reliable in long conversations. In a longer Streamlit conversation (CSP, then Linked Roles, then the `.env` follow-up) the planner sometimes skipped the search on the follow-up and the answer was not grounded. In a clean two-turn conversation, as in the traces, it works. A larger or newer model would be more reliable.
- **Scope.** Only the Activities guides and Tutorials are indexed, so questions about other parts of the API (such as Gateway close codes) cannot be answered. The agent says so instead of guessing, though not always perfectly.
- **Query sensitivity.** Retrieval depends on query wording: a short keyword query can miss a section that a more specific query finds.
