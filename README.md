# Discord Activities & Tutorials Guide Agent

This project is an agent that helps developers build Discord Activities and follow the official Discord developer tutorials. It answers questions using the Discord API Docs (https://github.com/discord/discord-api-docs) through RAG, and it can also check the current date and time.

The agent has two tools:

- search_discord_docs(query): searches the Activities guides (developers/activities/\*\*/\*.mdx) and the Tutorials (developers/tutorials/\*.mdx)
- get_time(timezone): returns the current date and time for a timezone

Everything runs locally on my laptop. The embedding model runs on the CPU with sentence-transformers, and the LLM is qwen2.5:7b running through Ollama.

## Files

| File | What it is |
|---|---|
| discord_rag.ipynb | The full pipeline with outputs: loading, cleaning, chunking, embedding, storing in Chroma, retrieval tests, the agent graph and the agent traces |
| rag_agent.py | The final RAG agent with the search, both tools and the LangGraph graph. You can also chat with it in the terminal using python rag_agent.py |
| app.py | The Streamlit app (bonus 2) |
| requirements.txt | Python packages |
| .env.example | Settings template for the Ollama model and the default timezone |
| graph.png | Picture of the agent graph |
| screenshots | Screenshots of the Streamlit app |

## How to run it

```bash
git clone --depth 1 https://github.com/discord/discord-api-docs.git
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
ollama pull qwen2.5:7b
```

On macOS or Linux, activate the environment with source .venv/bin/activate and use cp instead of copy.

After that, open discord_rag.ipynb, pick the .venv kernel and run all the cells. The notebook builds the Chroma database (the chroma_db folder), which rag_agent.py and app.py both read from. You don't need a GPU.

---

## 1. Chunking method

I used structure-aware chunking with a size limit. Each document is split on its Markdown headings first, and then any section that is still too long gets split again by size.

The steps are:

1. Split on headings (#, ##, ###, ####) with MarkdownHeaderTextSplitter. Every section of a page becomes its own piece and keeps track of the headings above it.
2. If a section is longer than 1000 characters, split it with RecursiveCharacterTextSplitter (chunk size 1000, overlap 150). This splitter tries to cut at paragraph breaks first, then lines, then sentences, and only cuts words as a last resort.
3. Add the heading path to the start of every chunk, like this:

```text
[Configuring App Metadata for Linked Roles > Running your app > Configure your app]
Copy the randomly generated UUID, and paste it into your .env as COOKIE_SECRET...
```

This gave me 289 chunks from the 18 files. The smallest is 78 characters, the average is 620 and the biggest is 1129.

Why I chose this:

- The Discord docs are already organized by topic, and every topic change has a heading. Splitting at the headings gives chunks that each talk about one thing. A plain fixed-size splitter would cut sections and code blocks in the middle.
- Some pages are long (building-an-activity.mdx is about 32k characters), so I still needed a size limit. One vector for a huge section would mix too many topics together.
- 1000 characters is around 250 tokens, so it fits easily in the embedding model's 512-token limit even with the heading path added. It's also about the size of one subsection in the docs.
- The 150 character overlap means that if a sentence gets cut at the edge of a chunk, it still appears complete in the next one.
- The heading path helps short chunks get found. For example, a chunk that only says "WebRTC is not supported." also carries "Networking > Activity Proxy Considerations > WebRTC", so a question about proxy limitations can still match it.

I also thought about fixed-size chunking (it ignores the structure), recursive splitting on its own (a chunk can end up with the end of one topic and the start of the next one) and semantic chunking (slower, and not really needed when the headings already show where topics change).

One tradeoff is that 14 chunks are under 200 characters, because some sections in the docs really are that short. I kept them as they are, since merging them with the next section would mix unrelated topics.

## 2. Chunk cleaning

My rule for cleaning was that the embedding should represent what the text means, not how the website is built. So I removed everything that's only there for the website, and kept anything that carries meaning.

| What | Before | After | Why |
|---|---|---|---|
| YAML frontmatter | the title and description block at the top of each file | removed from the text, the title is saved as metadata | the title is useful for citing sources, but the YAML syntax is just noise inside a chunk |
| JSX import lines | import {LinkButton} from '/snippets/linkbutton.jsx' | removed | this is website code that never shows up on the page |
| Components with a title | &lt;Card title="Cache Busting" href="..."&gt; | Cache Busting | the title is real content, the rest is layout |
| Other Mintlify tags | &lt;Info&gt;, &lt;/CardGroup&gt;, &lt;Step&gt;, &lt;Warning&gt; | the tag is removed and the text inside is kept | the tag only draws a styled box, but the note inside it often matters |
| Images | \!\[Configuring your URL Mapping\](/images/...png) | Image: Configuring your URL Mapping | the alt text describes the screenshot, the file path doesn't mean anything |
| Video embed | an 18-line YouTubeEmbed block with a chapter list | Video: and the video title | the title is enough |
| Relative links | \[OAuth2 flow\](/developers/topics/oauth2) | OAuth2 flow | internal site paths mean nothing to the model and waste tokens |
| External links | links to GitHub and other sites | kept | they're useful in answers, like the link to the Linked Roles sample repo |
| Dividers and extra blank lines | --- and repeated empty lines | removed | just formatting |

The most important part is that code blocks are never changed. The cleaner keeps track of whether a line is inside a code block and copies those lines exactly. The docs have real code like import {DiscordSDK} from '@discord/embedded-app-sdk' and placeholders like '&lt;YOUR CLIENT ID&gt;'. If the cleaner removed import lines and tags everywhere, it would break those examples and the agent would give broken code.

I found the component names by scanning all the files, and I listed them one by one so nothing else gets removed by accident.

After cleaning, the total size went from 187,152 characters to 164,117. Section 2 of the notebook shows the same page before and after cleaning.

Each cleaned document also gets a URL built from its file path (for example https://discord.com/developers/activities/development-guides/networking), and the agent uses it to cite its sources.

## 3. Embedding model

I used BAAI/bge-small-en-v1.5 with sentence-transformers.

- It's free and runs locally on the CPU. Embedding all 289 chunks took about 40 seconds on my laptop.
- It does very well on retrieval benchmarks (MTEB) for a model this small.
- It has 33M parameters and makes 384-dimensional vectors, so the database stays small and searching is fast.
- Its 512-token limit is well above my chunk size of about 250 tokens.
- It's trained for search. Questions get a prefix before embedding ("Represent this sentence for searching relevant passages: ") and the chunks don't. This is what the BGE authors recommend, and it helps a short question match the paragraph that answers it.

All the vectors are normalized, so cosine distance only compares their direction.

## 4. Vector database

I used Chroma with a persistent client that saves to the chroma_db folder. The distance metric is cosine, set with hnsw:space = cosine.

Cosine distance is 1 minus the cosine similarity. 0 means the same meaning, and a higher number means less related. In this project, good matches are usually between 0.1 and 0.25.

For every chunk, Chroma stores:

| Field | Example |
|---|---|
| id | tutorials/configuring-app-metadata-for-linked-roles.mdx#9 |
| embedding | 384 numbers |
| document | the cleaned chunk text with its heading path |
| metadata | source file, URL, page title and section |

I also added parent section retrieval. The search finds the top 4 chunks, and then each one is expanded to its whole section, with all of that section's chunks in order. I added this after finding a problem while testing: the "Configure your app" section of the Linked Roles tutorial was split into 3 chunks. The search found the first one, which talks about the .env file in general, but not the third one, which has the full .env example. Returning the whole section fixed it. Sections are small (187 of the 227 sections are a single chunk, and the biggest is 3,885 characters), so this doesn't add much text.

## 5. Sample questions and retrieved context

This is the retrieval output from section 6 of the notebook. Each table shows the top 4 results. The notebook shows the beginning of each returned text.

### Docs only: "My embedded web app inside Discord gets blocked by the browser's Content Security Policy whenever it tries to fetch data from my external backend API. Why is this happening and how do I fix it?"

| Rank | Distance | Section |
|---|---|---|
| 1 | 0.223 | Networking > Using External Resources |
| 2 | 0.233 | Building Your First Activity in Discord > Step 5: Authorizing & authenticating users > Calling external resources from your activity |
| 3 | 0.235 | Local Development > Run Your Application Locally > URL Mapping > Exceptions |
| 4 | 0.239 | Local Development > Run Your Application Locally > URL Mapping |

All four are the right sections. Together they explain that Activities are sandboxed behind the Discord proxy, that the sandbox is enforced with a CSP, and that the fix is adding a URL Mapping in the Developer Portal.

### Docs only: "What is the Gateway Close Event code for Invalid Shard, and can you reconnect?"

| Rank | Distance | Section |
|---|---|---|
| 1 | 0.353 | How Activities Work > Activity Lifecycle |
| 2 | 0.355 | Production Readiness > Static IP Addresses |
| 3 | 0.357 | Hosting a Reddit API Discord app on Cloudflare Workers > Code deep dive |
| 4 | 0.363 | Production Readiness > Handling Rate Limits |

Gateway close codes are documented in developers/topics/opcodes-and-status-codes.mdx, which isn't one of the folders this agent searches. I searched all 18 indexed files and "Invalid Shard" doesn't appear in any of them. You can see this in the results too: every distance is above 0.35, while questions the docs can answer get 0.11 to 0.24, and none of the sections are related to the question.

### Both tools, turn 1: "What are Linked Roles in Discord?"

| Rank | Distance | Section |
|---|---|---|
| 1 | 0.108 | Configuring App Metadata for Linked Roles |
| 2 | 0.203 | Configuring App Metadata for Linked Roles > Trying it out > Acquiring the role |
| 3 | 0.212 | Configuring App Metadata for Linked Roles > Registering your metadata schema |
| 4 | 0.224 | Using Community Invites > Understanding Community Invites Features > Role Assignment |

The introduction of the tutorial is an almost perfect match (0.108).

### Both tools, turn 2, as a standalone query: "Linked Roles tutorial .env variables"

| Rank | Distance | Section |
|---|---|---|
| 1 | 0.265 | Configuring App Metadata for Linked Roles |
| 2 | 0.277 | Configuring App Metadata for Linked Roles > Running your app |
| 3 | 0.283 | Configuring App Metadata for Linked Roles > Trying it out > Creating the linked role |
| 4 | 0.293 | Configuring App Metadata for Linked Roles > Registering your metadata schema |

Turn 2 on its own ("Give me the .env variables needed for that tutorial...") can't be searched without knowing which tutorial "that tutorial" is, so I tested it as a standalone query here. All the results come from the right tutorial, but this short query doesn't reach the "Configure your app" section where the .env block is. The query the agent wrote in the trace below ('Linked Roles .env variables Discord tutorial') did find it, which shows how much the wording of a query affects retrieval.

### Time only and no tool

"What's today's date?" and "Hi, what can you help me with?" don't use the docs, so there's no retrieved context for them.

## 6. The agent

The agent is a LangGraph StateGraph in rag_agent.py.

![Agent graph](graph.png)

It has three nodes:

| Node | What it does |
|---|---|
| plan | The LLM fills in a small form for the latest message: does it need the docs, what's the search query (written as a standalone question, so "that tutorial" becomes the actual tutorial name), and does it need the date. If it needs any tools, it creates the tool calls, and it can create both at once |
| tools | A ToolNode that runs the tool calls and adds the results to the conversation |
| agent | The LLM with both tools available. It writes the answer from the tool results, and it can still call more tools if the plan missed something |

The flow is START to plan, then plan goes to tools if tools are needed or straight to agent if not. tools always goes to agent, and agent either calls more tools or finishes.

The graph uses a MemorySaver checkpointer, and every conversation has its own thread_id. That's how a follow-up question like "that tutorial" knows what was said before.

The system prompt tells the agent to:

- search the docs before answering any Discord question, and answer only from the results
- say briefly that something isn't covered if the results don't answer it, and stop there instead of guessing
- only cite URLs that appear in the search results
- call get_time for anything that depends on the date (the default timezone is Africa/Cairo)
- answer greetings directly without using tools

The search results also end with a short reminder to answer only from them.

About the tools:

- search_discord_docs returns up to 4 sections, each with its distance, source URL and text. Its description lists the topics the docs cover, so the LLM knows when to use it.
- get_time uses Python's zoneinfo with names like Africa/Cairo. It defaults to UTC, and if the timezone is wrong it returns an error message instead of crashing, so the LLM can try again.

The LLM is qwen2.5:7b through Ollama, with temperature 0 so the tool choices stay consistent, and a context window of 8192 so several search results fit.

### Why there's a plan node

My first version was a normal ReAct loop where the agent and the tools call each other back and forth. Testing it with a 7B model showed two problems:

1. In longer conversations it sometimes skipped the search. After a couple of turns without tools, it answered the CSP question from general web knowledge. It talked about CORS headers and a "Discord-Proxy" header that doesn't exist. When I asked the same question in a new conversation, it searched and answered correctly.
2. On the .env follow-up it only used one tool, or none. It treated the date as a formatting detail and assumed it already knew the variables from the previous answer, so it made them up.

Making the prompt stricter and adding reminders fixed the date, but it still wouldn't search on the follow-up. What fixed it was splitting the decision into its own step. The plan node asks the same model simple yes/no questions about which tools are needed, with structured JSON output, before it writes anything. Small models are much better at that than at choosing tools while writing an answer. The downside is one extra LLM call per message.

## 7. Agent traces

These come from section 8 of the notebook. Each session is its own conversation, and the Linked Roles session has two turns in the same conversation. The answers are copied exactly as the agent wrote them.

### No tool: "Hi, what can you help me with?"

Tools called: none

Answer:

> Hello! I can help you with questions about building Discord Activities and following the official Discord developer tutorials. Just let me know what you need assistance with, and I'll search the documentation for you.

### Time only: "What's today's date?"

| Tool | Arguments |
|---|---|
| get_time | {'timezone': 'Africa/Cairo'} |

Answer:

> Today's date in Africa/Cairo is Thursday, 10 December 2026.

### Docs only: the CSP question

| Tool | Arguments |
|---|---|
| search_discord_docs | {'query': 'Content Security Policy Discord embedded web app external API'} |

Answer:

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

The answer follows the docs (the proxy, the CSP, URL Mappings and patchUrlMappings) and only links to real pages.

### Docs only: the Invalid Shard question

| Tool | Arguments |
|---|---|
| search_discord_docs | {'query': 'Gateway Close Event Invalid Shard reconnect Discord'} |

Answer:

> The Gateway Close Event code for an Invalid Shard is not explicitly mentioned in the provided documentation. However, the documentation does describe how to handle disconnection and errors, which includes receiving a `[CLOSE, {message: string, code: number}]` message. You can reconnect by handling this event appropriately in your application.
>
> For more details on handling disconnection and reconnection, you can refer to the documentation on the Activity Lifecycle, which mentions the `CLOSE` event and how to respond to it.
>
> Source: [How Activities Work > Activity Lifecycle](https://discord.com/developers/activities/how-activities-work)

The agent correctly says the code isn't in its documentation and doesn't make one up. Earlier versions invented codes like 4001 and long lists of WebSocket codes. It still goes a bit too far after that: the CLOSE message it mentions belongs to the Embedded App SDK lifecycle, not the Gateway, so "you can reconnect" isn't actually backed by the docs. The real answer (close code 4010, and you can't reconnect) is in a part of the docs this agent doesn't search.

### Both tools: Linked Roles (two turns in the same conversation)

Turn 1: "What are Linked Roles in Discord?"

| Tool | Arguments |
|---|---|
| search_discord_docs | {'query': 'Linked Roles in Discord'} |

Answer:

> Linked Roles in Discord are roles that require a user to connect to third-party services and meet certain criteria. Apps can define their own role connection metadata, which admins can use to configure linked roles in servers where that app is installed. The process involves setting up an OAuth2 flow to allow users to authenticate and grant the required `role_connections.write` scope. For more details, you can refer to the following documentation:
>
> - [Configuring App Metadata for Linked Roles](https://discord.com/developers/tutorials/configuring-app-metadata-for-linked-roles)
> - [Using Community Invites](https://discord.com/developers/tutorials/using-community-invites)

Turn 2: "Give me the .env variables needed for that tutorial, with a comment header containing today's date."

| Tool | Arguments |
|---|---|
| search_discord_docs | {'query': 'Linked Roles .env variables Discord tutorial'} |
| get_time | {'timezone': 'Africa/Cairo'} |

The plan node made both calls in one step, and it worked out that "that tutorial" means the Linked Roles tutorial.

Answer:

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

All 5 variables match the tutorial exactly, and the date comes from get_time. It shows the block twice (once without the date and once with it), which is only a formatting issue.

### Summary

| Question | Expected tools | Tools called | Result |
|---|---|---|---|
| Hi, what can you help me with? | none | none | Correct |
| What's today's date? | get_time | get_time | Correct |
| CSP question | search_discord_docs | search_discord_docs | Correct and based on the docs |
| Invalid Shard | search_discord_docs | search_discord_docs | Says it isn't covered, but goes a bit too far after that |
| Linked Roles, turn 1 | search_discord_docs | search_discord_docs | Correct |
| Linked Roles, turn 2 | search_discord_docs and get_time | both | Correct, all 5 variables and today's date |

## Bonus 2: Streamlit app

```bash
streamlit run app.py
```

The app opens at http://localhost:8501. Ollama has to be running, and the chroma_db folder has to exist (the notebook creates it).

- It's a chat that remembers the conversation and uses the same agent as the notebook.
- While the agent works, you can see each tool call live. After the answer, the tool calls are folded into a "Tool calls" box under it.
- The sidebar shows which models are used, has a "New conversation" button, and has buttons for all the sample questions.

![Streamlit app answering the CSP question](screenshots/streamlit-csp.png)

![Streamlit app answering the Linked Roles question](screenshots/streamlit-linked-roles.png)

## Limitations

- The model is small and runs on a CPU. Each answer takes 20 to 60 seconds, and its tool choices get less reliable in long conversations. In a longer Streamlit chat (CSP, then Linked Roles, then the .env follow-up), the plan step sometimes skipped the search on the follow-up and the answer wasn't based on the docs. In a clean two-turn conversation, like in the traces, it works. A bigger or newer model would be more reliable.
- Only the Activities guides and the Tutorials are indexed, so questions about other parts of the API (like Gateway close codes) can't be answered. The agent says so instead of guessing, but not always perfectly.
- Retrieval depends on how the query is worded. A short keyword query can miss a section that a more specific query finds.
