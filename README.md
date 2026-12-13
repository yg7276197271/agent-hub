# Agent Hub

Eight small LangGraph agents behind one Streamlit app. Each one is a pattern from the course notebooks, running as a small public demo with usage limits.

| # | Page | What it does | LangGraph idea | Saved between visits |
| --- | --- | --- | --- | --- |
| 1 | RAG PDF Chat | Upload one PDF (max 5 MB, 60 pages) and ask about it | Retrieval as a tool (FAISS) | Chat and notes |
| 2 | Tools Chat | Web search, stock price, calculator | Tool calling (ToolNode) | Chat and notes |
| 3 | MCP Math Demo | Math tools served over the Model Context Protocol (stdio) | MCP tools | Chat and notes |
| 4 | Essay Reviewer | Three reviewers grade an essay in parallel, then one verdict (from `5_UPSC_essay_workflow`) | Parallel branches | No |
| 5 | Review Reply | Routes a customer review by sentiment, diagnoses negatives, drafts a reply (from `7_review_reply_workflow`) | Conditional routing | No |
| 6 | Post Writer | A writer and a critic loop up to 3 rounds on a short post (from `8_X_post_generator`) | Evaluate-and-improve loop | No |
| 7 | Approval Chat | A practice stock desk: the graph pauses for your Approve or Decline before a simulated order, nothing is bought (from `chatbot_with_hitl.py`) | Human in the loop (`interrupt`) | Chat, and a pending approval |
| 8 | Blog Writer | Decides whether to search the web, outlines a post, writes 3 to 5 sections in parallel, adds up to 2 diagrams (`gpt-image-2`), offers a download (from `blog-writing-agent-main`) | Orchestrator and workers (`Send`) | No |

Pages 4 to 6 and 8 are one-shot workflows, not chats: nothing is saved, and each run counts like one message against the same limits (`core/workflow.py`). A blog makes many model calls, so it also has its own caps: 1 per visit and 10 a day, 30 web searches a day and 20 diagrams a day. Without a search key, or when searches fail or run out, the blog is written without sources and says so.

## How it behaves

- **Private per visitor.** Each visitor's chat and PDF are separate from everyone else's.
- **Memory (optional).** By default chats live only in memory. If `DATABASE_URL` is set, chats (short-term memory, via a LangGraph checkpointer) and short facts the visitor shares (long-term notes, which they can view and delete) are saved in Postgres for a limited time (chats 30 days, notes 90). They are tied to an anonymous id kept in the browser's local storage, so a different browser starts fresh. A chat paused on an approval is saved too, so a reload keeps the Approve card.
- **Long chats stay short.** Past 12 messages the chat agents fold older messages into a short running summary (about 150 words) and keep the last few verbatim, so cost stays flat and early topics are not forgotten (`core/summary.py`, ported from `5_stm_summarization`). The summary is background for the model, never shown as part of an answer, and a reloaded chat shows a note that earlier messages were summarized.
- **One guard.** Every message or run passes `core/guard.py`, which enforces input length, a per-visit and a daily message cap, and step limits. Resuming a paused approval is not counted again.
- **Safe tools.** Tools come from a read-only allowlist (`core/tools_registry.py`). The one exception is the Approval Chat's `purchase_stock`: it only simulates an order and cannot return without the visitor's yes.

## Run locally

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
copy .streamlit\secrets.toml.example .streamlit\secrets.toml   # then add your keys
.venv\Scripts\python -m streamlit run app.py
```

Tests (no network or API key needed; the model is faked): `pip install -r requirements-dev.txt` then `pytest`. About 40 tests cover the guard, PDF limits, tools, memory, the workflows and the approval pause.

## Layout

```
app.py            home page
pages/            Streamlit screens, one per agent (UI only)
agents/<name>/    LangGraph graphs and tools (no Streamlit imports)
core/             settings, guard, workflow runner, session, memory, persistence, tool allowlist, tracing
tests/
```

Layer rule: `pages` -> `agents` -> `core`; `core` never imports the layers above it (checked by a test).

## Settings

Keys are read only in `core/config.py` from Streamlit secrets or environment variables: `OPENAI_API_KEY`, `ALPHA_VANTAGE_API_KEY`, optional `DATABASE_URL` (Postgres; enables saved chats and notes), optional `LANGCHAIN_API_KEY` (LangSmith project "Agent Hub"), optional `TAVILY_API_KEY` (web research for the Blog Writer). Limits can be overridden with `HUB_MAX_MESSAGES_PER_SESSION`, `HUB_MAX_MESSAGES_PER_DAY`, `HUB_MAX_INPUT_CHARS`, `HUB_STOCK_DAILY_CAP`, `HUB_BLOG_RUNS_PER_DAY`, `HUB_TAVILY_DAILY_CAP`, `HUB_BLOG_MAX_IMAGES` (0 turns diagrams off), `HUB_BLOG_IMAGE_DAILY_CAP`.

Never commit `.env` or `.streamlit/secrets.toml` (both are git-ignored).

## Deploying

Runs on Streamlit Community Cloud (free) with a Neon Postgres database. Put the keys in the app's Secrets box, not in the repo. See the architecture spine and runbook that accompany this repo. Before the link is shared publicly, use a dedicated OpenAI project key with a hard monthly spend limit.

## Local Postgres

Use any Postgres 16, for example the Docker one from the course notebooks (port 5442). Create a database and set `DATABASE_URL=postgresql://user:pass@localhost:5442/agent_hub` in `.env`. Integration test: set `TEST_DATABASE_URL` to a disposable database and run `pytest`.
