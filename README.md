# Agent Hub

Seven small LangGraph agents behind one Streamlit app:

| Page | What it does |
| --- | --- |
| RAG PDF Chat | Upload one PDF (max 5 MB, 60 pages) and ask about it |
| Tools Chat | Web search, stock price, calculator |
| MCP Math Demo | Math tools served over the Model Context Protocol (stdio) |
| Essay Reviewer | Three reviewers grade an essay in parallel, then one verdict (ported from `5_UPSC_essay_workflow`) |
| Review Reply | Routes a customer review by sentiment, diagnoses negatives, drafts a reply (from `7_review_reply_workflow`) |
| Post Writer | A writer and a critic loop up to 3 rounds on a short post (from `8_X_post_generator`) |
| Approval Chat | A practice stock desk: the graph pauses for your Approve or Decline before a simulated order, nothing is bought (from `chatbot_with_hitl.py`) |

Essay Reviewer, Review Reply and Post Writer are one-shot workflows, not chats: nothing is saved, and each run counts like one message against the same limits (`core/workflow.py`).

Each visitor's chat and PDF are private. By default chats live only in memory. If `DATABASE_URL` is set, chats (short-term memory) and short facts the visitor shares (long-term notes, which they can view and delete) are saved in Postgres for a limited time, tied to an anonymous id in the browser's local storage. Every message passes one guard (`core/guard.py`) that enforces input length, a per-visit and a daily message cap, and step limits. Tools are read-only and come from an allowlist (`core/tools_registry.py`).

## Run locally

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
copy .streamlit\secrets.toml.example .streamlit\secrets.toml   # then add your keys
.venv\Scripts\python -m streamlit run app.py
```

Tests (no network or API key needed): `pip install -r requirements-dev.txt` then `pytest`.

## Layout

```
app.py            home page
pages/            Streamlit screens, one per agent (UI only)
agents/<name>/    LangGraph graphs and tools (no Streamlit imports)
core/             settings, guard, session, tool allowlist, tracing
tests/
```

Layer rule: `pages` -> `agents` -> `core`; `core` never imports the layers above it (checked by a test).

## Settings

Keys are read only in `core/config.py` from Streamlit secrets or environment variables: `OPENAI_API_KEY`, `ALPHA_VANTAGE_API_KEY`, optional `DATABASE_URL` (Postgres; enables saved chats and notes), optional `LANGCHAIN_API_KEY` (LangSmith project "Agent Hub"). Limits can be overridden with `HUB_MAX_MESSAGES_PER_SESSION`, `HUB_MAX_MESSAGES_PER_DAY`, `HUB_MAX_INPUT_CHARS`, `HUB_STOCK_DAILY_CAP`.

Never commit `.env` or `.streamlit/secrets.toml` (both are git-ignored).

## Deploying

See the architecture spine and runbook that accompany this repo. Before the link is shared publicly, use a dedicated OpenAI project key with a hard monthly spend limit.

## Local Postgres

Use any Postgres 16, for example the Docker one from the course notebooks (port 5442). Create a database and set `DATABASE_URL=postgresql://user:pass@localhost:5442/agent_hub` in `.env`. Integration test: set `TEST_DATABASE_URL` to a disposable database and run `pytest`.
