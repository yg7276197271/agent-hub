"""Typed settings. The only module that reads secrets or the environment (AD-5)."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import lru_cache

from dotenv import load_dotenv


def _secret(name: str) -> str:
    try:
        import streamlit as st

        if name in st.secrets:
            return str(st.secrets[name])
    except Exception:  # no secrets file, or not running under Streamlit
        pass
    return os.environ.get(name, "")


def _number(name: str, default: int) -> int:
    raw = os.environ.get(name, "")
    try:
        return int(raw) if raw else default
    except ValueError:
        return default


@dataclass(frozen=True)
class Settings:
    openai_api_key: str = field(default="", repr=False)
    alpha_vantage_api_key: str = field(default="", repr=False)
    langchain_api_key: str = field(default="", repr=False)
    tavily_api_key: str = field(default="", repr=False)  # optional: blog research

    model: str = "gpt-4o-mini"
    embedding_model: str = "text-embedding-3-small"

    # Guard limits (AD-4). Starting defaults, override with HUB_* variables.
    max_input_chars: int = 4000
    max_messages_per_session: int = 20
    max_messages_per_day: int = 300
    max_tokens: int = 600
    recursion_limit: int = 12
    max_post_rounds: int = 3  # the post writer's critic loop (the notebook allowed 5)

    # PDF limits (AD-7)
    max_pdf_bytes: int = 5 * 1024 * 1024
    max_pdf_pages: int = 60
    max_pdf_uploads_per_session: int = 3
    max_rag_sessions: int = 20

    # Stock tool (AD-8). Check the provider's current free quota before raising.
    stock_cache_seconds: int = 600
    stock_daily_cap: int = 20

    # Blog writer (AD-13). One run makes many model calls, so it has its own small caps.
    blog_max_topic_chars: int = 300
    blog_min_sections: int = 3
    blog_max_sections: int = 5
    blog_section_words: int = 250
    blog_outline_tokens: int = 900
    blog_max_queries: int = 3
    blog_runs_per_session: int = 1
    blog_runs_per_day: int = 10
    tavily_daily_cap: int = 30
    image_model: str = "gpt-image-2"
    blog_max_images: int = 2  # 0 turns diagrams off
    blog_image_daily_cap: int = 20

    # Persistence and long-term memory (AD-12). Off unless a database address is configured.
    database_url: str = field(default="", repr=False)
    memory_override: bool = False
    max_memories: int = 20
    max_memory_chars: int = 200
    max_thread_messages: int = 100
    history_window: int = 20
    # Summarizing memory: past this many messages, older ones become a short running summary.
    summary_trigger: int = 12
    summary_keep: int = 4
    summary_max_chars: int = 1200
    chat_retention_days: int = 30
    memory_retention_days: int = 90

    @property
    def tracing_enabled(self) -> bool:
        return bool(self.langchain_api_key)

    @property
    def persistence_enabled(self) -> bool:
        return bool(self.database_url)

    @property
    def memory_enabled(self) -> bool:
        return self.persistence_enabled or self.memory_override


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    load_dotenv()
    return Settings(
        openai_api_key=_secret("OPENAI_API_KEY"),
        alpha_vantage_api_key=_secret("ALPHA_VANTAGE_API_KEY"),
        langchain_api_key=_secret("LANGCHAIN_API_KEY"),
        tavily_api_key=_secret("TAVILY_API_KEY"),
        blog_runs_per_day=_number("HUB_BLOG_RUNS_PER_DAY", 10),
        tavily_daily_cap=_number("HUB_TAVILY_DAILY_CAP", 30),
        blog_max_images=_number("HUB_BLOG_MAX_IMAGES", 2),
        blog_image_daily_cap=_number("HUB_BLOG_IMAGE_DAILY_CAP", 20),
        max_input_chars=_number("HUB_MAX_INPUT_CHARS", 4000),
        max_messages_per_session=_number("HUB_MAX_MESSAGES_PER_SESSION", 20),
        max_messages_per_day=_number("HUB_MAX_MESSAGES_PER_DAY", 300),
        stock_daily_cap=_number("HUB_STOCK_DAILY_CAP", 20),
        database_url=_secret("DATABASE_URL"),
        memory_override=os.environ.get("HUB_MEMORY", "") == "1",
    )
