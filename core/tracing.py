"""Optional LangSmith tracing (AD-11). Off unless a LangSmith key is configured."""
from __future__ import annotations

import os

from core.config import Settings

PROJECT = "Agent Hub"


def setup_tracing(settings: Settings) -> bool:
    if not settings.tracing_enabled:
        return False
    os.environ["LANGCHAIN_TRACING_V2"] = "true"
    os.environ["LANGCHAIN_API_KEY"] = settings.langchain_api_key
    os.environ["LANGCHAIN_PROJECT"] = PROJECT
    return True
