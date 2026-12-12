"""Per-visitor session state (AD-3). Everything is keyed by this browser session's id."""
from __future__ import annotations

import uuid

import streamlit as st

from core.persistence import get_checkpointer


def make_thread_id(session_id: str, agent: str) -> str:
    return f"{session_id}:{agent}"


def session_id() -> str:
    return st.session_state.setdefault("_hub_session_id", uuid.uuid4().hex)


def thread_id(agent: str) -> str:
    return make_thread_id(session_id(), agent)


def history(agent: str) -> list[dict]:
    return st.session_state.setdefault("_hub_history", {}).setdefault(agent, [])


def clear_chat(agent: str) -> None:
    history(agent).clear()
    saver = get_checkpointer()
    if hasattr(saver, "delete_thread"):
        saver.delete_thread(thread_id(agent))
