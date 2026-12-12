"""Per-visitor identity and chat state (AD-3, AD-12).

`session_id` is one browser tab visit (used for limits). `visitor_id` is an anonymous id kept in a
cookie so saved chats and notes can find the same browser again. It is only used for storage when a
database is configured; otherwise chats are keyed by the session and vanish with it.
"""
from __future__ import annotations

import re
import uuid

import streamlit as st

from core.config import get_settings
from core.persistence import get_checkpointer

COOKIE = "hub_vid"
_VID = re.compile(r"^[0-9a-f]{32}$")


def make_thread_id(owner_id: str, agent: str) -> str:
    return f"{owner_id}:{agent}"


def session_id() -> str:
    return st.session_state.setdefault("_hub_session_id", uuid.uuid4().hex)


def visitor_id() -> str:
    """Cookie value when valid, else a fresh id (the page then asks the browser to save it)."""
    known = st.session_state.get("_hub_visitor_id")
    if known:
        return known
    cookie = ""
    try:
        cookie = st.context.cookies.get(COOKIE, "")
    except Exception:
        pass
    if _VID.match(cookie):
        st.session_state["_hub_visitor_id"] = cookie
    else:
        st.session_state["_hub_visitor_id"] = uuid.uuid4().hex
        st.session_state["_hub_set_cookie"] = True
    return st.session_state["_hub_visitor_id"]


def owner_id() -> str:
    return visitor_id() if get_settings().persistence_enabled else session_id()


def thread_id(agent: str) -> str:
    return make_thread_id(owner_id(), agent)


def history(agent: str) -> list[dict]:
    return st.session_state.setdefault("_hub_history", {}).setdefault(agent, [])


def clear_chat(agent: str) -> None:
    history(agent).clear()
    saver = get_checkpointer()
    if hasattr(saver, "delete_thread"):
        saver.delete_thread(thread_id(agent))
