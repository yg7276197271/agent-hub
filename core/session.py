"""Per-visitor identity and chat state (AD-3, AD-12).

`session_id` is one browser tab visit (used for limits). `visitor_id` is an anonymous id kept in the
browser's local storage (cookies do not reach the server on Streamlit Cloud) so saved chats and notes can find the same browser again. It is only used for storage when a
database is configured; otherwise chats are keyed by the session and vanish with it.
"""
from __future__ import annotations

import re
import uuid

import streamlit as st
from streamlit_js_eval import streamlit_js_eval

from core.config import get_settings
from core.persistence import get_checkpointer

STORAGE_KEY = "hub_vid"
_VID = re.compile(r"^[0-9a-f]{32}$")
_READ_JS = (
    "(() => { try { return localStorage.getItem('hub_vid') || ''; } catch (e) { return 'blocked'; } })()"
)


def make_thread_id(owner_id: str, agent: str) -> str:
    return f"{owner_id}:{agent}"


def session_id() -> str:
    return st.session_state.setdefault("_hub_session_id", uuid.uuid4().hex)


def visitor_id() -> str | None:
    """The anonymous id kept in the browser's local storage.

    Returns None until the browser has answered (the page then stops and Streamlit reruns when it
    does). A fresh id is made if there is none, and `_hub_pending_write` asks the page to save it.
    If local storage is blocked, the id lasts for this visit only.
    """
    known = st.session_state.get("_hub_visitor_id")
    if known:
        return known
    stored = streamlit_js_eval(js_expressions=_READ_JS, key="hub_vid_read")
    if stored is None:
        return None
    if isinstance(stored, str) and _VID.match(stored):
        vid = stored
    else:
        vid = uuid.uuid4().hex
        if stored != "blocked":
            st.session_state["_hub_pending_write"] = vid
    st.session_state["_hub_visitor_id"] = vid
    return vid


def save_visitor_id_if_new() -> None:
    vid = st.session_state.pop("_hub_pending_write", None)
    if vid:
        streamlit_js_eval(js_expressions=f"localStorage.setItem('{STORAGE_KEY}', '{vid}')", key="hub_vid_write")


def owner_id() -> str:
    return (visitor_id() or session_id()) if get_settings().persistence_enabled else session_id()


def thread_id(agent: str) -> str:
    return make_thread_id(owner_id(), agent)


def history(agent: str) -> list[dict]:
    return st.session_state.setdefault("_hub_history", {}).setdefault(agent, [])


def clear_chat(agent: str) -> None:
    history(agent).clear()
    saver = get_checkpointer()
    if hasattr(saver, "delete_thread"):
        saver.delete_thread(thread_id(agent))
