"""Small shared Streamlit pieces so the three pages stay thin."""
from __future__ import annotations

import streamlit as st
import streamlit.components.v1 as components
from langchain_core.messages import AIMessage, HumanMessage

from core import memory, persistence
from core.config import Settings, get_settings
from core.guard import GuardError, get_guard, run_turn
from core.session import COOKIE, clear_chat, history, owner_id, session_id, thread_id, visitor_id
from core.tracing import setup_tracing

SLEEP_NOTE = (
    "Free hosting sleeps when idle, so the first visit after a quiet spell can take about 30 seconds."
)


def bootstrap() -> Settings:
    """Run first on every page: load settings, set up tracing, stop if no key is configured."""
    settings = get_settings()
    if not settings.openai_api_key:
        st.error("This demo is not configured yet (missing OpenAI key).")
        st.stop()
    setup_tracing(settings)
    if settings.persistence_enabled:
        persistence.maybe_cleanup()
        vid = visitor_id()
        if st.session_state.pop("_hub_set_cookie", False):
            # Ask the browser to remember its anonymous id so saved chats can be found again.
            components.html(
                "<script>var s=location.protocol==='https:'?'; Secure':'';"
                f"document.cookie='{COOKIE}={vid}; max-age=31536000; path=/; SameSite=Lax'+s;</script>",
                height=0,
            )
    return settings


def _memory_panel(settings: Settings) -> None:
    store, owner = persistence.get_store(), owner_id()
    notes = memory.list_memories(store, owner)
    with st.sidebar.expander(f"What I remember ({len(notes)})"):
        if not notes:
            st.caption("Nothing yet. Tell me something about yourself and I may remember it.")
        for key, fact in notes:
            left, right = st.columns([5, 1])
            left.write(fact)
            if right.button("✕", key=f"forget-{key}", help="Forget this"):
                memory.delete_memory(store, owner, key)
                st.rerun()
        if notes and st.button("Forget everything", key="forget-all"):
            memory.clear_memories(store, owner)
            st.rerun()


def sidebar_info(agent: str, settings: Settings) -> None:
    left = get_guard().remaining(session_id())
    st.sidebar.caption(f"Messages left this visit: **{left}** of {settings.max_messages_per_session}")
    if st.sidebar.button("Clear this chat", use_container_width=True):
        clear_chat(agent)
        st.rerun()
    if settings.memory_enabled:
        _memory_panel(settings)
    note = "Your messages are sent to OpenAI to get answers. "
    if persistence.mode() == "postgres":
        note += (
            f"Chats are saved for up to {settings.chat_retention_days} days and notes for "
            f"{settings.memory_retention_days} days, tied to this browser. Use the buttons to delete them."
        )
    else:
        note += "Nothing is stored after your visit."
    if settings.tracing_enabled:
        note += " Runs are also logged to LangSmith for debugging."
    st.sidebar.caption(note)
    st.sidebar.caption(SLEEP_NOTE)


def _load_saved_history(agent: str, graph) -> None:
    """Show a returning visitor's saved chat once per visit."""
    loaded = st.session_state.setdefault("_hub_loaded", set())
    if agent in loaded or not get_settings().persistence_enabled:
        return
    loaded.add(agent)
    try:
        state = graph.get_state({"configurable": {"thread_id": thread_id(agent)}})
    except Exception:
        return
    messages = history(agent)
    for m in state.values.get("messages", []):
        if isinstance(m, (HumanMessage, AIMessage)) and isinstance(m.content, str) and m.content:
            messages.append({"role": "user" if isinstance(m, HumanMessage) else "assistant", "content": m.content})


def render_chat(*, agent: str, graph, mode: str, placeholder: str) -> None:
    settings = get_settings()
    _load_saved_history(agent, graph)
    messages = history(agent)
    for m in messages:
        with st.chat_message(m["role"]):
            if m["role"] == "assistant":
                st.markdown(m["content"])
                if m.get("tools"):
                    st.caption("Tools used: " + ", ".join(m["tools"]))
            else:
                st.text(m["content"])

    text = st.chat_input(placeholder)
    if not text:
        return
    if len(messages) >= settings.max_thread_messages:
        st.warning("This chat is full. Use “Clear this chat” in the sidebar to start a new one.")
        return

    try:
        events = run_turn(
            graph,
            agent=agent,
            session_id=session_id(),
            thread_id=thread_id(agent),
            text=text,
            mode=mode,
            visitor_id=owner_id() if settings.memory_enabled else None,
        )
    except GuardError as refusal:
        st.warning(refusal.message)
        return

    messages.append({"role": "user", "content": text})
    with st.chat_message("user"):
        st.text(text)

    tools_used: list[str] = []
    with st.chat_message("assistant"):
        box = {"status": None}

        def answer_chunks():
            for kind, payload in events:
                if kind == "tool":
                    tools_used.append(payload)
                    label = f"🔧 Using `{payload}` …"
                    if box["status"] is None:
                        box["status"] = st.status(label, expanded=False)
                    else:
                        box["status"].update(label=label, state="running")
                else:
                    # Plain dollar amounts must not be read as LaTeX by st.markdown.
                    yield payload.replace("$", "\\$")

        answer = st.write_stream(answer_chunks())
        if box["status"] is not None:
            box["status"].update(label="✅ Tools finished", state="complete", expanded=False)

    messages.append({"role": "assistant", "content": answer, "tools": tools_used})
