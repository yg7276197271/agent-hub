"""Small shared Streamlit pieces so the three pages stay thin."""
from __future__ import annotations

import streamlit as st

from core.config import Settings, get_settings
from core.guard import GuardError, get_guard, run_turn
from core.session import clear_chat, history, session_id, thread_id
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
    return settings


def sidebar_info(agent: str, settings: Settings) -> None:
    left = get_guard().remaining(session_id())
    st.sidebar.caption(f"Messages left this visit: **{left}** of {settings.max_messages_per_session}")
    if st.sidebar.button("Clear this chat", use_container_width=True):
        clear_chat(agent)
        st.rerun()
    note = "Your messages are sent to OpenAI to get answers. Nothing is stored after your visit."
    if settings.tracing_enabled:
        note += " Runs are also logged to LangSmith for debugging."
    st.sidebar.caption(note)
    st.sidebar.caption(SLEEP_NOTE)


def render_chat(*, agent: str, graph, mode: str, placeholder: str) -> None:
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

    try:
        events = run_turn(
            graph,
            agent=agent,
            session_id=session_id(),
            thread_id=thread_id(agent),
            text=text,
            mode=mode,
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
