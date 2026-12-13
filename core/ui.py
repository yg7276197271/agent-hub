"""Small shared Streamlit pieces so the three pages stay thin."""
from __future__ import annotations

import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage

from core import memory, persistence
from core.approval import pending_approval
from core.config import Settings, get_settings
from core.guard import GuardError, RunLimit, get_guard, run_turn
from core.workflow import merge_update, run_workflow
from core.session import (
    clear_chat,
    history,
    owner_id,
    save_visitor_id_if_new,
    session_id,
    thread_id,
    visitor_id,
)
from core.tracing import setup_tracing

SLEEP_NOTE = (
    "Free hosting sleeps when idle, so the first visit after a quiet spell can take about 30 seconds."
)


@st.cache_resource
def cached_graph(agent: str, _build):
    """One compiled graph per agent for the life of the server.

    Keyed by `agent`: Streamlit keys cached functions by their code, so pages that each define the
    same-looking `_graph()` would otherwise share one cached graph (the first page visited wins).
    """
    return _build(get_settings())


def bootstrap() -> Settings:
    """Run first on every page: load settings, set up tracing, stop if no key is configured."""
    settings = get_settings()
    if not settings.openai_api_key:
        st.error("This demo is not configured yet (missing OpenAI key).")
        st.stop()
    setup_tracing(settings)
    if settings.persistence_enabled:
        persistence.maybe_cleanup()
        if visitor_id() is None:
            st.stop()  # the browser is still reporting its saved id; Streamlit reruns when it does
        save_visitor_id_if_new()  # remember a new anonymous id in the browser for next time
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


def _counter_text(settings: Settings) -> str:
    return f"Messages left this visit: **{get_guard().remaining(session_id())}** of {settings.max_messages_per_session}"


def _refresh_counter() -> None:
    """Redraw the sidebar counter after a turn (the sidebar is drawn before the chat runs)."""
    slot = st.session_state.get("_hub_counter_slot")
    if slot is not None:
        slot.caption(_counter_text(get_settings()))


def sidebar_info(agent: str, settings: Settings) -> None:
    st.session_state["_hub_counter_slot"] = slot = st.sidebar.empty()
    slot.caption(_counter_text(settings))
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
    if state.values.get("summary"):
        messages.append({"role": "assistant", "content": "*Earlier messages in this chat were summarized to keep it short.*"})
    for m in state.values.get("messages", []):
        if isinstance(m, (HumanMessage, AIMessage)) and isinstance(m.content, str) and m.content:
            messages.append({"role": "user" if isinstance(m, HumanMessage) else "assistant", "content": m.content})


def _stream_reply(events, messages: list) -> None:
    """Show one assistant reply as it streams (with a status line for tool use) and keep it in the chat."""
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
    if answer:
        messages.append({"role": "assistant", "content": answer, "tools": tools_used})


def _approval_card(agent: str, graph, request: dict, messages: list, settings: Settings) -> None:
    """The pause for a decision: nothing happens until the visitor clicks Approve or Decline."""
    with st.container(border=True):
        st.markdown(f"**✋ Approval needed**  \n{request.get('question', 'Approve this action?')}")
        st.caption("This is a practice order: nothing is bought and no money is involved.")
        approve, decline = st.columns(2)
        choice = "yes" if approve.button("Approve", type="primary", key=f"approve-{agent}") else None
        choice = choice or ("no" if decline.button("Decline", key=f"decline-{agent}") else None)
    if choice is None:
        return
    events = run_turn(
        graph,
        agent=agent,
        session_id=session_id(),
        thread_id=thread_id(agent),
        text="",
        mode="stream",
        visitor_id=owner_id() if settings.memory_enabled else None,
        resume=choice,
    )
    messages.append({"role": "user", "content": "✅ Approved" if choice == "yes" else "❌ Declined"})
    _stream_reply(events, messages)
    st.rerun()


def render_chat(*, agent: str, graph, mode: str, placeholder: str, approval: bool = False) -> None:
    """The chat box. With `approval=True` the graph may pause for a yes or no (see core/approval.py)."""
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

    pending = pending_approval(graph, thread_id(agent)) if approval else None
    if pending:
        _approval_card(agent, graph, pending, messages, settings)

    text = st.chat_input(placeholder, disabled=bool(pending))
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

    _refresh_counter()  # run_turn has just counted this message
    messages.append({"role": "user", "content": text})
    with st.chat_message("user"):
        st.text(text)
    _stream_reply(events, messages)
    if approval and pending_approval(graph, thread_id(agent)):
        st.rerun()  # redraw so the approval card appears under the chat


def workflow_sidebar(settings: Settings, max_chars: int | None = None) -> None:
    """Sidebar for the one-shot workflow pages: no chat history, nothing is stored."""
    left = get_guard().remaining(session_id())
    st.sidebar.caption(f"Runs left this visit: **{left}** of {settings.max_messages_per_session}")
    st.sidebar.caption(
        "Your text is sent to OpenAI to get the result. Nothing is stored after your visit. "
        f"Each run counts like one chat message. Input is limited to {max_chars or settings.max_input_chars:,} characters."
    )
    st.sidebar.caption(SLEEP_NOTE)


def _show(text: str) -> str:
    return str(text).replace("$", "\\$")  # plain dollar amounts must not render as LaTeX


def run_workflow_ui(
    graph,
    *,
    agent: str,
    guard_text: str,
    inputs: dict,
    step_labels: dict,
    settings: Settings,
    run_limit: RunLimit | None = None,
) -> None:
    """Run a one-shot graph, show each step as it finishes, and keep the result for reruns.

    `step_labels` maps a node name to a function that turns that node's output into one line.
    """
    key = f"_hub_wf_{agent}"
    try:
        updates = run_workflow(
            graph, agent=agent, session_id=session_id(), guard_text=guard_text, inputs=inputs, settings=settings,
            run_limit=run_limit,
        )
    except GuardError as refusal:
        st.warning(refusal.message)
        return
    result: dict = {}
    with st.status("Working…", expanded=True) as status:
        for node, update in updates:
            if node == "error":
                status.update(label="Stopped", state="error")
                st.warning(update["message"])
                return
            merge_update(result, update)
            label = step_labels.get(node)
            if label:
                st.markdown(_show(label(update)))
        status.update(label="Done", state="complete", expanded=False)
    st.session_state[key] = result


def last_result(agent: str) -> dict | None:
    return st.session_state.get(f"_hub_wf_{agent}")
