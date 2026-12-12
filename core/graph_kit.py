"""The one tool-calling graph shape every agent uses: chat node <-> tool node, plus an optional
step that saves long-term notes after the answer."""
from __future__ import annotations

import logging
from typing import Annotated, TypedDict

from langchain_core.messages import BaseMessage, HumanMessage, RemoveMessage, SystemMessage, trim_messages
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.store.base import BaseStore

from core import memory, summary as summ
from core.config import Settings
from core.persistence import get_checkpointer, get_store

logger = logging.getLogger("hub.graph")


class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    summary: str  # running summary of older messages; absent in chats saved before this existed


def _visitor(config: RunnableConfig | None) -> str | None:
    return ((config or {}).get("configurable") or {}).get("visitor_id")


def build_react_graph(
    settings: Settings,
    tools: list[BaseTool],
    system_prompt: str,
    *,
    is_async: bool = False,
    serial_tools: bool = False,
):
    def make_llm(**kw) -> ChatOpenAI:
        return ChatOpenAI(model=settings.model, api_key=settings.openai_api_key, **kw)

    # serial_tools: one tool call per model turn, so an approval pause never has to cover several at once.
    bind_kw = {"parallel_tool_calls": False} if serial_tools else {}
    llm = make_llm(max_tokens=settings.max_tokens).bind_tools(tools, **bind_kw)
    use_memory = settings.memory_enabled
    # "nostream" keeps this helper call out of the visible answer stream.
    extractor = (
        make_llm(max_tokens=200).with_structured_output(memory.Facts).with_config(tags=["nostream"])
        if use_memory
        else None
    )

    # Also "nostream": the summary text must never appear in the visitor's answer.
    summarizer = make_llm(max_tokens=300).with_config(tags=["nostream"])

    def prompt_for(state: ChatState, config: RunnableConfig, store: BaseStore) -> list[BaseMessage]:
        notes = ""
        visitor = _visitor(config)
        if use_memory and visitor:
            try:
                notes = memory.notes_for_prompt(store, visitor)
            except Exception as exc:
                logger.warning("could not read notes (%s)", type(exc).__name__)
        window = trim_messages(
            state["messages"],
            max_tokens=settings.history_window,
            token_counter=len,
            strategy="last",
            start_on="human",
            include_system=False,
        )
        return [SystemMessage(content=system_prompt + notes + summ.notes_block(state.get("summary", ""))), *window]

    if is_async:

        async def chat_node(state: ChatState, config: RunnableConfig, store: BaseStore):
            return {"messages": [await llm.ainvoke(prompt_for(state, config, store))]}

    else:

        def chat_node(state: ChatState, config: RunnableConfig, store: BaseStore):
            return {"messages": [llm.invoke(prompt_for(state, config, store))]}

    def remember_node(state: ChatState, config: RunnableConfig, store: BaseStore):
        visitor = _visitor(config)
        last = next((m for m in reversed(state["messages"]) if isinstance(m, HumanMessage)), None)
        if visitor and last is not None and isinstance(last.content, str):
            try:
                facts = memory.extract_facts(extractor, last.content)
                memory.save_facts(store, visitor, facts, settings)
            except Exception as exc:  # memory must never break an answer
                logger.warning("could not save notes (%s)", type(exc).__name__)
        return {}

    def summarize_node(state: ChatState):
        """Past the trigger, fold older messages into the summary and drop them from the chat."""
        messages = state["messages"]
        if len(messages) <= settings.summary_trigger:
            return {}
        dropped, _kept = summ.split_for_summary(messages, settings.summary_keep)
        removable = [m for m in dropped if m.id]
        if not removable:
            return {}
        try:
            reply = summarizer.invoke(
                [
                    SystemMessage(content=summ.SUMMARY_PROMPT),
                    HumanMessage(content=summ.build_summary_prompt(state.get("summary", ""), dropped)),
                ]
            )
            text = summ.clip_summary(reply.content, settings.summary_max_chars)
        except Exception as exc:  # a failed summary must never break an answer; try again next turn
            logger.warning("could not summarize (%s)", type(exc).__name__)
            return {}
        return {"summary": text, "messages": [RemoveMessage(id=m.id) for m in removable]}

    graph = StateGraph(ChatState)
    graph.add_node("chat_node", chat_node)
    graph.add_node("summarize", summarize_node)
    graph.add_node("tools", ToolNode(tools))
    graph.add_edge(START, "chat_node")
    if use_memory:
        graph.add_node("remember", remember_node)
        graph.add_conditional_edges("chat_node", tools_condition, {"tools": "tools", END: "remember"})
        graph.add_edge("remember", "summarize")
    else:
        graph.add_conditional_edges("chat_node", tools_condition, {"tools": "tools", END: "summarize"})
    graph.add_edge("summarize", END)
    graph.add_edge("tools", "chat_node")
    return graph.compile(checkpointer=get_checkpointer(), store=get_store())
