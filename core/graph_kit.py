"""The one tool-calling graph shape every agent uses: chat node <-> tool node."""
from __future__ import annotations

from typing import Annotated, TypedDict

from langchain_core.messages import BaseMessage, SystemMessage
from langchain_core.tools import BaseTool
from langchain_openai import ChatOpenAI
from langgraph.graph import START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition

from core.config import Settings
from core.persistence import get_checkpointer


class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


def build_react_graph(
    settings: Settings,
    tools: list[BaseTool],
    system_prompt: str,
    *,
    is_async: bool = False,
):
    llm = ChatOpenAI(
        model=settings.model,
        api_key=settings.openai_api_key,
        max_tokens=settings.max_tokens,
    ).bind_tools(tools)
    system = SystemMessage(content=system_prompt)

    if is_async:

        async def chat_node(state: ChatState):
            return {"messages": [await llm.ainvoke([system, *state["messages"]])]}

    else:

        def chat_node(state: ChatState):
            return {"messages": [llm.invoke([system, *state["messages"]])]}

    graph = StateGraph(ChatState)
    graph.add_node("chat_node", chat_node)
    graph.add_node("tools", ToolNode(tools))
    graph.add_edge(START, "chat_node")
    graph.add_conditional_edges("chat_node", tools_condition)
    graph.add_edge("tools", "chat_node")
    return graph.compile(checkpointer=get_checkpointer())
