"""MCP demo: the model calls math tools served over the Model Context Protocol."""
from __future__ import annotations

import logging
import sys
from pathlib import Path

from langchain_core.tools import BaseTool, StructuredTool
from langchain_mcp_adapters.client import MultiServerMCPClient

from agents.mcp_math import math_ops
from core.aio import run_async
from core.config import Settings
from core.graph_kit import build_react_graph
from core.tools_registry import get_tools, register

logger = logging.getLogger("hub.mcp")

SPEC = {"name": "mcp_math", "title": "MCP Math Demo", "tools": [f.__name__ for f in math_ops.ALL]}
SERVER = Path(__file__).with_name("server.py")

SYSTEM_PROMPT = (
    "You have math tools served over MCP: add, subtract, multiply, divide, power, modulus. "
    "Always use them for arithmetic instead of computing in your head, then state the result."
)


def _fallback_tools() -> list[BaseTool]:
    return [StructuredTool.from_function(fn, name=fn.__name__, description=fn.__doc__) for fn in math_ops.ALL]


def _sync(tool: BaseTool) -> BaseTool:
    """MCP tools are async-only. A sync wrapper lets the graph use the (sync) Postgres saver."""

    def call(**kwargs):
        return run_async(tool.ainvoke(kwargs), timeout=45)

    return StructuredTool(
        name=tool.name, description=tool.description, args_schema=tool.args_schema, func=call
    )


def load_math_tools() -> tuple[list[BaseTool], str]:
    """Start the local MCP server over stdio. Falls back to in-process tools if the host refuses.

    Returns (tools, transport) where transport is "stdio" or "in-process".
    """
    try:
        client = MultiServerMCPClient(
            {"arith": {"transport": "stdio", "command": sys.executable, "args": [str(SERVER)]}}
        )
        tools = [_sync(t) for t in run_async(client.get_tools(), timeout=45)]
        if not tools:
            raise RuntimeError("no tools returned")
        transport = "stdio"
    except Exception as exc:
        logger.warning("MCP stdio server unavailable (%s); using in-process tools", type(exc).__name__)
        tools, transport = _fallback_tools(), "in-process"
    for t in tools:
        register(t, read_only=True)  # every tool here is a pure calculation
    return tools, transport


def build_graph(settings: Settings, tools: list[BaseTool] | None = None):
    names = [t.name for t in tools] if tools else SPEC["tools"]
    return build_react_graph(settings, get_tools(*names), SYSTEM_PROMPT)
