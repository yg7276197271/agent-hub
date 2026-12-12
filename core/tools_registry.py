"""Read-only tool allowlist (AD-6). An agent may bind only tools registered here."""
from __future__ import annotations

from langchain_core.tools import BaseTool

_REGISTRY: dict[str, BaseTool] = {}


def register(tool: BaseTool, *, read_only: bool) -> BaseTool:
    if not read_only:
        raise ValueError(f"Tool '{tool.name}' is not read-only and cannot be registered.")
    _REGISTRY[tool.name] = tool
    return tool


def get_tools(*names: str) -> list[BaseTool]:
    missing = [n for n in names if n not in _REGISTRY]
    if missing:
        raise KeyError(f"Tools not registered: {', '.join(missing)}")
    return [_REGISTRY[n] for n in names]


def registered_names() -> list[str]:
    return sorted(_REGISTRY)
