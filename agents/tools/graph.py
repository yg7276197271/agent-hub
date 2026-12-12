"""Tools agent: web search, stock price and a calculator. Read-only tools only (AD-6)."""
from __future__ import annotations

import re
import threading
import time

import requests
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_core.tools import tool

from core.config import Settings, get_settings
from core.graph_kit import build_react_graph
from core.guard import Quota
from core.tools_registry import get_tools, register

SPEC = {
    "name": "tools",
    "title": "Tools Chat",
    "tools": ["web_search", "get_stock_price", "calculator"],
}

SYSTEM_PROMPT = (
    "You are a helpful assistant with three tools: web_search for current facts, "
    "get_stock_price for the latest quote of a ticker, and calculator for arithmetic. "
    "Use a tool when it helps; do not guess prices or current events. Search at most twice, "
    "then answer from what you found. For percentages, convert "
    "to a decimal first (15 percent is 0.15) and then multiply. Check that the result is "
    "plausible before you answer. Keep answers short."
)

_SYMBOL = re.compile(r"^[A-Za-z][A-Za-z0-9.\-]{0,9}$")
_search = DuckDuckGoSearchRun(region="us-en")
_stock_cache: dict[str, tuple[float, dict]] = {}
_stock_lock = threading.Lock()
_stock_quota: Quota | None = None


@tool
def web_search(query: str) -> str:
    """Search the web (DuckDuckGo) for current information."""
    try:
        return _search.invoke(query)
    except Exception:
        return "Web search is temporarily unavailable. Please try again in a moment."


@tool
def calculator(first_num: float, second_num: float, operation: str) -> dict:
    """Basic arithmetic on two numbers. Operations: add, sub, mul, div."""
    if operation == "add":
        result = first_num + second_num
    elif operation == "sub":
        result = first_num - second_num
    elif operation == "mul":
        result = first_num * second_num
    elif operation == "div":
        if second_num == 0:
            return {"error": "Division by zero is not allowed"}
        result = first_num / second_num
    else:
        return {"error": f"Unsupported operation '{operation}'"}
    return {"first_num": first_num, "second_num": second_num, "operation": operation, "result": result}


def _quota(settings: Settings) -> Quota:
    global _stock_quota
    if _stock_quota is None:
        _stock_quota = Quota(settings.stock_daily_cap)
    return _stock_quota


def fetch_stock(symbol: str, settings: Settings) -> dict:
    """Cached (per symbol) and capped (per day) Alpha Vantage lookup (AD-8)."""
    symbol = symbol.strip().upper()
    if not _SYMBOL.match(symbol):
        return {"error": "That does not look like a stock ticker."}
    if not settings.alpha_vantage_api_key:
        return {"error": "Stock prices are not configured on this demo."}
    now = time.monotonic()
    with _stock_lock:
        cached = _stock_cache.get(symbol)
        if cached and now - cached[0] < settings.stock_cache_seconds:
            return cached[1]
    if not _quota(settings).try_take():
        return {"error": "Stock prices are temporarily unavailable (daily limit reached)."}
    try:
        reply = requests.get(
            "https://www.alphavantage.co/query",
            params={"function": "GLOBAL_QUOTE", "symbol": symbol, "apikey": settings.alpha_vantage_api_key},
            timeout=10,
        )
        data = reply.json()
    except Exception:
        return {"error": "The stock service could not be reached."}
    quote = data.get("Global Quote")
    if not quote:
        return {"error": "No quote available for that ticker right now."}
    result = {
        "symbol": symbol,
        "price": quote.get("05. price"),
        "change_percent": quote.get("10. change percent"),
        "as_of": quote.get("07. latest trading day"),
    }
    with _stock_lock:
        _stock_cache[symbol] = (now, result)
    return result


@tool
def get_stock_price(symbol: str) -> dict:
    """Latest price for a stock ticker such as AAPL or TSLA."""
    return fetch_stock(symbol, get_settings())


for _t in (web_search, calculator, get_stock_price):
    register(_t, read_only=True)


def build_graph(settings: Settings):
    return build_react_graph(settings, get_tools(*SPEC["tools"]), SYSTEM_PROMPT)
