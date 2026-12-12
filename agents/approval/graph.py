"""Approval chat: the model may ask to place a practice stock order, and the graph pauses for the
visitor's yes or no first.

Ported from langgraph-tutorials-main/chatbot_with_hitl.py (the `purchase_stock` tool that calls
`interrupt`). The order is a simulation: nothing is bought, and no money or account is involved.
"""
from __future__ import annotations

import re

from langchain_core.tools import tool
from langgraph.types import interrupt

from agents.tools.graph import get_stock_price
from core.config import Settings
from core.graph_kit import build_react_graph

SPEC = {"name": "approval", "title": "Approval Chat", "tools": ["get_stock_price", "purchase_stock"]}

MAX_QUANTITY = 1000
_SYMBOL = re.compile(r"^[A-Za-z][A-Za-z0-9.\-]{0,9}$")

SYSTEM_PROMPT = (
    "You are a practice stock-desk assistant with two tools: get_stock_price for the latest quote, and "
    "purchase_stock, which places a SIMULATED practice order. The visitor is asked to approve every "
    "order before it goes through, so do not ask for confirmation in the chat: call purchase_stock right away "
    "when the visitor clearly asks to buy (if the share count is missing, ask for it first). Use whole "
    "numbers of shares and call at most one tool at a time. Never say a real purchase happened: "
    "call it a practice order. If the visitor declines, accept that and move on. Keep answers short."
)


@tool
def purchase_stock(symbol: str, quantity: int) -> dict:
    """Place a simulated (practice) order to buy shares. Pauses for the human's approval first."""
    symbol = symbol.strip().upper()
    if not _SYMBOL.match(symbol):
        return {"status": "error", "message": "That does not look like a stock ticker."}
    if not isinstance(quantity, int) or not 1 <= quantity <= MAX_QUANTITY:
        return {"status": "error", "message": f"Quantity must be a whole number from 1 to {MAX_QUANTITY}."}
    # The graph stops here until the visitor answers; the answer comes back as `decision`.
    decision = interrupt(
        {
            "type": "approval",
            "action": "purchase_stock",
            "symbol": symbol,
            "quantity": quantity,
            "question": f"Approve a practice order for {quantity} share(s) of {symbol}?",
        }
    )
    if decision == "yes":
        return {"status": "success", "message": f"Practice order placed for {quantity} share(s) of {symbol}."}
    return {"status": "cancelled", "message": f"The visitor declined the practice order for {symbol}."}


def build_graph(settings: Settings):
    return build_react_graph(
        settings, [get_stock_price, purchase_stock], SYSTEM_PROMPT, serial_tools=True
    )
