from agents.tools import graph as tools_graph
from agents.tools.graph import calculator, fetch_stock
from core.config import Settings


def test_calculator():
    assert calculator.invoke({"first_num": 6, "second_num": 7, "operation": "mul"})["result"] == 42
    assert "error" in calculator.invoke({"first_num": 1, "second_num": 0, "operation": "div"})


def test_stock_rejects_bad_symbol_and_missing_key():
    assert "ticker" in fetch_stock("../etc", Settings(alpha_vantage_api_key="k"))["error"]
    assert "not configured" in fetch_stock("AAPL", Settings())["error"]


def test_stock_cache_and_daily_cap(monkeypatch):
    calls = []

    class Reply:
        def json(self):
            return {"Global Quote": {"05. price": "1.00", "10. change percent": "0%", "07. latest trading day": "d"}}

    monkeypatch.setattr(tools_graph.requests, "get", lambda *a, **k: calls.append(1) or Reply())
    monkeypatch.setattr(tools_graph, "_stock_quota", None)
    tools_graph._stock_cache.clear()
    s = Settings(alpha_vantage_api_key="k", stock_daily_cap=1)

    assert fetch_stock("AAPL", s)["price"] == "1.00"
    assert fetch_stock("aapl", s)["price"] == "1.00"  # served from cache, no second call
    assert len(calls) == 1
    assert "temporarily unavailable" in fetch_stock("MSFT", s)["error"]  # cap of 1 is spent
