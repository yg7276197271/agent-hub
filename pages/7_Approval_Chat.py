import streamlit as st

from agents.approval.graph import build_graph
from core import ui

st.set_page_config(page_title="Approval Chat", page_icon="✋")
settings = ui.bootstrap()

st.title("✋ Approval Chat")
st.caption(
    "A practice stock desk. Ask for a price, or ask to buy some shares. Before any order goes through the "
    "assistant pauses and waits for your Approve or Decline. Nothing is really bought."
)

ui.sidebar_info("approval", settings)
ui.render_chat(
    agent="approval",
    graph=ui.cached_graph("approval", build_graph),
    mode="stream",
    placeholder="Try: Buy 5 shares of AAPL",
    approval=True,
)
