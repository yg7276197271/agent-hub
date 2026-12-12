import streamlit as st

from agents.tools.graph import build_graph
from core import ui

st.set_page_config(page_title="Tools Chat", page_icon="🔧")
settings = ui.bootstrap()


@st.cache_resource
def _graph():
    return build_graph(settings)


st.title("🔧 Tools Chat")
st.caption("Ask for current facts, a stock price (e.g. AAPL) or a calculation.")

ui.sidebar_info("tools", settings)
ui.render_chat(agent="tools", graph=_graph(), mode="stream", placeholder="Try: What is the AAPL price?")
