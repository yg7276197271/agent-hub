import streamlit as st

from agents.mcp_math.graph import build_graph, load_math_tools
from core import ui

st.set_page_config(page_title="MCP Math Demo", page_icon="🧮")
settings = ui.bootstrap()


@st.cache_resource
def _graph_and_transport():
    tools, transport = load_math_tools()
    return build_graph(settings, tools), transport


graph, transport = _graph_and_transport()

st.title("🧮 MCP Math Demo")
if transport == "stdio":
    st.caption("The math tools run in a separate MCP server process, started over stdio.")
else:
    st.caption("MCP transport simulated: this host did not allow a server process, so the same tools run in-process.")
st.write("Ask for arithmetic, such as *multiply 1234 by 5678*. The tool calls are listed under each answer.")

ui.sidebar_info("mcp_math", settings)
ui.render_chat(agent="mcp_math", graph=graph, mode="stream", placeholder="Try: What is 2 to the power 10?")
