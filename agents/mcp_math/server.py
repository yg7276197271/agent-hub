"""Local math MCP server (stdio). The hub starts it as a subprocess."""
from mcp.server.fastmcp import FastMCP

from math_ops import ALL  # script directory is on sys.path when run as a file

mcp = FastMCP("arith")
for _fn in ALL:
    mcp.tool()(_fn)

if __name__ == "__main__":
    mcp.run()  # stdio transport
