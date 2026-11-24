"""Member C. ToolScout as an MCP server (stdio). Any MCP client/agent can call find_tools.

python -m toolscout.serve.mcp_server
Test:  npx @modelcontextprotocol/inspector python -m toolscout.serve.mcp_server
"""
from mcp.server.fastmcp import FastMCP
from ..pipeline import get_toolscout

mcp = FastMCP("toolscout")


@mcp.tool()
def find_tools(task: str, history: list[str] | None = None, k: int = 5) -> dict:
    """Return the k tools most likely needed for `task`, given tools already called (`history`),
    plus recommended next tools. Load only these tools into the agent's context."""
    return get_toolscout().find_tools(task, history or [], k)


@mcp.tool()
def describe_tool(tool_id: str) -> dict:
    """Full definition (description + parameters) of one tool from the catalog."""
    t = get_toolscout().by_id.get(tool_id)
    return vars(t) if t else {"error": f"unknown tool {tool_id}"}


if __name__ == "__main__":
    get_toolscout()
    mcp.run()
