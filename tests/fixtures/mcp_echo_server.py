"""A tiny stdio MCP server for tests/test_mcp_client.py (needs the `mcp` package)."""
try:
    from mcp.server.mcpserver import MCPServer as Server        # mcp >= 2
except ImportError:
    from mcp.server.fastmcp import FastMCP as Server            # mcp 1.x

server = Server("kaki-test-echo")


@server.tool()
def echo(text: str) -> str:
    """Repeat the text back."""
    return f"echo: {text}"


@server.tool()
def add(a: int, b: int) -> int:
    """Add two numbers."""
    return a + b


if __name__ == "__main__":
    server.run("stdio")
