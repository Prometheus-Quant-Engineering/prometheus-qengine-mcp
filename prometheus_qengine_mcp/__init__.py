"""Official MCP Server for Prometheus Quant Engine v2.1."""

from .server import main, mcp

__version__ = "2.1.0"
__all__ = ["__version__", "mcp", "main"]