"""Official MCP Server for Prometheus Quant Engine v2.0."""

from .server import main, mcp

__version__ = "2.0.0"
__all__ = ["__version__", "mcp", "main"]
