from .base import Connector
from .claude_code import ClaudeCodeConnector
from .codex import CodexConnector
from .cursor import CursorConnector
from .gemini import GeminiConnector
from .aider import AiderConnector
from .shell_history import ShellHistoryConnector

REGISTRY: dict[str, type[Connector]] = {c.source: c for c in (
    ClaudeCodeConnector, CodexConnector, CursorConnector, GeminiConnector, AiderConnector, ShellHistoryConnector)}

__all__ = ["Connector", "REGISTRY", "ClaudeCodeConnector", "CodexConnector", "CursorConnector",
           "GeminiConnector", "AiderConnector", "ShellHistoryConnector"]
