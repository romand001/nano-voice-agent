"""ANSI SGR color helpers for console output (rendered in terminals and dashboard Output/Logs)."""

from __future__ import annotations

RESET = '\x1b[0m'
BOLD = '\x1b[1m'

RED = '\x1b[31m'
GREEN = '\x1b[32m'
YELLOW = '\x1b[33m'
MAGENTA = '\x1b[35m'
CYAN = '\x1b[36m'
GRAY = '\x1b[90m'
BRIGHT_BLUE = '\x1b[94m'


def paint(text: str, *codes: str) -> str:
    """Wrap ``text`` in ANSI SGR escape codes followed by a reset."""
    prefix = ''.join(codes)
    return f'{prefix}{text}{RESET}' if prefix else text
