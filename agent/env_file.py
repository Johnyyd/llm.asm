"""Tiny `.env` loader (no third-party dependency).

Loads `agent/.env` before configuration is read. Real shell environment wins.
Syntax supported:
  KEY=value
  KEY=value  # inline comment
  KEY="value with spaces"  # comment after the quote
  KEY='value with spaces'
  export KEY=value
  # comments / blank lines
No variable expansion; no secrets are printed.
"""
from __future__ import annotations

import os
import re
from pathlib import Path


def _parse_value(raw: str) -> str:
    value = raw.strip()
    if not value:
        return ""
    quote = value[0]
    if quote in {'"', "'"}:
        end = value.find(quote, 1)
        if end != -1:
            # Drop anything after the closing quote (e.g. `# comment`).
            return value[1:end]
        return value[1:]
    # Unquoted: `#` starts a comment only after whitespace, so a value like
    # `#ff5f87` or `foo#bar` stays intact.
    comment = re.search(r"\s+#", value)
    if comment:
        value = value[: comment.start()].rstrip()
    return value


def load_env_file(path: Path) -> dict[str, str]:
    """Load KEY=VALUE entries into os.environ only if key is not already set."""
    loaded: dict[str, str] = {}
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except FileNotFoundError:
        return loaded
    except OSError:
        return loaded

    for raw_line in lines:
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export "):].strip()
        if "=" not in line:
            continue
        key, raw_value = line.split("=", 1)
        key = key.strip()
        if not key or key.startswith("#"):
            continue
        value = _parse_value(raw_value)
        loaded[key] = value
        if key not in os.environ:
            os.environ[key] = value
    return loaded


AGENT_DIR = Path(__file__).resolve().parent
load_env_file(AGENT_DIR / ".env")
