#!/usr/bin/env python3
"""Small local persistent session memory for the interactive agent CLI.

No external services. Stores rendered conversation/tool events as JSON on the
local machine. Enable/disable with ``AGENT_MEMORY=0``; override location with
``AGENT_MEMORY_FILE``. `/clear` deletes the stored session.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

TRUE_FALSE_OFF = {"0", "false", "no", "off"}


def memory_enabled(environ: dict[str, str] | None = None) -> bool:
    env = os.environ if environ is None else environ
    return env.get("AGENT_MEMORY", "1").strip().lower() not in TRUE_FALSE_OFF


def _state_dir(environ: dict[str, str] | None = None) -> Path:
    env = os.environ if environ is None else environ
    xdg_state = env.get("XDG_STATE_HOME", "").strip() or str(Path.home() / ".local" / "state")
    return Path(xdg_state).expanduser().resolve() / "asm-llm-agent"


def session_memory_path(root: Path, environ: dict[str, str] | None = None) -> Path | None:
    if not memory_enabled(environ):
        return None
    env = os.environ if environ is None else environ
    custom = env.get("AGENT_MEMORY_FILE", "").strip()
    if custom:
        return Path(custom).expanduser().resolve()
    key = hashlib.sha1(str(root.resolve()).encode("utf-8", "ignore")).hexdigest()[:16]
    return _state_dir(environ) / f"session-{key}.json"


def load_session(path: Path | None, *, max_events: int = 400) -> list[dict[str, Any]]:
    if path is None or not path.is_file():
        return []
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, ValueError):
        return []
    if not isinstance(raw, list):
        return []
    events = [event for event in raw if isinstance(event, dict)]
    return events[-max_events:]


def save_session(path: Path | None, session: list[dict[str, Any]], *, max_events: int = 400) -> None:
    if path is None:
        return
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        payload = session[-max_events:]
        tmp.write_text(json.dumps(payload, ensure_ascii=False, default=str, indent=2), encoding="utf-8")
        os.replace(tmp, path)
    except OSError:
        pass


def clear_session(path: Path | None) -> None:
    if path is None:
        return
    try:
        path.unlink()
    except (FileNotFoundError, OSError):
        pass
