#!/usr/bin/env python3
"""Optional full-screen stdlib curses renderer for agent.cli.

Read-only tools only. No full-screen external UI dependency. The regular inline
REPL remains unchanged; `/fullscreen` or `--fullscreen` opens this renderer.
"""
from __future__ import annotations

import curses
import contextlib
import io
import re
import sys
import textwrap
import time
from functools import lru_cache
from typing import Any

import agent.wrapper as aw

from agent.cli import VERSION, AgentCli
from agent.cli import _args_of, _tool_call_summary, _tool_result_summary
from agent.lineedit import LineBuffer

_ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")


def _plain(text: str) -> str:
    return _ANSI_RE.sub("", text)


def _add(screen: Any, row: int, col: int, text: str, width: int, attr: int = 0) -> None:
    if row < 0 or col >= width:
        return
    try:
        screen.addnstr(row, col, _plain(text), max(0, width - col - 1), attr)
    except Exception:
        pass


def _wrapped(kind: str, text: str, width: int) -> list[str]:
    body_width = max(8, width - 2)
    output: list[str] = []
    marker = {
        "user": "❯",
        "assistant": "⏺",
        "tool": "⏺",
        "result": "⎿",
        "thought": "✻",
        "system": "·",
        "error": "✗",
    }.get(kind, "·")
    prefix = marker + " "
    lines = str(text).splitlines() or [""]
    first = True
    for source in lines:
        if not source.strip():
            output.append("")
            first = True
            continue
        wrapped = textwrap.wrap(source, width=body_width, replace_whitespace=False, break_long_words=True, break_on_hyphens=False) or [""]
        for part in wrapped:
            output.append((prefix if first else "  ") + part)
            first = False
    return output or [prefix]


@lru_cache(maxsize=8)
def _transcript_lines_cached(transcript: tuple[tuple[str, str], ...], width: int) -> list[tuple[int, str]]:
    return _transcript_lines(list(transcript), width)


def _transcript_lines(transcript: list[tuple[str, str]], width: int) -> list[tuple[int, str]]:
    rendered: list[tuple[int, str]] = []
    for kind, text in transcript:
        color = 0
        if kind in {"user"}:
            color = 1
        elif kind in {"assistant"}:
            color = 2
        elif kind == "tool":
            color = 3
        elif kind == "error":
            color = 4
        elif kind == "result":
            color = 5
        rendered.extend((color, line) for line in _wrapped(kind, text, width))
        rendered.append((0, ""))
    return rendered


def _append(transcript: list[tuple[str, str]], kind: str, text: str) -> None:
    if text:
        transcript.append((kind, text))


def _run_turn(screen: Any, cli: AgentCli, request: str, transcript: list[tuple[str, str]], status: dict[str, str]) -> None:
    start_len = len(cli.session)
    transcript.append(("user", request))
    transcript_keep_len = len(transcript)
    started = time.monotonic()
    status["phase"] = "thinking"
    status["detail"] = ""

    def render() -> None:
        _render(screen, cli, transcript, status, "")

    def on_event(event: dict[str, Any]) -> None:
        kind = event.get("kind")
        if kind == "model_call":
            status["phase"] = "thinking"
            status["detail"] = f"step {event.get('step', 0)}"
        elif kind == "model_output_chunk":
            status["phase"] = "receiving"
            status["detail"] = "model output"
        elif kind == "model_output":
            status["phase"] = "working"
            duration = event.get("duration_s")
            took = f" for {float(duration):.1f}s" if isinstance(duration, (int, float)) else ""
            _append(transcript, "thought", "Thought" + took)
        elif kind == "tool_call":
            name = str(event.get("name", "tool"))
            _append(transcript, "tool", _tool_call_summary(name, _args_of(event)))
            status["phase"] = "tool"
            status["detail"] = name
        elif kind == "tool_result":
            name = str(event.get("name", "tool"))
            summary, ok, truncated = _tool_result_summary(name, event.get("result", {}))
            _append(transcript, "result" if ok and not truncated else "error" if not ok else "result", summary)
            status["phase"] = "thinking"
            status["detail"] = ""
        elif kind == "format_error":
            error_detail = _clip(str(event.get("error", "invalid output")).splitlines()[0], 160)
            _append(transcript, "system", "invalid model output; retrying" + (f" · {error_detail}" if error_detail else ""))
        elif kind == "loop_detected":
            name = str(event.get("name", "tool"))
            _append(transcript, "system", f"repeated {name}; requesting final or a different action")
        render()

    try:
        answer = aw.run_agent(
            request,
            max_steps=cli.max_steps,
            max_tokens=cli.max_tokens,
            history=cli.session,
            on_event=on_event,
            list_tools_direct=False,
            stream_output=False,
        )
    except KeyboardInterrupt:
        del cli.session[start_len:]
        del transcript[transcript_keep_len:]
        _append(transcript, "system", "[cancelled]")
        status["phase"] = "cancelled"
        return
    except Exception as e:
        del cli.session[start_len:]
        del transcript[transcript_keep_len:]
        _append(transcript, "error", f"[error] {e}")
        status["phase"] = "error"
        return

    cli.session.insert(start_len, {"kind": "user", "content": request})
    cli.session.append({"kind": "assistant_final", "content": answer})
    cli.last_answer = answer
    cli.save_memory()
    _append(transcript, "assistant", answer)
    status["phase"] = "done"
    status["detail"] = f"{time.monotonic() - started:.1f}s"


def _slash(screen: Any, cli: AgentCli, line: str, transcript: list[tuple[str, str]], status: dict[str, str], history: list[str]) -> bool:
    """Return True to quit. Capture printed output; never emit raw screen ANSI."""
    command, _, rest = line[1:].partition(" ")
    command = command.lower().strip()
    rest = rest.strip()
    if command in {"quit", "exit", "q"}:
        return True
    if command in {"clear", "reset", "new"}:
        scope = rest.lower()
        if scope == "screen":
            transcript.clear()
        elif scope == "history":
            cli.reset_session()
            history.clear()
        elif scope:
            _append(transcript, "error", "error: /clear [screen|history]")
        else:
            cli.reset_session()
            transcript.clear()
            history.clear()
            status["phase"] = "ready"
            status["detail"] = ""
        return False
    if command in {"fullscreen", "tui"}:
        return False
    if command == "clear-screen":
        transcript.clear(); return False
    output = io.StringIO()
    with contextlib.redirect_stdout(output):
        should_quit = cli.handle_slash(line)
    text = _plain(output.getvalue()).strip()
    if text:
        _append(transcript, "system", text)
    return should_quit


def _render(
    screen: Any,
    cli: AgentCli,
    transcript: list[tuple[str, str]],
    status: dict[str, str],
    input_text: str,
    scroll_offset: int = 0,
) -> int:
    try:
        screen.erase()
        height, width = screen.getmaxyx()
    except Exception:
        return 0
    if height < 8 or width < 20:
        _add(screen, 0, 0, "Terminal too small; /quit or resize", width)
        screen.refresh(); return 0

    try:
        attr_accent = curses.color_pair(1)
        attr_assistant = curses.color_pair(2)
        attr_tool = curses.color_pair(3)
        attr_error = curses.color_pair(4)
        attr_result = curses.color_pair(5)
    except Exception:
        attr_accent = attr_assistant = attr_tool = attr_error = attr_result = 0

    root = str(aw.AGENT_ROOT)
    branch = ""
    try:
        head = aw.AGENT_ROOT / ".git" / "HEAD"
        content = head.read_text(encoding="utf-8", errors="replace").strip()
        if content.startswith("ref: refs/heads/"):
            branch = " · " + content.rsplit("/", 1)[-1]
    except OSError:
        pass

    _add(screen, 0, 0, f"asm-llm Agent v{VERSION} · fullscreen", width, attr_accent | curses.A_BOLD if hasattr(curses, "A_BOLD") else attr_accent)
    backend = aw.active_backend()
    if backend == "gpu":
        model = aw.OPENAI_MODEL or "server default"
    else:
        model = aw.MODEL.name
    _add(screen, 1, 0, f"{cli.agent_mode()} · {cli.mode} · {backend} · {model} · {root}{branch}", width, curses.A_DIM if hasattr(curses, "A_DIM") else 0)
    _add(screen, 2, 0, "─" * max(1, width - 1), width, curses.A_DIM if hasattr(curses, "A_DIM") else 0)

    body_top = 3
    body_height = max(1, height - body_top - 3)
    rendered = _transcript_lines_cached(tuple(transcript), width)
    # `input_text` is rendered separately; status line is a transient footer.
    max_start = max(0, len(rendered) - body_height)
    scroll = max(0, min(scroll_offset, max_start))
    start = max_start - scroll
    visible = rendered[start : start + body_height]
    attr_for_color = {
        1: attr_accent,
        2: attr_assistant,
        3: attr_tool,
        4: attr_error,
        5: attr_result,
    }
    for offset, (color, text) in enumerate(visible):
        _add(screen, body_top + offset, 0, text, width, attr_for_color.get(color, 0))

    phase = status.get("phase", "ready")
    detail = status.get("detail", "")
    footer = "Shift+Tab · Tab · Enter · PgUp/PgDn scroll · Ctrl+C · Ctrl+D · /clear · /quit"
    status_text = f"{phase} {detail}".strip() + " · " + footer
    _add(screen, height - 3, 0, status_text, width, curses.A_DIM if hasattr(curses, "A_DIM") else 0)
    _add(screen, height - 2, 0, "─" * max(1, width - 1), width, curses.A_DIM if hasattr(curses, "A_DIM") else 0)

    prompt = "❯ " + input_text.replace("\n", " ")
    _add(screen, height - 1, 0, prompt, width, attr_accent)
    screen.refresh()
    return max_start


def run_fullscreen(cli: AgentCli) -> None:
    if not (sys.stdin.isatty() and sys.stdout.isatty()):
        print("error: /fullscreen requires an interactive TTY")
        return

    transcript: list[tuple[str, str]] = []
    status = {"phase": "ready", "detail": ""}
    buf = LineBuffer()
    history = list(cli._input_history)
    hist_index = len(history)
    scroll_offset = 0

    def render() -> None:
        _render(screen, cli, transcript, status, buf.text)

    def render_with_cursor() -> None:
        _render(screen, cli, transcript, status, buf.text, scroll_offset=scroll_offset)
        try:
            height, width = screen.getmaxyx()
            prompt_len = 2
            cursor = prompt_len + buf.pos
            screen.move(height - 1, min(width - 1, cursor))
            screen.refresh()
        except Exception:
            pass

    def loop(scr: Any) -> None:
        nonlocal hist_index, scroll_offset
        global screen
        screen = scr
        scr.keypad(True)
        try:
            curses.curs_set(1)
        except Exception:
            pass
        if curses.has_colors():
            curses.start_color()
            try:
                curses.use_default_colors()
            except Exception:
                pass
            curses.init_pair(1, curses.COLOR_CYAN, -1)
            curses.init_pair(2, curses.COLOR_GREEN, -1)
            curses.init_pair(3, curses.COLOR_YELLOW, -1)
            curses.init_pair(4, curses.COLOR_RED, -1)
            curses.init_pair(5, curses.COLOR_MAGENTA, -1)
        render_with_cursor()

        while True:
            render_with_cursor()
            try:
                key = scr.get_wch()
            except curses.error:
                continue
            except KeyboardInterrupt:
                if buf.text:
                    buf.set("")
                else:
                    _append(transcript, "system", "[cancelled]")
                continue

            if key == curses.KEY_RESIZE:
                render_with_cursor(); continue
            if key == curses.KEY_BTAB:
                cli.toggle_agent_mode(); render_with_cursor(); continue
            if key == curses.KEY_LEFT:
                buf.left(); continue
            if key == curses.KEY_RIGHT:
                buf.right(); continue
            if key == curses.KEY_HOME:
                buf.home(); continue
            if key == curses.KEY_END:
                buf.end(); continue
            if key == curses.KEY_DC:
                buf.delete(); continue
            if key == curses.KEY_PPAGE:
                scroll_offset += max(5, (scr.getmaxyx()[0] - 6) // 2)
                continue
            if key == curses.KEY_NPAGE:
                scroll_offset = max(0, scroll_offset - max(5, (scr.getmaxyx()[0] - 6) // 2))
                continue
            if key in {"\x7f", "\x08", curses.KEY_BACKSPACE}:
                buf.backspace(); continue
            if key in {"\n", "\r", curses.KEY_ENTER}:
                line = buf.text.strip()
                buf.set("")
                if not line:
                    continue
                if history and history[-1] != line:
                    history.append(line)
                hist_index = len(history)
                if line.startswith("/"):
                    if _slash(scr, cli, line, transcript, status, history):
                        return
                    hist_index = len(history)
                    continue
                if line.startswith("!"):
                    _append(transcript, "system", "No shell execution.")
                    continue
                _run_turn(scr, cli, line, transcript, status)
                scroll_offset = 0
                render_with_cursor()
                continue
            if key == curses.KEY_UP:
                if history and hist_index > 0:
                    hist_index -= 1; buf.set(history[hist_index])
                continue
            if key == curses.KEY_DOWN:
                if history and hist_index < len(history) - 1:
                    hist_index += 1; buf.set(history[hist_index])
                elif hist_index == len(history) - 1:
                    hist_index = len(history); buf.set("")
                continue
            if key == "\x01": buf.home(); continue
            if key == "\x05": buf.end(); continue
            if key == "\x0b": buf.clear_after(); continue
            if key == "\x15": buf.clear_before(); continue
            if key == "\x17": buf.delete_word(); continue
            if key == "\x0c":
                transcript.clear(); continue
            if key == "\x03":
                if buf.text: buf.set("")
                else: _append(transcript, "system", "[cancelled]")
                continue
            if key == "\x04":
                if not buf.text: return
                buf.delete(); continue
            if key == "\t":
                if buf.text.startswith("/"):
                    from agent.cli import SLASH_COMMANDS
                    matches = [cmd for cmd in SLASH_COMMANDS if cmd.startswith(buf.text)]
                    if len(matches) == 1:
                        buf.set(matches[0] + " ")
                    elif matches:
                        import os
                        common = os.path.commonprefix(matches)
                        if len(common) > len(buf.text): buf.set(common)
                else:
                    buf.insert("    ")
                continue
            if isinstance(key, str) and key >= " ":
                buf.insert(key); continue

    screen: Any = None
    curses.wrapper(loop)
