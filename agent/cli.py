#!/usr/bin/env python3
"""Interactive terminal CLI for `agent.wrapper`.

Rendering uses `rich`; line editing/completion uses `prompt_toolkit`.
`/diff` uses `diff-match-patch`. Install `requirements-cli.txt`.
No arbitrary shell execution; read-only list_tools + read_file + list_files + search_files are exposed.
Commands inside interactive mode start with `/`; type /help.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import shutil
import signal
import sys
import textwrap
import threading
import time
from pathlib import Path
from typing import Any

from diff_match_patch import diff_match_patch
from prompt_toolkit.completion import Completer, Completion
from prompt_toolkit.history import InMemoryHistory
from prompt_toolkit.key_binding import KeyBindings
from prompt_toolkit.shortcuts import PromptSession
from prompt_toolkit.styles import Style
from rich.console import Console
from rich.panel import Panel as RichPanel
from rich.markdown import Markdown
from rich.text import Text

try:
    import readline  # enables line editing / in-memory history + resize redisplay on Linux
except ImportError:  # pragma: no cover
    readline = None  # type: ignore[assignment]

import agent.wrapper as aw

VERSION = "1.10"

HELP = r"""
asm-llm Agent — Claude Code-style CLI (host-side wrapper for llm.asm)

Usage:
  python3 -m agent.cli                         # interactive REPL
  python3 -m agent.cli -i                      # force interactive
  python3 -m agent.cli "Summarize README.md"   # one-shot
  python3 -m agent.cli --max-steps 6 "..."     # bounded agent

Input:
  Enter normal questions. Multiple turns keep conversation + tool history.
  Tool output is DATA, not instructions.
  Ctrl-D quits; Ctrl-C cancels the current turn; ESC is not used.
  `/quit`, `/exit`, `/q` quit. No `!shell`, no arbitrary commands.

Slash commands:
  /help                    Show help
  /clear  /reset  /new     Clear LLM context + cache, rebuild a new CLI session
  /clear screen            Clear screen + banner, keep conversation
  /clear history           Clear context/history + input cache
  /status                  Config + session + model/tool checks
  /model                   Show `.asmbin` model (backend asm); GPU server prints server model
  /model PATH              Change `.asmbin` (backend asm); no re-export/train; GPU restart server with -m
  /backend [asm|gpu]       asm: local asm-llm CPU; gpu: OpenAI-compatible server (llama.cpp Vulkan/ROCm)
  /root                    Show AGENT_ROOT sandbox
  /root PATH               Change sandbox root (resolve + check existing directory; no directory creation)
  /pwd                     Show current directory
  /tools                   List tools
  /max-steps [N]           Show/set max agent steps
  /steps N                 Alias /max-steps
  /max-tokens [N]          Show/set generated tokens per model call
  /tokens N                Alias /max-tokens
  /ctx [N]                 Show/set context `-c`; minimum 32; enough room for system prompt + answer; match GPU server -c
  /context N               Alias /ctx
  /threads [N]             Show/set worker threads (backend asm)
  /trace  /verbose         Verbose: raw model output + full tool result + context
  /quiet                   Final: answer + errors only
  /compact                 Compact (default): tool summary, hide raw output
  /mode [MODE]             Show/set final|compact|verbose
  /last                    Repeat previous answer without calling the LLM
  /diff                    Show semantic diff between last two answers (diff-match-patch)
  /fullscreen  /tui        Full-screen curses transcript; return with /quit or Ctrl+D
  /history [N]             Show last N turns (default 6)
  /memory                  Show long-term memory + status; /memory clear|on|off
  /events [FILTER]         Event kinds + counts
  /routing [auto|always|never]   auto/always: model chooses tools; never: no tools
  Shift+Tab                Toggle chat (fast, no tools) ↔ agent (tools); preserve input in progress; prompt + banner show mode
  Tab                      Complete `/command`, safe `@file`; Shift+Tab toggles mode
  /harness [FILE] [mock|real|gpu] [-v]   Run evaluation harness; default mock built-in
  /eval                    Alias /harness
  /theme                   Show themes / accent
  /theme NAME              claude ocean forest rose dracula nord minimal
  /theme accent #RRGGBB    Custom accent; /theme reset restores
  /color auto|always|never Toggle ANSI; NO_COLOR=1 disables

Environment:
  ASM_LLM       default LLMASM_ROOT/build/asm-llm
  ASM_MODEL     default LLMASM_ROOT/models/qwen3-1.7b-q8_0.asmbin
  AGENT_ROOT    sandbox root for read_file; default LLMASM_ROOT
  ASM_THREADS   default 4
  ASM_CTX       default 4096 (2048 or less silently truncates the prompt tail)
  ASM_TIMEOUT   default auto; set >0 seconds to force a hard cap
  AGENT_BACKEND default asm; gpu = OpenAI-compatible server
  AGENT_OPENAI_BASE_URL default http://127.0.0.1:8090/v1
  AGENT_OPENAI_MODEL    optional model name sent to the server
  AGENT_OPENAI_TIMEOUT_S default 300
  AGENT_OPENAI_CHAT_TEMPLATE_KWARGS default {"enable_thinking": false}
  ASM_MAX...    (agent.wrapper context limits; see /status)

CPU backend prerequisites:
  make inference FAST_Q8=1
  Qwen3 `.asmbin`; x86-64 + matching CPU features
  No native tool calling; wrapper forces JSON + dispatch list_tools + read_file + list_files + search_files.

GPU backend prerequisite:
  llama.cpp `llama-server -m <model>.gguf -ngl 99 -c 8192 --port 8090`
  then `AGENT_BACKEND=gpu` (or `/backend gpu`). Wrapper still uses JSON protocol + read-only tools.
""".strip()

# Kept as a compatibility alias; canonical schema lives in agent.wrapper.
TOOLS_HELP = aw.render_tool_listing()


def _short(text: str, limit: int = 3_000) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + "\n...TRUNCATED..."


# --------------------------- responsive terminal rendering --------------------

THEMES: dict[str, dict[str, str]] = {
    "claude": {"accent": "#d77757", "user": "#7aa2f7", "success": "#9ece6a", "warning": "#e0af68", "error": "#f7768e", "muted": "#7f88a6"},
    "ocean": {"accent": "#5ccfe6", "user": "#73d0ff", "success": "#bae67e", "warning": "#ffd580", "error": "#f07178", "muted": "#707a8c"},
    "forest": {"accent": "#a3be8c", "user": "#88c0d0", "success": "#a3be8c", "warning": "#ebcb8b", "error": "#bf616a", "muted": "#8b9a92"},
    "rose": {"accent": "#f6c1c8", "user": "#c4a7e7", "success": "#a6da95", "warning": "#f5a97f", "error": "#ed8796", "muted": "#9399b2"},
    "dracula": {"accent": "#bd93f9", "user": "#8be9fd", "success": "#50fa7b", "warning": "#f1fa8c", "error": "#ff5555", "muted": "#6272a4"},
    "nord": {"accent": "#88c0d0", "user": "#81a1c1", "success": "#a3be8c", "warning": "#ebcb8b", "error": "#bf616a", "muted": "#6c7a96"},
    "minimal": {"accent": "white", "user": "white", "success": "white", "warning": "yellow", "error": "red", "muted": "bright_black"},
}
# ANSI 16-color names + arbitrary `#RRGGBB` + `38;5;N` / `38;2;R;G;B`.
_ANSI_COLORS = {
    "black": "30", "red": "31", "green": "32", "yellow": "33", "blue": "34",
    "magenta": "35", "cyan": "36", "white": "37", "bright_black": "90",
    "bright_red": "91", "bright_green": "92", "bright_yellow": "93",
    "bright_blue": "94", "bright_magenta": "95", "bright_cyan": "96", "bright_white": "97",
}
_ANSI_RE = re.compile(r"(\x1b\[[0-9;]*m)")


def color_enabled() -> bool:
    choice = os.environ.get("AGENT_COLOR", os.environ.get("CLI_COLOR", "auto")).strip().lower()
    if os.environ.get("NO_COLOR") or os.environ.get("TERM", "").lower() == "dumb":
        return False
    if choice in {"0", "false", "no", "off", "never", "none"}:
        return False
    if os.environ.get("CLICOLOR_FORCE") not in {None, "", "0"} or choice in {"1", "true", "yes", "on", "always", "force"}:
        return True
    if os.environ.get("CLICOLOR") == "0":
        return False
    if choice == "auto":
        try:
            return sys.stdout.isatty()
        except Exception:
            return False
    return True


def _unicode() -> bool:
    if os.environ.get("TERM", "").lower() == "dumb":
        return False
    encoding = (sys.stdout.encoding or "utf-8").lower()
    return "utf" in encoding


def _theme() -> dict[str, str]:
    name = os.environ.get("AGENT_THEME", "claude").strip().lower()
    return THEMES.get(name, THEMES["claude"])


def _tone(name: str, default: str = "white") -> str:
    return _theme().get(name, default)


def _accent() -> str:
    return os.environ.get("AGENT_ACCENT", "").strip() or _tone("accent", "cyan")


def _fg(value: str) -> str:
    value = value.strip()
    if value.startswith("#") and len(value) == 7:
        try:
            r = int(value[1:3], 16); g = int(value[3:5], 16); b = int(value[5:7], 16)
            return f"38;2;{r};{g};{b}"
        except ValueError:
            pass
    if value in _ANSI_COLORS:
        return _ANSI_COLORS[value]
    if value.startswith(("38;5;", "38;2;", "30", "31", "32", "33", "34", "35", "36", "37", "90", "91", "92", "93", "94", "95", "96", "97")):
        return value
    return value or "37"


def paint(
    text: str,
    *,
    color: str | None = None,
    bold: bool = False,
    dim: bool = False,
    italic: bool = False,
) -> str:
    if not color_enabled():
        return text
    codes: list[str] = []
    if bold: codes.append("1")
    if dim: codes.append("2")
    if italic: codes.append("3")
    if color: codes.append(_fg(color))
    if not codes:
        return text
    return "\x1b[" + ";".join(codes) + "m" + str(text) + "\x1b[0m"


def _terminal_width() -> int:
    try:
        width = shutil.get_terminal_size((100, 24)).columns
    except OSError:
        width = 100
    # Min 32 for narrow terminals; cap 160; always leave 1 column for soft-wrap safety.
    return max(32, min(width or 100, 160))


def wrap_terminal(text: str, width: int | None = None) -> str:
    """Word-wrap long lines while preserving existing blank lines/newlines."""
    max_width = max(20, (width or _terminal_width()) - 1)
    output: list[str] = []
    for line in str(text).splitlines() or [""]:
        if not line.strip():
            output.append("")
            continue
        wrapped = textwrap.wrap(
            line, width=max_width, replace_whitespace=False, drop_whitespace=True,
            break_long_words=True, break_on_hyphens=False,
        )
        output.extend(wrapped or [""])
    return "\n".join(output)


def print_wrapped(
    text: str,
    *,
    width: int | None = None,
    color: str | None = None,
    bold: bool = False,
    dim: bool = False,
    italic: bool = False,
) -> None:
    rendered = wrap_terminal(text, width=width)
    print(paint(rendered, color=color, bold=bold, dim=dim, italic=italic), flush=True)


def _muted(text: str) -> str:
    return paint(text, color=_tone("muted", "bright_black"), dim=True)


def _rich_console() -> Console:
    """Rich console sharing responsive width + repo color policy."""
    return Console(
        highlight=False,
        emoji=False,
        force_terminal=color_enabled(),
        no_color=not color_enabled(),
        width=_terminal_width(),
    )


def print_answer_rich(text: Any, *, bullet: bool = False) -> None:
    """Render normal agent answers as Rich Markdown instead of custom parsing."""
    if not bullet:
        _rich_console().print(Markdown(str(text), code_theme="monokai", hyperlinks=False))
        return
    import io

    width = max(24, _terminal_width() - 2)
    buf = io.StringIO()
    console = Console(
        file=buf,
        highlight=False,
        emoji=False,
        force_terminal=color_enabled(),
        no_color=not color_enabled(),
        width=width,
    )
    console.print(Markdown(str(text), code_theme="monokai", hyperlinks=False))
    lines = buf.getvalue().rstrip("\n").splitlines()
    if not lines:
        print(paint(_marker("run"), color=_accent(), bold=True))
        return
    prefix = paint(_marker("run"), color=_accent(), bold=True) + " "
    print(prefix + lines[0])
    for line in lines[1:]:
        print("  " + line)


def render_diff(old: str, new: str) -> Text:
    """Semantic diff rendering powered by `diff-match-patch`."""
    matcher = diff_match_patch()
    differences = matcher.diff_main(str(old), str(new))
    matcher.diff_cleanupSemantic(differences)
    rendered = Text()
    for operation, data in differences:
        if not data:
            continue
        if operation == 1:
            rendered.append(data, style="green")
        elif operation == -1:
            rendered.append(data, style="red strike")
        else:
            rendered.append(data, style="dim")
    return rendered


def print_diff(old: str, new: str) -> None:
    _rich_console().print(render_diff(old, new))


def _print_two_columns(left: str, right: str) -> None:
    """Print muted left/right footer columns when terminal width permits."""
    width = _terminal_width()
    padding = width - len(left) - len(right) - 1
    if padding >= 4:
        print(_muted(left + (" " * padding) + right), flush=True)
        return
    print_wrapped(left, color=_tone("muted", "bright_black"), dim=True)
    print_wrapped(right, color=_tone("muted", "bright_black"), dim=True)


def _readline_quote(text: str) -> str:
    if not color_enabled():
        return text
    return _ANSI_RE.sub("\x01" + r"\1" + "\x02", text)


_PREVIOUS_WINCH: Any = None


def _on_resize(signum: int, frame: Any) -> None:
    """SIGWINCH: chain the existing readline handler; don't redisplay twice.

    In particular, do NOT call readline.redisplay() in addition to readline's
    own SIGWINCH rewrapping. Duplicated prompt/characters occur otherwise.
    """
    previous = _PREVIOUS_WINCH
    if callable(previous) and previous is not _on_resize:
        previous(signum, frame)


def _pt_prompt(mode: str | None = None) -> list[tuple[str, str]]:
    arrow = "❯" if _unicode() else ">"
    tag = f"[{mode}]" if mode else ""
    rendered = [("class:arrow", arrow)]
    if tag:
        rendered.append(("class:mode", tag))
    rendered.append(("", " "))
    return rendered


class _AgentCompleter(Completer):
    """Slash-command + safe `@file` completion for prompt_toolkit."""

    def get_completions(self, document: Any, complete_event: Any):  # type: ignore[no-untyped-def]
        text_before_cursor = document.text_before_cursor
        if re.match(r"^\s*/[\w?-]*$", text_before_cursor):
            prefix = text_before_cursor.strip()
            start_position = -len(prefix)
            for command in SLASH_COMMANDS:
                if command.lower().startswith(prefix.lower()):
                    yield Completion(command, start_position=start_position, display=command)
            return

        word = document.get_word_before_cursor(WORD=True)
        if word.startswith("@"):
            prefix = word[1:].lower()
            for candidate in _safe_file_candidates():
                if candidate.lower().startswith(prefix):
                    yield Completion(
                        "@" + candidate,
                        start_position=-len(word),
                        display=candidate,
                        display_meta="file",
                    )


def _prompt(mode: str | None = None) -> str:
    tag = f"[{mode}]" if mode else ""
    arrow_char = "❯" if _unicode() else ">"
    if not color_enabled():
        return arrow_char + tag + " "
    accent = _accent()
    label = paint(tag, color=_tone("warning", "yellow")) if tag else ""
    arrow = paint(arrow_char, color=accent)
    return arrow + label + " "


class Spinner:
    """Tiny stdlib terminal spinner; no output when not attached to a TTY."""

    def __init__(self, label: str = "Thinking") -> None:
        self.label = label
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._started = time.monotonic()

    def start(self) -> None:
        if not _tty():
            return
        self._started = time.monotonic()
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        frames = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏" if _unicode() else "-\\|/"
        index = 0
        while not self._stop.is_set():
            elapsed = int(time.monotonic() - self._started)
            frame = frames[index % len(frames)]
            index += 1
            rendered = paint(frame, color=_accent(), bold=True) + " " + paint(
                f"{self.label}... {_elapsed(elapsed)}",
                color=_tone("muted", "bright_black"),
                dim=True,
            )
            sys.stdout.write("\r\x1b[2K" + rendered if color_enabled() else "\r" + rendered)
            sys.stdout.flush()
            self._stop.wait(0.1)
        _clear_line()

    def stop(self) -> None:
        if self._thread is None:
            return
        self._stop.set()
        self._thread.join(timeout=1.0)
        self._thread = None
        _clear_line()


def _tty() -> bool:
    try:
        return sys.stdout.isatty()
    except Exception:
        return False


def _clear_line() -> None:
    if _tty():
        sys.stdout.write("\r\x1b[2K" if color_enabled() else "\r" + " " * 60 + "\r")
        sys.stdout.flush()


def _elapsed(seconds: int) -> str:
    minutes, sec = divmod(max(0, seconds), 60)
    return f"{minutes}m{sec:02d}s" if minutes else f"{sec}s"


def _print_help() -> None:
    width = _terminal_width()
    print(paint("asm-llm Agent", color=_accent(), bold=True))
    print_wrapped(HELP, width=width)
    print(_muted(wrap_terminal(
        "Theme: AGENT_THEME=" + ",".join(THEMES)
        + " ; accent=AGENT_ACCENT=#RRGGBB ; color=AGENT_COLOR=auto|always|never ; NO_COLOR=1",
        width=width,
    )))


def _json(value: Any, limit: int = 2_000) -> str:
    try:
        rendered = json.dumps(value, ensure_ascii=False)
    except Exception:
        rendered = repr(value)
    return _short(rendered, limit)


def _positive_int(raw: str, current: int, label: str, minimum: int = 1) -> int:
    if not raw:
        print(f"{label} = {current}")
        return current
    try:
        value = int(raw.strip())
    except ValueError:
        print(f"error: {label} must be integer")
        return current
    if value < minimum:
        print(f"error: {label} must be >= {minimum}")
        return current
    return value


def _clip(text: Any, limit: int = 160) -> str:
    rendered = str(text).replace("\n", " ").strip()
    return rendered if len(rendered) <= limit else rendered[: max(0, limit - 1)] + "…"


def _marker(kind: str) -> str:
    if _unicode():
        return {
            "ok": "✓", "fail": "✗", "run": "⏺", "retry": "↻", "warn": "!", "think": "✻", "user": "❯",
        }.get(kind, "·")
    return {
        "ok": "OK", "fail": "X", "run": ">", "retry": "R", "warn": "!", "think": "*", "user": ">",
    }.get(kind, "-")


def _rule(width: int | None = None, char: str | None = None) -> str:
    """Thin horizontal rule used to separate turns; no trailing newline."""
    if char is None:
        char = "─" if _unicode() else "-"
    return char * max(8, (width or _terminal_width()) - 1)


def clear_screen() -> None:
    """Clear terminal scrollback when attached to a TTY; never call `clear` shell."""
    if not _tty():
        return
    try:
        sys.stdout.write("\x1b[2J\x1b[3J\x1b[H")
        sys.stdout.flush()
    except Exception:
        pass


def _args_of(event: dict[str, Any]) -> dict[str, Any]:
    args = event.get("args", {})
    return args if isinstance(args, dict) else {}


def _tool_call_summary(name: str, args: dict[str, Any]) -> str:
    if name == "list_tools":
        return "list_tools"
    if name == "read_file":
        path = _clip(args.get("path", "?"), 100)
        ranges: list[str] = []
        if args.get("start_line") not in {None, 1}:
            ranges.append(f"start={args.get('start_line')}")
        if args.get("max_lines") is not None:
            ranges.append(f"max_lines={args.get('max_lines')}")
        return " ".join(["read_file", path, *ranges])
    if name == "list_files":
        path = _clip(args.get("path", "."), 100)
        extra: list[str] = []
        if args.get("recursive"):
            extra.append("recursive")
        if args.get("max_entries") is not None:
            extra.append(f"max={args.get('max_entries')}")
        return " ".join(["list_files", path, *extra])
    if name == "search_files":
        pattern = _clip(args.get("pattern", ""), 80)
        path = _clip(args.get("path", "."), 60)
        extra = []
        if args.get("glob"):
            extra.append(f"glob={args.get('glob')}")
        if args.get("regex"):
            extra.append("regex")
        if args.get("case_sensitive"):
            extra.append("case")
        if args.get("max_matches") is not None:
            extra.append(f"max={args.get('max_matches')}")
        return " ".join([f"search_files {pattern!r}", path, *extra])
    if name == "git_status":
        path = _clip(args.get("path", "."), 100)
        return f"git_status {path}" if path != "." else "git_status"
    if name == "git_diff":
        path = _clip(args.get("path", "."), 100)
        extra = ["staged"] if args.get("staged") else []
        return " ".join(["git_diff", *( [path] if path != "." else [] ), *extra])
    if name in {"edit_file", "write_file"}:
        path = _clip(args.get("path", "?"), 100)
        return f"{name} {path}"
    return name


def _tool_result_summary(name: str, result: Any) -> tuple[str, bool, bool]:
    """Return compact one-line summary, ok flag, warning flag."""
    if not isinstance(result, dict):
        return _clip(result, 240), False, True
    ok = result.get("ok") is True
    if result.get("ok") is False:
        error = _clip(result.get("error", "failed"), 180)
        hints: list[str] = []
        suggestions = result.get("did_you_mean")
        if isinstance(suggestions, list) and suggestions:
            hints.append("did you mean: " + ", ".join(str(item) for item in suggestions[:3]))
        suffix = "; " + "; ".join(hints) if hints else ""
        return f"{name} failed: {error}{suffix}", False, True

    truncated = bool(result.get("truncated") or result.get("has_more_lines") or result.get("observation_truncated"))
    if name == "read_file":
        path = _clip(result.get("path", "?"), 100)
        start = result.get("start_line", 1)
        end = result.get("end_line", start)
        total = result.get("total_lines", "?")
        lines = result.get("lines_returned", "?")
        state = "truncated" if truncated else "complete"
        return f"read_file {path} · lines {start}-{end}/{total} ({lines} returned) · {state}", ok, truncated
    if name == "list_files":
        path = _clip(result.get("path", "."), 100)
        entries = result.get("entries", [])
        count = len(entries) if isinstance(entries, list) else "?"
        suffix = " · truncated" if result.get("truncated") else ""
        return f"list_files {path} · {count} entries{suffix}", ok, bool(result.get("truncated"))
    if name == "search_files":
        matches = result.get("matches", [])
        count = len(matches) if isinstance(matches, list) else "?"
        scanned = result.get("files_scanned", "?")
        skipped = result.get("files_skipped", 0)
        suffix_parts = []
        if result.get("truncated"):
            suffix_parts.append("truncated")
        suggestions = result.get("did_you_mean")
        if isinstance(suggestions, list) and suggestions:
            suffix_parts.append("did you mean: " + ", ".join(str(item) for item in suggestions[:3]))
        suffix = " · " + " · ".join(suffix_parts) if suffix_parts else ""
        return f"search_files · {count} matches · {scanned} scanned · {skipped} skipped{suffix}", ok, bool(suffix_parts)
    if name == "list_tools":
        tools = result.get("tools", [])
        count = len(tools) if isinstance(tools, list) else "?"
        return f"list_tools · {count} read-only tools", ok, False
    if name == "git_status":
        entries = result.get("entries", [])
        count = len(entries) if isinstance(entries, list) else "?"
        branch = result.get("branch", "")
        state = "clean" if result.get("clean") else f"{count} changed"
        prefix = f"git_status ({branch}) · " if branch else "git_status · "
        return f"{prefix}{state}{' · truncated' if truncated else ''}", ok, truncated
    if name == "git_diff":
        path = _clip(result.get("path", "."), 80)
        lines = result.get("lines_returned", 0)
        total = result.get("total_lines", lines)
        return f"git_diff {path} · {lines}/{total} lines{' · truncated' if truncated else ''}", ok, truncated
    if name in {"edit_file", "write_file"}:
        path = _clip(result.get("path", "?"), 80)
        size = result.get("bytes", 0)
        return f"{name} {path} · {size} bytes", ok, False
    return f"{name} ok{' · truncated' if truncated else ''}", ok, truncated


def _pretty_model_output(text: str) -> str:
    try:
        return json.dumps(json.loads(text), ensure_ascii=False, indent=2, default=str)
    except Exception:
        return text


def _render_compact_tool_listing() -> str:
    """Short `list_tools`; `/tools` + verbose render full schemas/safety."""
    result = aw.list_tools({})
    raw_tools = result.get("tools", [])
    tools = raw_tools if isinstance(raw_tools, list) else []
    lines = ["Current tools (read-only; `/tools` for full schemas):"]
    for tool in tools:
        if not isinstance(tool, dict):
            continue
        name = str(tool.get("name", "tool"))
        args = tool.get("args", {})
        arg_names = list(args) if isinstance(args, dict) else []
        required = tool.get("required", [])
        required_list = required if isinstance(required, list) else []
        arg_text = ", ".join(str(arg) for arg in arg_names) or "-"
        req_text = f"; required={','.join(str(item) for item in required_list)}" if required_list else ""
        description = _clip(tool.get("description", ""), 72)
        lines.append(f"- `{name}` ({arg_text}{req_text}) - {description}")
    lines.append("No shell, edit, web, delete, rename/move, test/build, git, external API, or subagent.")
    return "\n".join(lines)


def _strip_inline_markdown(line: str) -> str:
    """Plain-text version of a line for width math and no-color fallback."""
    text = re.sub(r"\*\*([^*]+)\*\*", r"\1", line)
    text = re.sub(r"`([^`]+)`", r"\1", text)
    stripped = text.lstrip()
    indent = text[: len(text) - len(stripped)]
    if stripped.startswith(("- ", "* ")):
        text = indent + ("•" if _unicode() else "-") + stripped[1:]
        stripped = text.lstrip()
        indent = text[: len(text) - len(stripped)]
    if re.match(r"^#{1,6}\s+", stripped):
        text = indent + re.sub(r"^#{1,6}\s+", "", stripped)
    return text


def _inline_markdown(line: str) -> str:
    """Render bullets, headings, `code`, **bold** on a single short line."""
    original = line.lstrip()
    indent = line[: len(line) - len(original)]
    if re.match(r"^#{1,6}\s+", original):
        return indent + paint(re.sub(r"^#{1,6}\s+", "", original).strip(), color=_accent(), bold=True)
    text = line
    stripped = text.lstrip()
    ind = text[: len(text) - len(stripped)]
    if stripped.startswith(("- ", "* ")):
        text = ind + ("•" if _unicode() else "-") + stripped[1:]
    parts = re.split(r"(`[^`]+`)", text)
    out: list[str] = []
    for part in parts:
        if part.startswith("`") and part.endswith("`") and len(part) > 2:
            out.append(paint(part[1:-1], color=_tone("warning", "yellow")))
            continue
        for piece in re.split(r"(\*\*[^*]+\*\*)", part):
            if piece.startswith("**") and piece.endswith("**") and len(piece) > 4:
                out.append(paint(piece[2:-2], bold=True))
            else:
                out.append(piece)
    return "".join(out)


_KEYWORDS = frozenset({
    "and", "as", "async", "await", "break", "case", "class", "const", "continue", "def",
    "del", "do", "elif", "else", "enum", "except", "export", "extends", "false", "fi",
    "for", "from", "function", "if", "impl", "import", "in", "is", "lambda", "let",
    "match", "new", "none", "not", "null", "or", "pass", "private", "protected", "pub",
    "public", "raise", "return", "select", "static", "struct", "super", "switch", "this",
    "throw", "trait", "true", "try", "type", "use", "var", "void", "while", "with", "yield",
})
_JSON_KEYWORDS = frozenset({"true", "false", "null"})
_SHELL_KEYWORDS = frozenset({"if", "then", "else", "elif", "fi", "for", "while", "do", "done", "case", "esac", "in", "function"})
_SQL_KEYWORDS = frozenset({
    "select", "from", "where", "insert", "update", "delete", "join", "left", "right",
    "inner", "outer", "on", "and", "or", "not", "null", "create", "table", "alter",
    "drop", "limit", "order", "by", "group",
})
_SYNTAX_TOKEN_RE = re.compile(
    r"(?P<comment>/\*.*?\*/|//.*|#.*|--.*)"
    r"|(?P<string>\"(?:\\.|[^\"\\])*\"|'(?:\\.|[^'\\])*'|`(?:\\.|[^`\\])*`)"
    r"|(?P<number>\b\d+(?:\.\d+)?\b)"
    r"|(?P<word>\b[A-Za-z_]+\b)",
    re.DOTALL,
)


def _syntax_highlight(code: str, language: str = "") -> str:
    """Small dependency-free syntax highlighter for fenced answer blocks."""
    if not color_enabled() or not code.strip():
        return code
    lang = language.strip().lower().split(",", 1)[0]
    keywords = _KEYWORDS
    if lang in {"json", "jsonc"}:
        keywords = _JSON_KEYWORDS
    elif lang in {"sh", "shell", "bash", "zsh", "console"}:
        keywords = _SHELL_KEYWORDS
    elif lang == "sql":
        keywords = _SQL_KEYWORDS

    def replace(match: re.Match[str]) -> str:
        token = match.group(0)
        kind = match.lastgroup
        if kind == "comment":
            return paint(token, color=_tone("muted", "bright_black"), dim=True)
        if kind == "string":
            return paint(token, color=_tone("success", "green"))
        if kind == "number":
            return paint(token, color=_tone("warning", "yellow"))
        if kind == "word" and token.lower() in keywords:
            return paint(token, color=_accent(), bold=True)
        return token

    return _SYNTAX_TOKEN_RE.sub(replace, code)


def _split_table_row(line: str) -> list[str]:
    """Split a pipe row; support escaped `\|`, `\\|`, and pipes inside `code`."""
    body = line.strip()
    if body.startswith("|"):
        body = body[1:]
    if body.endswith("|"):
        slash_count = 0
        cursor = len(body) - 2
        while cursor >= 0 and body[cursor] == "\\":
            slash_count += 1
            cursor -= 1
        if slash_count % 2 == 0:
            body = body[:-1]
    cells: list[str] = []
    current: list[str] = []
    in_code = False
    escaped = False
    for char in body:
        if escaped:
            if char == "|":
                current.append("|")
            else:
                current.append("\\")
                current.append(char)
            escaped = False
            continue
        if char == "\\":
            escaped = True
            continue
        if char == "`":
            in_code = not in_code
            current.append(char)
            continue
        if char == "|" and not in_code:
            cells.append("".join(current).strip())
            current = []
            continue
        current.append(char)
    if escaped:
        current.append("\\")
    cells.append("".join(current).strip())
    return cells


def _is_table_separator(line: str) -> bool:
    cells = _split_table_row(line)
    if not cells:
        return False
    return all(re.fullmatch(r":?-{3,}:?", cell.replace(" ", "")) for cell in cells)


def _is_table_start(lines: list[str], index: int) -> bool:
    return (
        index + 1 < len(lines)
        and lines[index].strip().startswith("|")
        and _split_table_row(lines[index]) != []
        and _is_table_separator(lines[index + 1])
    )


def _print_table(headers: list[str], rows: list[list[str]]) -> None:
    columns = max([len(headers), *(len(row) for row in rows)] or [1])

    def pad(row: list[str]) -> list[str]:
        return row + [""] * (columns - len(row))

    headers = pad(headers)
    rows = [pad(row) for row in rows]
    widths = [1] * columns
    for row in [headers, *rows]:
        for index, cell in enumerate(row):
            widths[index] = max(widths[index], len(_strip_inline_markdown(cell)))

    def render_row(row: list[str]) -> str:
        rendered: list[str] = []
        for index, cell in enumerate(row):
            plain_len = len(_strip_inline_markdown(cell))
            rendered.append(_inline_markdown(cell) + " " * max(0, widths[index] - plain_len))
        return "| " + " | ".join(rendered) + " |"

    print(render_row(headers), flush=True)
    print("|" + "|".join("-" * (width + 2) for width in widths) + "|", flush=True)
    for row in rows:
        print(render_row(row), flush=True)


def print_answer(text: Any) -> None:
    """Terminal Markdown printing; preserve code blocks + render simple tables."""
    width = _terminal_width() - 1
    lines = str(text).splitlines() or [""]
    in_code = False
    code_language = ""
    index = 0
    while index < len(lines):
        line = lines[index]
        if line.lstrip().startswith("```"):
            print(line, flush=True)
            if in_code:
                code_language = ""
            else:
                fence = line.strip()[3:].strip()
                code_language = fence.split(None, 1)[0].strip("{}.") if fence else ""
            in_code = not in_code
            index += 1
            continue
        if in_code:
            print(_syntax_highlight(line, code_language), flush=True)
            index += 1
        elif not line.strip():
            print()
            index += 1
        elif not in_code and _is_table_start(lines, index):
            headers = _split_table_row(line)
            index += 2
            rows: list[list[str]] = []
            while index < len(lines) and lines[index].strip().startswith("|"):
                rows.append(_split_table_row(lines[index]))
                index += 1
            _print_table(headers, rows)
        else:
            plain = _strip_inline_markdown(line)
            if len(plain) <= width:
                print(_inline_markdown(line), flush=True)
            else:
                print_wrapped(plain)
            index += 1


MODES = {"final", "compact", "verbose"}

SLASH_COMMANDS = sorted({
    "/help", "/clear", "/reset", "/new", "/status", "/model", "/root", "/pwd", "/tools", "/write",
    "/max-steps", "/steps", "/max-tokens", "/tokens", "/ctx", "/context", "/threads",
    "/mode", "/trace", "/verbose", "/quiet", "/compact", "/last", "/diff", "/history", "/memory",
    "/fullscreen", "/tui", "/events", "/harness", "/eval", "/theme", "/color", "/routing", "/backend", "/quit", "/exit", "/q",
})

def _git_branch(root: Path) -> str | None:
    try:
        git_dir = root / ".git"
        if git_dir.is_file():
            pointer = git_dir.read_text(encoding="utf-8", errors="replace").strip()
            if pointer.startswith("gitdir:"):
                git_dir = (root / pointer.split(":", 1)[1].strip()).resolve()
            else:
                return None
        head = (git_dir / "HEAD").read_text(encoding="utf-8", errors="replace").strip()
        if head.startswith("ref: refs/heads/"):
            return head.rsplit("/", 1)[-1]
        if len(head) >= 7:
            return head[:7]
    except OSError:
        return None
    return None


def _safe_file_candidates(limit: int = 500) -> list[str]:
    """Read-only safe file list for `@file` completion."""
    try:
        result = aw.list_files({"path": ".", "recursive": True, "max_entries": limit})
    except Exception:
        return []
    entries = result.get("entries", [])
    if not isinstance(entries, list):
        return []
    return [
        str(entry.get("path", ""))
        for entry in entries
        if isinstance(entry, dict)
        and entry.get("type") == "file"
        and str(entry.get("path", ""))
    ][:limit]


def _short_root(root: Path) -> str:
    try:
        home = Path.home().resolve()
        resolved = root.resolve()
        return "~/" + resolved.relative_to(home).as_posix()
    except (OSError, ValueError):
        return str(root)


class _CompactAnswerStreamer:
    """Incrementally extract and print final answer text during compact streaming."""

    _KEY_RE = re.compile(r'"answer"\s*:\s*"')

    def __init__(self, *, tools: bool) -> None:
        self.tools = tools
        self.started = False
        self.finished = False
        self._buf = ""
        self._cursor = 0
        self._escape = False

    def feed(self, chunk: str) -> str:
        if self.finished or not chunk:
            return ""
        if not self.tools:
            self.started = True
            return chunk
        self._buf += chunk
        if not self.started:
            search_from = 0
            think_start = self._buf.rfind("<think>")
            if think_start != -1:
                think_end = self._buf.find("</think>", think_start)
                if think_end == -1:
                    return ""
                search_from = think_end + len("</think>")
            match = self._KEY_RE.search(self._buf, search_from)
            if not match:
                return ""
            self.started = True
            self._cursor = match.end()
        out: list[str] = []
        while self._cursor < len(self._buf):
            ch = self._buf[self._cursor]
            self._cursor += 1
            if self._escape:
                self._escape = False
                if ch == "n":
                    out.append("\n")
                elif ch == "t":
                    out.append("\t")
                elif ch == "r":
                    out.append("\r")
                else:
                    out.append(ch)
            elif ch == "\\":
                self._escape = True
            elif ch == '"':
                self.finished = True
                break
            else:
                out.append(ch)
        return "".join(out)


class AgentCli:
    def __init__(
        self,
        *,
        max_steps: int = 4,
        max_tokens: int = 512,
        verbose: bool = False,
        mode: str | None = None,
    ) -> None:
        if mode is None:
            mode = "verbose" if verbose else "compact"
        if mode not in MODES:
            raise ValueError(f"mode must be one of {sorted(MODES)}")
        self.session: list[dict[str, Any]] = []
        self.max_steps = max(1, max_steps)
        self.max_tokens = max(1, max_tokens)
        self.mode = mode
        self.last_answer = ""
        self._spinner: Spinner | None = None
        self._saw_list_tools = False
        self._saw_other_tools = False
        self._agent_max_tokens: int | None = None
        self._input_history: list[str] = []
        self._last_context: dict[str, Any] | None = None
        self._streaming_model_output = False
        self.memory_path: Path | None = None

    @property
    def verbose(self) -> bool:
        return self.mode == "verbose"

    @verbose.setter
    def verbose(self, value: bool) -> None:
        self.mode = "verbose" if value else "compact"

    # --------------------------- chat/agent modes ----------------------------

    def agent_mode(self) -> str:
        routing = os.environ.get("AGENT_TOOL_ROUTING", "auto").strip().lower()
        enabled = os.environ.get("AGENT_ENABLE_TOOLS", "1").strip().lower()
        if routing == "never" or enabled in {"0", "false", "no", "off"}:
            return "chat"
        return "agent"

    def set_chat_mode(self) -> None:
        os.environ["AGENT_TOOL_ROUTING"] = "never"
        os.environ["AGENT_ENABLE_TOOLS"] = "0"
        if self._agent_max_tokens is None:
            self._agent_max_tokens = self.max_tokens
        if self.max_tokens > 256:
            self.max_tokens = 256

    def set_agent_mode(self) -> None:
        os.environ["AGENT_TOOL_ROUTING"] = "auto"
        os.environ["AGENT_ENABLE_TOOLS"] = "1"
        if self._agent_max_tokens is not None:
            self.max_tokens = self._agent_max_tokens
            self._agent_max_tokens = None

    def toggle_agent_mode(self) -> str:
        if self.agent_mode() == "chat":
            self.set_agent_mode()
        else:
            self.set_chat_mode()
        return _prompt(self.agent_mode())

    def _prompt_toolkit_session(self) -> PromptSession:
        session = getattr(self, "_pt_session", None)
        if session is not None:
            return session

        key_bindings = KeyBindings()

        @key_bindings.add("s-tab")
        def _toggle_agent(event: Any) -> None:
            self.toggle_agent_mode()
            event.app.invalidate()

        # Build footer for bottom_toolbar; will be updated each turn via get_bottom_toolbar
        def get_bottom_toolbar():
            elapsed = getattr(self, "_printed_elapsed", None)
            return self._footer_text(elapsed)

        session = PromptSession(
            history=InMemoryHistory(),
            completer=_AgentCompleter(),
            key_bindings=key_bindings,
            style=Style.from_dict({
                "arrow": "ansicyan bold",
                "mode": "ansibrightblack",
                "bottom-toolbar": "bg:default ansibrightblack",
                "bottom-toolbar.text": "bg:default ansibrightblack",
            }),
            complete_while_typing=True,
            multiline=False,
            bottom_toolbar=get_bottom_toolbar,
        )
        self._pt_session = session
        return session

    def read_input(self) -> str:
        """Read a line; Shift+Tab toggles chat/agent mode in place on a TTY."""
        prompt = _prompt(self.agent_mode())
        stdin_tty = False
        try:
            stdin_tty = sys.stdin.isatty()
        except Exception:
            stdin_tty = False
        if stdin_tty:
            use_prompt_toolkit = os.environ.get("AGENT_PROMPT_TOOLKIT", "1").strip().lower() not in {
                "0", "false", "no", "off",
            }
            if use_prompt_toolkit:
                try:
                    session = self._prompt_toolkit_session()
                    return session.prompt(message=lambda: _pt_prompt(self.agent_mode()))
                except (ImportError, AttributeError, OSError):
                    pass
            try:
                from agent import lineedit
            except ImportError:
                lineedit = None  # type: ignore[assignment]
            if lineedit is not None and lineedit.available():
                try:
                    return lineedit.read_line(
                        prompt,
                        on_toggle=self.toggle_agent_mode,
                        history=self._input_history,
                        commands=SLASH_COMMANDS,
                        file_commands=_safe_file_candidates,
                    )
                except (EOFError, KeyboardInterrupt):
                    raise
                except Exception:
                    # Fall back to input() if the raw reader cannot start
                    # (e.g. terminal does not support cbreak).
                    pass
        return input(_readline_quote(prompt) if color_enabled() else prompt)

    # --------------------------- terminal rendering ---------------------------

    def print_event(self, event: dict[str, Any]) -> None:
        kind = event.get("kind")
        accent = _accent()
        muted = _tone("muted", "bright_black")
        success = _tone("success", "green")
        warning = _tone("warning", "yellow")
        error = _tone("error", "red")
        mode = self.mode if self.mode in MODES else "compact"

        def spinner_start(label: str = "Thinking") -> None:
            self._spinner_stop()
            self._spinner = Spinner(label)
            self._spinner.start()

        def spinner_stop() -> None:
            self._spinner_stop()

        if kind == "model_call":
            self._streaming_model_output = False
            self._compact_streamer = None
            spinner_start("Thinking")
        elif kind == "model_output_chunk":
            spinner_stop()
            chunk = str(event.get("output", ""))
            if mode == "verbose":
                if not self._streaming_model_output:
                    print()
                    print(paint("[model output stream]", color=muted, bold=True))
                    self._streaming_model_output = True
                print(chunk, end="", flush=True)
            elif mode == "compact":
                streamer = getattr(self, "_compact_streamer", None)
                if streamer is None:
                    streamer = _CompactAnswerStreamer(tools=bool(event.get("tools", True)))
                    self._compact_streamer = streamer
                delta = streamer.feed(chunk)
                if delta:
                    if not getattr(self, "_streamed_answer", False):
                        print(paint(_marker("run"), color=accent, bold=True) + " ", end="", flush=True)
                        self._streamed_answer = True
                    print(delta, end="", flush=True)
        elif kind == "model_output":
            spinner_stop()
            if mode == "verbose":
                duration = event.get("duration_s")
                suffix = f" ({float(duration):.3f}s)" if isinstance(duration, (int, float)) else ""
                output = str(event.get("output", ""))
                if self._streaming_model_output:
                    print()
                    print_wrapped(
                        "[model output stream complete]" + suffix,
                        color=muted,
                        dim=True,
                    )
                else:
                    print_wrapped("[model output]" + suffix + " " + _pretty_model_output(output), color=muted, dim=True)
                self._streaming_model_output = False
            elif mode == "compact":
                if getattr(self, "_streamed_answer", False):
                    print()
                    self._compact_streamer = None
                else:
                    # Persistent reasoning marker so the turn still shows that the
                    # LM ran after the spinner clears (raw JSON stays verbose-only).
                    duration = event.get("duration_s")
                    took = f" for {float(duration):.1f}s" if isinstance(duration, (int, float)) else ""
                    print_wrapped("  " + _marker("think") + f" Thought{took}", color=muted, dim=True)
        elif kind == "tool_call":
            spinner_stop()
            name = str(event.get("name", "tool"))
            if name == "list_tools":
                self._saw_list_tools = True
            else:
                self._saw_other_tools = True
            if mode != "final":
                print_wrapped(
                    _marker("run") + " " + _tool_call_summary(name, _args_of(event)),
                    color=success, bold=True,
                )
                spinner_start("Running")
        elif kind == "tool_result":
            spinner_stop()
            if mode != "final":
                name = str(event.get("name", "tool"))
                summary, ok, truncated = _tool_result_summary(name, event.get("result", {}))
                print_wrapped(
                    ("  ⎿ " if _unicode() else "  `- ") + _marker("ok" if ok else "fail") + " " + summary,
                    color=success if ok else warning if truncated else error,
                )
                spinner_start("Thinking")
            else:
                spinner_start("Thinking")
        elif kind == "format_error":
            spinner_stop()
            if mode != "final":
                # Show think marker with retry info; hide error details to avoid
                # leaving "scar" log lines on screen. Details only visible in
                # verbose/trace mode and disappear on successful retry.
                think_text = "  " + _marker("think") + " invalid model output; retrying"
                if mode == "verbose":
                    print_wrapped(think_text, color=warning)
                    # In verbose: show error briefly; it will be replaced on success
                    error = str(event.get("error", "invalid output"))
                    if error:
                        print_wrapped(_clip(error, 180), color=warning, dim=True)
                else:
                    # Compact mode: just the think marker, no error detail
                    print_wrapped(think_text, color=muted, dim=True)
                spinner_start("Thinking")
        elif kind == "context_budget":
            spinner_stop()
            self._last_context = dict(event)
            try:
                est = int(event.get("prompt_tokens_est", 0))
                budget = int(event.get("prompt_budget_tokens", 1))
            except (TypeError, ValueError):
                est, budget = 0, 1
            if mode == "verbose":
                print_wrapped(
                    f"[context] prompt~{est} reserved={budget} ctx={event.get('ctx')} max_tokens={event.get('max_tokens')}",
                    color=muted,
                    dim=True,
                )
            elif est > budget:
                print_wrapped(
                    "[context] history trimmed to fit; raise /ctx or shorten request",
                    color=warning,
                )
            elif budget > 0 and est > budget * 0.9:
                print_wrapped("[context] context nearly full; history trimmed", color=muted)
        elif kind == "loop_detected":
            spinner_stop()
            if mode != "final":
                name = str(event.get("name", "tool"))
                suggestions = event.get("did_you_mean")
                suggestion_list = [str(item) for item in suggestions[:3]] if isinstance(suggestions, list) else []
                if suggestion_list:
                    suffix = " · did you mean: " + ", ".join(suggestion_list)
                else:
                    suffix = ""
                print_wrapped(f"{_marker('warn')} repeated {name}; requesting final or a different action{suffix}", color=warning)
                corrected = event.get("corrected_call")  # emitted in conversation; verbose rendered by next prompt
                if mode == "verbose" and corrected:
                    print_wrapped("[corrected call candidate] " + _json(corrected, 1_500), color=muted, dim=True)
                spinner_start("Thinking")
        elif kind == "loop_correction":
            return
        elif kind == "final":
            spinner_stop()
            if mode == "verbose":
                print(paint("[final]", color=accent, bold=True), flush=True)
        elif kind == "model_done":
            spinner_stop()
            if mode == "verbose":
                print(paint("[done]", color=success), flush=True)
        elif kind == "route":
            return

    def _spinner_stop(self) -> None:
        spinner = self._spinner
        self._spinner = None
        if spinner is not None:
            spinner.stop()

    def reset_session(self) -> None:
        """Drop LLM context + input cache; keep process config (model/root/limits)."""
        self._spinner_stop()
        self.session.clear()
        self.last_answer = ""
        self._saw_list_tools = False
        self._saw_other_tools = False
        self._last_context = None
        self._streaming_model_output = False
        try:
            from agent import memory
            memory.clear_session(self.memory_path)
        except Exception:
            pass
        if readline is not None:
            try:
                readline.clear_history()
            except Exception:
                pass
        self._input_history.clear()

    def load_memory(self) -> None:
        try:
            from agent import memory
            events = memory.load_session(self.memory_path)
            if events:
                self.session.extend(events)
        except Exception:
            pass

    def save_memory(self) -> None:
        try:
            from agent import memory
            memory.save_session(self.memory_path, self.session)
        except Exception:
            pass

    def memory_status(self) -> dict[str, Any]:
        conversation = [
            event for event in self.session if event.get("kind") in {"user", "assistant_final"}
        ]
        try:
            from agent import memory as memory_store
            enabled = memory_store.memory_enabled()
            on_disk = len(memory_store.load_session(self.memory_path)) if self.memory_path is not None else 0
        except Exception:
            enabled = self.memory_path is not None
            on_disk = 0
        return {
            "enabled": enabled and self.memory_path is not None,
            "path": str(self.memory_path) if self.memory_path else None,
            "events": len(self.session),
            "turns": len(conversation) // 2,
            "session_events_on_disk": on_disk,
        }

    # ------------------------------- one turn --------------------------------

    def run_turn(self, request: str) -> None:
        if not request.strip():
            return
        start_len = len(self.session)
        self._saw_list_tools = False
        self._saw_other_tools = False
        self._last_context = None
        self._streaming_model_output = False
        self._streamed_answer = False
        self._compact_streamer = None
        started = time.monotonic()
        print()
        print(paint(_rule(), color=_tone("muted", "bright_black"), dim=True))
        self._print_user_message(request)
        print()
        stream_enabled = self.verbose or (
            self.mode == "compact"
            and _tty()
            and os.environ.get("AGENT_STREAM", "1").strip().lower() not in {"0", "false", "no", "off"}
        )
        try:
            answer = aw.run_agent(
                request,
                max_steps=self.max_steps,
                max_tokens=self.max_tokens,
                history=self.session,
                on_event=self.print_event,
                list_tools_direct=False,
                stream_output=stream_enabled,
                on_confirm_write=self._confirm_write,
            )
        except KeyboardInterrupt:
            self._spinner_stop()
            print("\n" + paint("[cancelled]", color=_tone("warning", "yellow")) + " Current turn canceled.")
            # Drop incomplete events from this turn (e.g. a tool_call with no
            # tool_result yet) so the next rendered conversation stays valid;
            # session history from earlier turns is kept. /clear wipes all.
            del self.session[start_len:]
            return
        except Exception as e:
            self._spinner_stop()
            print("\n" + paint("[error]", color=_tone("error", "red"), bold=True))
            print_wrapped(str(e), color=_tone("error", "red"))
            # Keep conversation history from earlier turns; drop partial events
            # from this failed turn so the next rendered conversation stays valid.
            del self.session[start_len:]
            return

        # `run_agent` appended current tool events into session; add user + final for future turns.
        self.session.insert(start_len, {"kind": "user", "content": request})
        self.session.append({"kind": "assistant_final", "content": answer})
        self.last_answer = answer
        self._spinner_stop()
        self.save_memory()
        print()
        if self._streamed_answer:
            pass
        elif self._saw_list_tools and not self._saw_other_tools and self.mode != "verbose" and not str(answer).strip():
            print_answer_rich(_render_compact_tool_listing(), bullet=True)
        else:
            print_answer_rich(answer, bullet=True)
        self._printed_elapsed = time.monotonic() - started
        # Bottom rule framing the input area
        print(paint(_rule(_terminal_width(), char="─" if _unicode() else "-"), color=_tone("muted", "bright_black"), dim=True))

    def _confirm_write(self, path: str, diff_text: str) -> bool:
        """Interactive confirmation with diff preview before edit_file/write_file writes."""
        self._spinner_stop()
        print()
        print(paint(f"[write confirmation] {path}", color=_tone("warning", "yellow"), bold=True))
        if diff_text.strip():
            for line in diff_text.splitlines()[:60]:
                if line.startswith("+") and not line.startswith("+++"):
                    print(paint(line, color=_tone("success", "green")))
                elif line.startswith("-") and not line.startswith("---"):
                    print(paint(line, color=_tone("error", "red")))
                elif line.startswith("@@"):
                    print(paint(line, color=_accent()))
                else:
                    print(paint(line, color=_tone("muted", "bright_black"), dim=True))
        try:
            if not sys.stdin.isatty():
                return False
            reply = input(paint(f"Apply changes to {path}? [y/N]: ", color=_tone("warning", "yellow"), bold=True))
        except (EOFError, KeyboardInterrupt):
            return False
        return reply.strip().lower() in {"y", "yes"}

    def _print_user_message(self, request: str) -> None:
        """Echo the user's request with a hanging indent, Claude Code `❯` style."""
        color = _tone("user", "blue")
        marker = paint(_marker("user") + " ", color=color, bold=True)
        lines = wrap_terminal(request).splitlines() or [""]
        print(marker + paint(lines[0], color=color, bold=True), flush=True)
        for line in lines[1:]:
            print("  " + paint(line, color=color), flush=True)

    def _footer_text(self, elapsed_s: float | None = None) -> str:
        """Return single-line footer string for prompt_toolkit bottom_toolbar without printing."""
        context = self._last_context or {}
        if self._last_context:
            try:
                prompt_est = int(context.get("prompt_tokens_est", 0))
                reserved = int(context.get("prompt_budget_tokens", 0))
                ctx_text = f"ctx~{prompt_est}/{reserved}"
            except (TypeError, ValueError):
                ctx_text = f"ctx {aw.CTX}"
        else:
            ctx_text = f"ctx {aw.CTX}"
        branch = _git_branch(aw.AGENT_ROOT)
        location = _short_root(aw.AGENT_ROOT) + (f" ({branch})" if branch else "")
        engine = (
            aw.MODEL.name.removesuffix(".asmbin")
            if aw.active_backend() == "asm"
            else "gpu:" + (aw.OPENAI_MODEL or "server")
        )
        parts = [self.agent_mode(), self.mode, engine, ctx_text]
        if elapsed_s is not None:
            parts.append(f"{elapsed_s:.1f}s")
        core = " · ".join(parts)
        right = "? for shortcuts" if _unicode() else "Shift+Tab: mode"
        max_width = max(24, _terminal_width() - 1)
        sep = " | "
        ellipsis = "…" if _unicode() else "~"
        full_left = f"{core} · {location}"
        if len(full_left) + len(sep) + len(right) <= max_width:
            return f"{full_left}{sep}{right}"
        # Truncate location first so mode/engine/ctx/elapsed stay intact.
        avail_loc = max_width - len(core) - 3 - len(sep) - len(right)
        if avail_loc >= 6:
            loc_clipped = location[: avail_loc - 1] + ellipsis
            return f"{core} · {loc_clipped}{sep}{right}"
        avail_core = max(8, max_width - len(sep) - len(right))
        core_clipped = core if len(core) <= avail_core else core[: max(1, avail_core - 1)] + ellipsis
        return f"{core_clipped}{sep}{right}"

    def _footer(self, elapsed_s: float) -> str:
        """Print and return footer string."""
        footer_text = self._footer_text(elapsed_s)
        print_wrapped(footer_text, color=_tone("muted", "bright_black"), dim=True)
        return footer_text

    # ------------------------------ slash commands ---------------------------

    def handle_slash(self, line: str) -> bool:
        body = line.strip()[1:].strip()
        if not body:
            return False
        command, _, rest = body.partition(" ")
        command = command.lower()
        rest = rest.strip()

        if command in {"fullscreen", "tui"}:
            if not (sys.stdin.isatty() and sys.stdout.isatty()):
                print("error: /fullscreen requires an interactive TTY")
            else:
                from agent.fullscreen import run_fullscreen
                run_fullscreen(self)
                print(paint("returned from fullscreen", color=_tone("muted", "bright_black"), dim=True))
            return False
        if command in {"quit", "exit", "q"}:
            return True
        if command in {"help", "h", "?"}:
            _print_help()
            return False
        if command in {"clear", "reset", "new"}:
            scope = rest.strip().lower()
            if scope in {"screen", "scrollback"}:
                clear_screen()
                self.banner()
                print(paint("[clear]", color=_tone("success", "green")) + " screen refreshed; conversation kept.")
                return False
            if scope in {"history", "chat", "conversation"}:
                self.reset_session()
                print(paint("[clear]", color=_tone("success", "green")) + " LLM context + input cache cleared.")
                return False
            if scope:
                print("error: /clear [screen|history]")
                return False
            # Fresh CLI session: drop LLM context/history, forget input cache,
            # clear scrollback, then repaint the banner so it looks like a new run.
            self.reset_session()
            clear_screen()
            self.banner()
            print(paint("[clear]", color=_tone("success", "green")) + " new session; LLM context + cache cleared.")
            return False
        if command == "status":
            self.print_status()
            return False
        if command == "model":
            if aw.active_backend() == "gpu":
                print_wrapped("backend = gpu; model is loaded by GPU server, not an `.asmbin` file.")
                print_wrapped("server  = " + aw.OPENAI_BASE_URL)
                print_wrapped("model   = " + (aw.OPENAI_MODEL or "(server default)"))
                if rest:
                    print_wrapped("error: `/model PATH` requires backend asm; restart GPU server with another model, or `/backend asm`.", color=_tone("error", "red"))
                return False
            if rest:
                candidate = Path(rest).expanduser().resolve()
                aw.MODEL = candidate
                print_wrapped(f"model = {aw.MODEL}")
                if not aw.MODEL.is_file():
                    print_wrapped("warning: model file not found. Convert Qwen3 `.asmbin` first.", color=_tone("warning", "yellow"))
            else:
                print_wrapped(str(aw.MODEL))
            return False
        if command == "root":
            if rest:
                candidate = Path(rest).expanduser().resolve()
                if not candidate.is_dir():
                    print_wrapped(f"error: not a directory: {candidate}", color=_tone("error", "red"))
                else:
                    aw.AGENT_ROOT = candidate
                    print_wrapped(f"AGENT_ROOT = {aw.AGENT_ROOT}")
            else:
                print_wrapped(str(aw.AGENT_ROOT))
            return False
        if command == "pwd":
            print_wrapped(str(Path.cwd()))
            return False
        if command == "write":
            arg = rest.strip().lower()
            if not arg:
                print(f"write_tools = {'on' if aw.write_enabled() else 'off'}")
            elif arg in {"on", "1", "true", "enable"}:
                aw.ALLOW_WRITE = True
                print("write_tools = on (confirmation required per write)")
            elif arg in {"off", "0", "false", "disable"}:
                aw.ALLOW_WRITE = False
                print("write_tools = off (read-only)")
            else:
                print("error: /write [on|off]")
            return False

        if command == "tools":
            tools_disabled = os.environ.get("AGENT_ENABLE_TOOLS", "1").strip().lower() in {"0", "false", "no", "off"}
            routing_mode = os.environ.get("AGENT_TOOL_ROUTING", "auto").strip().lower()
            routing_disabled = routing_mode == "never"
            if tools_disabled:
                disabled_reason = "AGENT_ENABLE_TOOLS=0"
            elif routing_disabled:
                disabled_reason = "AGENT_TOOL_ROUTING=never"
            else:
                disabled_reason = "AGENT_ENABLE_TOOLS=0"
            print_wrapped(aw.render_tool_listing(
                tools_enabled=not tools_disabled and not routing_disabled,
                disabled_reason=disabled_reason,
            ))
            return False
        if command in {"max-steps", "steps"}:
            self.max_steps = _positive_int(rest, self.max_steps, "max_steps")
            print(f"max_steps = {self.max_steps}")
            return False
        if command in {"max-tokens", "tokens"}:
            self.max_tokens = _positive_int(rest, self.max_tokens, "max_tokens")
            print(f"max_tokens = {self.max_tokens}")
            return False
        if command in {"ctx", "context"}:
            aw.CTX = _positive_int(rest, aw.CTX, "ctx", minimum=32)
            print(f"ctx = {aw.CTX}")
            print(f"prompt_budget_tokens = {aw.prompt_budget_tokens(self.max_tokens)}")
            if aw.CTX < aw.estimate_tokens(aw.SYSTEM) + self.max_tokens + aw.CONTEXT_SAFETY_TOKENS:
                print_wrapped(
                    "warning: ASM_CTX is smaller than system prompt + answer budget; "
                    "asm-llm truncates the end of the prompt (where the request is).",
                    color=_tone("warning", "yellow"),
                )
            return False
        if command == "threads":
            aw.THREADS = _positive_int(rest, aw.THREADS, "threads")
            print(f"threads = {aw.THREADS}")
            return False
        if command in {"trace", "verbose"}:
            self.mode = "verbose"
            print("mode = verbose")
            print("trace = on")
            return False
        if command == "mode":
            choice = rest.strip().lower() or ""
            if not choice:
                print("mode =", self.mode)
                print("modes =", ", ".join(sorted(MODES)))
            elif choice in MODES:
                self.mode = choice
                print("mode =", self.mode)
                print("trace =", "on" if self.verbose else "off")
            else:
                print("error: /mode final|compact|verbose")
            return False
        if command == "quiet":
            self.mode = "final"
            print("mode = final")
            print("trace = off")
            return False
        if command == "compact":
            self.mode = "compact"
            print("mode = compact")
            print("trace = off")
            return False
        if command == "last":
            if self.last_answer:
                print()
                print_answer_rich(self.last_answer)
            else:
                print("no previous answer")
            return False
        if command == "diff":
            answers = [
                str(event.get("content", ""))
                for event in self.session
                if event.get("kind") == "assistant_final"
            ]
            if len(answers) < 2:
                print("no previous answer pair to diff")
            else:
                print_diff(answers[-2], answers[-1])
            return False
        if command in {"memory", "mem"}:
            choice = rest.strip().lower()
            if choice == "clear":
                try:
                    from agent import memory
                    target = self.memory_path
                    if target is None:
                        env = dict(os.environ); env["AGENT_MEMORY"] = "1"
                        target = memory.session_memory_path(aw.AGENT_ROOT, env)
                    memory.clear_session(target)
                except Exception:
                    pass
                self.session.clear()
                self.last_answer = ""
                print(paint("[memory]", color=_tone("success", "green")) + " long-term session memory cleared.")
                return False
            if choice == "off":
                os.environ["AGENT_MEMORY"] = "0"
                self.memory_path = None
                print("memory = off (current session context kept; disk file not deleted)")
                return False
            if choice == "on":
                os.environ["AGENT_MEMORY"] = "1"
                if self.memory_path is None:
                    try:
                        from agent import memory
                        self.memory_path = memory.session_memory_path(aw.AGENT_ROOT)
                        self.load_memory()
                    except Exception:
                        self.memory_path = None
                print("memory = on")
                return False
            status = self.memory_status()
            print_wrapped(_json(status, 4_000))
            print("toggles: /memory on|off ; /memory clear ; /clear wipes + resets session")
            return False
        if command in {"history", "turns"}:
            try:
                limit = max(1, int(rest)) if rest else 6
            except ValueError:
                print("error: /history [N]")
                return False
            turns = [
                event for event in self.session
                if event.get("kind") in {"user", "assistant_final"}
            ][-2 * limit:]
            if not turns:
                print("no prior turns in this session")
                return False
            for event in turns:
                is_user = event.get("kind") == "user"
                label = "User" if is_user else "Assistant"
                color = _tone("user", "blue") if is_user else _accent()
                print()
                print(paint(label + ":", color=color, bold=True))
                print_answer(event.get("content", ""))
            return False
        if command == "theme":
            choice = rest.strip().lower()
            if not choice:
                print("theme =", os.environ.get("AGENT_THEME", "claude"))
                print("accent =", _accent())
                print("themes =", ", ".join(THEMES))
            elif choice == "reset":
                os.environ["AGENT_THEME"] = "claude"
                os.environ.pop("AGENT_ACCENT", None)
                print("theme reset")
            elif choice.startswith("#"):
                if len(choice) == 7 and re.fullmatch(r"#[0-9a-fA-F]{6}", choice):
                    os.environ["AGENT_ACCENT"] = choice
                    print("accent =", choice)
                else:
                    print("error: use accent #RRGGBB, e.g. /theme accent #ff5f87")
            elif choice.startswith("accent "):
                value = rest[len("accent "):].strip()
                if re.fullmatch(r"#[0-9a-fA-F]{6}", value):
                    os.environ["AGENT_ACCENT"] = value
                    print("accent =", value)
                else:
                    print("error: use accent #RRGGBB, e.g. /theme accent #ff5f87")
            elif choice in THEMES:
                os.environ["AGENT_THEME"] = choice
                os.environ.pop("AGENT_ACCENT", None)
                print("theme =", choice)
                print("accent =", _accent())
            else:
                print("unknown theme; available =", ", ".join(THEMES))
                print("custom accent: /theme accent #RRGGBB")
            return False
        if command == "color":
            choice = rest.strip().lower() or "auto"
            if choice in {"auto", "always", "never"}:
                os.environ["AGENT_COLOR"] = choice
                if choice == "always":
                    os.environ.pop("NO_COLOR", None)
                print("color =", choice)
            else:
                print("error: /color auto|always|never")
            return False
        if command in {"routing", "tool-routing"}:
            choice = rest.strip().lower() or "auto"
            if choice not in {"auto", "always", "never"}:
                print("error: /routing auto|always|never")
            else:
                os.environ["AGENT_TOOL_ROUTING"] = choice
                os.environ["AGENT_ENABLE_TOOLS"] = "0" if choice == "never" else "1"
                print("routing =", choice)
            return False
        if command in {"backend", "engine"}:
            choice = rest.strip().lower()
            if not choice:
                print("backend =", aw.active_backend())
                print("backends = asm (local asm-llm), gpu (OpenAI-compatible server)")
                if aw.active_backend() == "gpu":
                    print("url =", aw.OPENAI_BASE_URL)
                    print("model =", aw.OPENAI_MODEL or "(server default)")
                return False
            if choice in {"asm", "cpu"}:
                aw.BACKEND = "asm"
                os.environ["AGENT_BACKEND"] = "asm"
                print("backend = asm (local asm-llm)")
            elif choice in {"gpu", "openai", "llama", "llama-server"}:
                aw.BACKEND = "gpu"
                os.environ["AGENT_BACKEND"] = "gpu"
                print("backend = gpu (OpenAI-compatible server)")
                print("url =", aw.OPENAI_BASE_URL)
            else:
                print("error: /backend asm|gpu")
            return False
        if command in {"harness", "eval"}:
            from agent import harness

            try:
                argv = shlex.split(rest)       # tokenize only; NO shell execution
            except ValueError as e:
                print(f"error: {e}")
                return False

            backend = None
            for token in list(argv):
                if token.lower() in {"mock", "real", "gpu"}:
                    backend = token.lower()
                    argv.remove(token)
                    break
            if backend:
                argv = ["--backend", backend, *argv]

            print("\n[harness]")
            status = harness.main(argv)
            print(f"harness_status={status}")
            return False
        if command == "events":
            wanted = rest.strip().lower()
            counts: dict[str, int] = {}
            for event in self.session:
                kind = str(event.get("kind", "unknown"))
                if wanted and wanted not in kind.lower():
                    continue
                counts[kind] = counts.get(kind, 0) + 1
            print_wrapped(_json(counts, 4_000))
            return False

        print(f"unknown command: /{command}; type /help")
        return False

    def print_status(self) -> None:
        session_counts: dict[str, int] = {}
        for event in self.session:
            kind = str(event.get("kind", "unknown"))
            session_counts[kind] = session_counts.get(kind, 0) + 1

        def row(label: str, value: Any) -> None:
            print_wrapped(f"{label} = {value}")

        row("version", VERSION)
        backend = aw.active_backend()
        row("backend", backend)
        if backend == "gpu":
            row("gpu_url", aw.OPENAI_BASE_URL)
            row("gpu_model", aw.OPENAI_MODEL or "(server default)")
            row("gpu_timeout_s", aw.OPENAI_TIMEOUT_S)
        else:
            row("asm_llm", f"{aw.ASM_LLM} ({'OK' if aw.ASM_LLM.is_file() else 'MISSING'})")
            row("model", f"{aw.MODEL} ({'OK' if aw.MODEL.is_file() else 'MISSING'})")
            row("threads", aw.THREADS)
        row("agent_root", f"{aw.AGENT_ROOT} ({'OK' if aw.AGENT_ROOT.is_dir() else 'MISSING'})")
        row("ctx", aw.CTX)
        if backend == "asm":
            row(
                "timeout_s",
                aw.TIMEOUT_S
                or f"auto (base={aw.TIMEOUT_BASE_S}s, prefill={aw.PREFILL_TOK_S}/s, decode={aw.DECODE_TOK_S}/s)",
            )
        row("max_steps", self.max_steps)
        row("max_tokens", self.max_tokens)
        row("prompt_budget_tokens", aw.prompt_budget_tokens(self.max_tokens))
        row("system_tokens_est", aw.estimate_tokens(aw.SYSTEM))
        if backend == "asm":
            row("timeout_est_s", aw.estimate_timeout_s(aw.estimate_tokens(aw.SYSTEM), self.max_tokens))
        if aw.CTX < aw.estimate_tokens(aw.SYSTEM) + self.max_tokens + aw.CONTEXT_SAFETY_TOKENS:
            row(
                "context_warning",
                "ASM_CTX too small for the system prompt + answer; raise /ctx (e.g. 4096) or lower max_tokens",
            )
        row("trace", self.verbose)
        row("mode", self.mode)
        row("agent_mode", self.agent_mode() + " (Shift+Tab chat↔agent)")
        row("routing", os.environ.get("AGENT_TOOL_ROUTING", "auto"))
        tools_disabled = os.environ.get("AGENT_ENABLE_TOOLS", "1").strip().lower() in {"0", "false", "no", "off"}
        routing_mode = os.environ.get("AGENT_TOOL_ROUTING", "auto").strip().lower()
        if tools_disabled:
            tools_state = "disabled (AGENT_ENABLE_TOOLS=0); render_chat_prompt, no tools"
        elif routing_mode == "never":
            tools_state = "disabled (AGENT_TOOL_ROUTING=never); render_chat_prompt, no tools"
        else:
            tools_state = "enabled read-only; model chooses list_tools/read_file/list_files/search_files"
        row("tools", tools_state)
        row("session_events", f"{len(self.session)} {json.dumps(session_counts, ensure_ascii=False)}")
        row("max_file_chars", aw.MAX_FILE_CHARS)
        row("max_obs_chars", aw.MAX_OBS_CHARS)
        row("max_history_chars", aw.MAX_HISTORY_CHARS)
        row("max_events", aw.MAX_EVENTS)
        row("max_turns", aw.MAX_CONVERSATION_TURNS)
        row("max_line_span", aw.MAX_LINE_SPAN)
        row("max_search_matches", aw.MAX_SEARCH_MATCHES)

    # ---------------------------------- REPL ---------------------------------

    def banner(self) -> None:
        width = _terminal_width()
        accent = _accent()
        unicode = _unicode()
        title = f"asm-llm Agent v{VERSION}"
        subtitle = "read-only tools · chat↔agent · session memory"

        print()
        if width < 52:
            print(paint(title, color=accent, bold=True))
            print_wrapped(subtitle, width=width, color=_tone("muted", "bright_black"), dim=True)
        elif unicode:
            logo = [" ▐▛███▛█", "▝▜██████▀", " ▝▝   ▝▝"]
            print(paint(logo[0], color=accent) + "   " + paint(title, color=accent, bold=True))
            print(paint(logo[1], color=accent) + "  " + _muted(subtitle))
            print(paint(logo[2], color=accent) + "  " + _muted("Claude Code-style terminal agent"))
        else:
            print(paint(title, color=accent, bold=True))
            print_wrapped(subtitle, width=width, color=_tone("muted", "bright_black"), dim=True)
            print_wrapped("Claude Code-style terminal agent", width=width, color=_tone("muted", "bright_black"), dim=True)

        backend = aw.active_backend()
        print_wrapped("backend : " + backend, width=width)
        if backend == "gpu":
            print_wrapped("server  : " + aw.OPENAI_BASE_URL, width=width)
            print_wrapped("model   : " + (aw.OPENAI_MODEL or "server default"), width=width)
        else:
            print_wrapped("model   : " + aw.MODEL.name, width=width)

        root_display = _short_root(aw.AGENT_ROOT)
        branch = _git_branch(aw.AGENT_ROOT)
        if branch:
            root_display += f" ({branch})"
        print_wrapped("root    : " + root_display, width=width)

        print_wrapped("output  : " + self.mode + "  (/mode)", width=width, color=_tone("muted", "bright_black"), dim=True)
        chat_mode = self.agent_mode() == "chat"
        sep = " · " if unicode else " | "
        print_wrapped(
            sep.join([
                "agent   : " + self.agent_mode(),
                "Shift+Tab chat↔agent" if unicode else "Shift+Tab chat/agent",
            ]),
            width=width, color=_tone("muted", "bright_black"), dim=True,
        )
        # Only show /help and /status in banner; full tools list via /status command
        print_wrapped(
            sep.join(["/help", "/status", "Shift+Tab", "/mode", "/trace", "/backend", "/model", "/root", "/quit"]),
            width=width, color=_tone("muted", "bright_black"), dim=True,
        )
        print()

        if backend == "asm":
            if not aw.ASM_LLM.is_file():
                print(paint("[warning]", color=_tone("warning", "yellow")) + f" asm-llm not found: {aw.ASM_LLM}; run `make inference FAST_Q8=1`.")
            if not aw.MODEL.is_file():
                print(paint("[warning]", color=_tone("warning", "yellow")) + f" model not found: {aw.MODEL}; set `/model PATH` or `ASM_MODEL`.")
        else:
            print(paint("[gpu]", color=_tone("success", "green")) + f" OpenAI-compatible server → {aw.OPENAI_BASE_URL}; server must be running.")
        print(paint(_rule(), color=_tone("muted", "bright_black"), dim=True))


    def repl(self) -> None:
        self.banner()

        # Linux SIGWINCH: re-query `_terminal_width` for future output and re-wrap
        # readline's current input. Already printed scrollback is terminal-dependent;
        # printed lines are emitted fully, never truncated to old width.
        global _PREVIOUS_WINCH
        old_winch = None
        has_winch = hasattr(signal, "SIGWINCH")
        if has_winch:
            old_winch = signal.getsignal(signal.SIGWINCH)   # type: ignore[attr-defined]
            _PREVIOUS_WINCH = old_winch
            signal.signal(signal.SIGWINCH, _on_resize)      # type: ignore[attr-defined]

        try:
            while True:
                try:
                    line = self.read_input().strip()
                except EOFError:
                    print("\n" + paint("Bye.", color=_accent(), bold=True))
                    return
                except KeyboardInterrupt:
                    print("\n" + paint("[cancelled]", color=_tone("warning", "yellow")) + " Ctrl-C; use /quit or Ctrl-D to exit.")
                    continue

                if not line:
                    continue
                if self._input_history and self._input_history[-1] == line:
                    pass
                else:
                    self._input_history.append(line)
                if line.startswith("/"):
                    if self.handle_slash(line):
                        print(paint("Bye.", color=_accent(), bold=True))
                        return
                    continue
                if line.startswith("!"):
                    print(paint("No shell execution.", color=_tone("warning", "yellow")) + " Only `list_tools`, `read_file`, `list_files`, `search_files`; no `!command`.")
                    continue
                self.run_turn(line)
        finally:
            if has_winch and old_winch is not None:
                signal.signal(signal.SIGWINCH, old_winch)   # type: ignore[attr-defined]
            _PREVIOUS_WINCH = None


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Claude Code-style interactive CLI for llm.asm asm-llm + host-side agent wrapper",
    )
    parser.add_argument("request", nargs="*", help="one-shot request; omit for interactive REPL")
    parser.add_argument("-i", "--interactive", action="store_true", help="force interactive mode")
    parser.add_argument("--fullscreen", action="store_true", help="open full-screen curses UI instead of inline REPL")
    parser.add_argument("--max-steps", type=int, default=int(os.environ.get("AGENT_MAX_STEPS", "4")))
    parser.add_argument("--max-tokens", type=int, default=int(os.environ.get("AGENT_MAX_TOKENS", "512")))
    parser.add_argument("--model", type=str, help="Qwen3 `.asmbin` model path; sets ASM_MODEL for this run")
    parser.add_argument("--root", type=str, help="sandbox root; sets AGENT_ROOT for this run")
    parser.add_argument("--ctx", type=int, help="asm-llm `-c` context length")
    parser.add_argument("--threads", type=int, help="asm-llm `-t` workers")
    _env_backend = os.environ.get("AGENT_BACKEND", "asm").strip().lower()
    _backend_default = "gpu" if _env_backend in aw.GPU_BACKENDS else "asm"
    parser.add_argument("--backend", choices=["asm", "gpu"], default=_backend_default,
                        help="asm: local asm-llm CPU; gpu: OpenAI-compatible server (llama.cpp)")
    parser.add_argument("--no-trace", action="store_true", help="compact output; hide raw model/tool trace")
    parser.add_argument("--quiet", action="store_true", help="final answer + errors only")
    parser.add_argument("--trace", action="store_true", help="verbose mode; raw model output + full tool result")
    parser.add_argument("--mode", choices=sorted(MODES), default=os.environ.get("AGENT_UI_MODE", "compact"))
    parser.add_argument("--chat", action="store_true", help="fast chat mode: no tools, compact prompt, max_tokens<=256")
    parser.add_argument("--allow-write", action="store_true", help="enable opt-in edit_file/write_file with confirmation")
    parser.add_argument("--version", action="version", version=f"asm-llm-agent {VERSION}")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)

    aw.BACKEND = args.backend
    os.environ["AGENT_BACKEND"] = args.backend

    if args.model:
        aw.MODEL = Path(args.model).expanduser().resolve()
    if args.root:
        root = Path(args.root).expanduser().resolve()
        if not root.is_dir():
            print(f"error: --root is not a directory: {root}", file=sys.stderr)
            return 2
        aw.AGENT_ROOT = root
    if args.ctx is not None:
        aw.CTX = max(32, args.ctx)
    if args.threads is not None:
        aw.THREADS = max(1, args.threads)
    if args.chat:
        os.environ["AGENT_TOOL_ROUTING"] = "never"
        os.environ["AGENT_ENABLE_TOOLS"] = "0"
        args.max_tokens = min(args.max_tokens, 256)
    if args.allow_write:
        aw.ALLOW_WRITE = True

    if args.quiet:
        mode = "final"
    elif args.trace:
        mode = "verbose"
    elif args.no_trace:
        mode = "compact"
    else:
        mode = args.mode

    cli = AgentCli(
        max_steps=max(1, args.max_steps),
        max_tokens=max(1, args.max_tokens),
        mode=mode,
    )

    # Long-term session memory: restore this repo's local session if present.
    try:
        from agent import memory as memory_store
        cli.memory_path = memory_store.session_memory_path(aw.AGENT_ROOT)
        cli.load_memory()
    except Exception:
        cli.memory_path = None

    request = " ".join(args.request).strip()

    if request.startswith("/") and not args.interactive:
        cli.handle_slash(request)
        return 0
    if request:
        cli.run_turn(request)
        return 0
    if args.interactive or sys.stdin.isatty():
        if args.fullscreen:
            from agent.fullscreen import run_fullscreen
            run_fullscreen(cli)
        else:
            cli.repl()
        return 0

    # Non-TTY with no request: read one request from stdin, like CLI agents often do.
    piped = sys.stdin.read().strip()
    if piped:
        if piped.startswith("/"):
            cli.handle_slash(piped)
        else:
            cli.run_turn(piped)
    else:
        if args.fullscreen:
            from agent.fullscreen import run_fullscreen
            run_fullscreen(cli)
        else:
            cli.repl()
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\ninterrupted", file=sys.stderr)
        raise SystemExit(130)
    except BrokenPipeError:
        raise SystemExit(0)
