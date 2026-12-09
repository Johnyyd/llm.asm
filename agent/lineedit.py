#!/usr/bin/env python3
"""Minimal raw-mode line editor for the interactive agent CLI.

Why this exists: Python's ``readline`` module can be libedit (not GNU
readline), and neither exposes a Python callback for arbitrary keys such as
Shift+Tab on all platforms. The interactive REPL therefore handles the TTY
path directly with termios, so Shift+Tab can switch chat/agent mode without
submitting the line.

Non-TTY callers (pipes, tests) should keep using ``input()``; this module is
only imported when stdin/stdout are real terminals.
"""
from __future__ import annotations

import codecs
import os
import re
import select
import shutil
import sys
from typing import Callable

_ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")

SHIFT_TAB = "toggle"


def visible_len(text: str) -> int:
    return len(_ANSI_RE.sub("", text))


class LineBuffer:
    """Small editable line model, independent from terminal I/O."""

    def __init__(self) -> None:
        self.text = ""
        self.pos = 0

    def insert(self, value: str) -> None:
        if not value:
            return
        self.text = self.text[: self.pos] + value + self.text[self.pos :]
        self.pos += len(value)

    def backspace(self) -> None:
        if self.pos <= 0:
            return
        self.text = self.text[: self.pos - 1] + self.text[self.pos :]
        self.pos -= 1

    def delete(self) -> None:
        if self.pos >= len(self.text):
            return
        self.text = self.text[: self.pos] + self.text[self.pos + 1 :]

    def left(self) -> None:
        self.pos = max(0, self.pos - 1)

    def right(self) -> None:
        self.pos = min(len(self.text), self.pos + 1)

    def home(self) -> None:
        self.pos = 0

    def end(self) -> None:
        self.pos = len(self.text)

    def clear_before(self) -> None:
        self.text = self.text[self.pos :]
        self.pos = 0

    def clear_after(self) -> None:
        self.text = self.text[: self.pos]

    def delete_word(self) -> None:
        start = self.pos
        while start > 0 and self.text[start - 1].isspace():
            start -= 1
        while start > 0 and not self.text[start - 1].isspace():
            start -= 1
        self.text = self.text[:start] + self.text[self.pos :]
        self.pos = start

    def set(self, value: str) -> None:
        self.text = value
        self.pos = len(value)


def _terminal_columns() -> int:
    try:
        return max(20, shutil.get_terminal_size((100, 24)).columns)
    except OSError:
        return 100


def _write(text: str) -> None:
    sys.stdout.write(text)
    sys.stdout.flush()


def _complete_slash(buf: LineBuffer, commands: list[str]) -> bool:
    """Tab-complete `/command` names; return False for ordinary Tab."""
    text = buf.text
    if not text.startswith("/") or any(char.isspace() for char in text):
        return False
    matches = [command for command in commands if command.startswith(text)]
    if not matches:
        return True
    match_count = len(matches)
    common = os.path.commonprefix(matches)
    if match_count == 1:
        buf.set(matches[0] + " ")
    elif len(common) > len(text):
        buf.set(common)
    return True


def _complete_at_file(buf: LineBuffer, files: list[str] | Callable[[], list[str]]) -> bool:
    """Tab-complete `@relative/path` references inside AGENT_ROOT."""
    text = buf.text[: buf.pos]
    token_start = buf.pos
    while token_start > 0 and not buf.text[token_start - 1].isspace():
        token_start -= 1
    token = buf.text[token_start : buf.pos]
    if not token.startswith("@"):
        return False
    needle = token[1:]
    available_files = files() if callable(files) else files
    matches = [path for path in available_files if path.startswith(needle)]
    if not matches:
        return True
    match_count = len(matches)
    common = os.path.commonprefix(matches)
    if match_count == 1:
        replacement = "@" + matches[0] + " "
    elif len(common) > len(needle):
        replacement = "@" + common
    else:
        return True
    buf.text = buf.text[:token_start] + replacement + buf.text[buf.pos :]
    buf.pos = token_start + len(replacement)
    return True


def _render(prompt: str, buf: LineBuffer) -> None:
    """Redraw one physical line; horizontally scroll long input."""
    cols = _terminal_columns()
    prompt_width = visible_len(prompt)
    avail = max(8, cols - prompt_width - 1)
    start = 0
    if buf.pos > avail:
        # Keep the cursor visible, leaving one column for the marker.
        start = buf.pos - avail
    view = buf.text[start : start + avail]
    prefix = "<" if start > 0 else ""
    cursor = prompt_width + len(prefix) + (buf.pos - start)
    _write("\r\x1b[2K" + prompt + prefix + view)
    _write("\r" + (f"\x1b[{cursor}C" if cursor else ""))


def _read_byte(fd: int) -> bytes:
    return os.read(fd, 1)


def _read_escape(fd: int) -> str | None:
    """Read a CSI/SS3 sequence after ESC. Return a symbolic key or None."""
    r, _, _ = select.select([fd], [], [], 0.05)
    if not r:
        return "esc"
    first = _read_byte(fd)
    if not first:
        return "esc"
    if first == b"O":
        r, _, _ = select.select([fd], [], [], 0.05)
        if not r:
            return "esc"
        final = _read_byte(fd)
        return {
            b"A": "up",
            b"B": "down",
            b"C": "right",
            b"D": "left",
            b"H": "home",
            b"F": "end",
        }.get(final)
    if first != b"[":
        return "esc"
    seq = b""
    while len(seq) < 8:
        r, _, _ = select.select([fd], [], [], 0.05)
        if not r:
            break
        chunk = _read_byte(fd)
        if not chunk:
            break
        seq += chunk
        if 0x40 <= chunk[0] <= 0x7E:
            break
    return {
        b"Z": "toggle",
        b"A": "up",
        b"B": "down",
        b"C": "right",
        b"D": "left",
        b"H": "home",
        b"F": "end",
        b"1~": "home",
        b"7~": "home",
        b"4~": "end",
        b"8~": "end",
        b"3~": "delete",
        b"200~": "paste-start",
        b"201~": "paste-end",
    }.get(seq)


def read_line(
    prompt: str,
    *,
    on_toggle: Callable[[], str] | None = None,
    history: list[str] | None = None,
    commands: list[str] | None = None,
    file_commands: list[str] | Callable[[], list[str]] | None = None,
    fd: int | None = None,
) -> str:
    """Read one line in cbreak mode. Raises EOFError/KeyboardInterrupt."""
    import termios
    import tty

    fd = sys.stdin.fileno() if fd is None else fd
    old = termios.tcgetattr(fd)
    buf = LineBuffer()
    hist = history if history is not None else []
    hist_index = len(hist)
    hist_saved = ""
    decoder = codecs.getincrementaldecoder("utf-8")("ignore")
    current_prompt = prompt
    pasting = False

    try:
        tty.setcbreak(fd)
        _render(current_prompt, buf)
        while True:
            char = decoder.decode(_read_byte(fd))
            if not char:
                continue
            if char == "\x1b":
                key = _read_escape(fd)
                if key == "toggle" and on_toggle is not None:
                    current_prompt = on_toggle()
                    _render(current_prompt, buf)
                elif key == "up":
                    if hist and hist_index > 0:
                        if hist_index == len(hist):
                            hist_saved = buf.text
                        hist_index -= 1
                        buf.set(hist[hist_index])
                    _render(current_prompt, buf)
                elif key == "down":
                    if hist and hist_index < len(hist) - 1:
                        hist_index += 1
                        buf.set(hist[hist_index])
                    elif hist_index == len(hist) - 1:
                        hist_index = len(hist)
                        buf.set(hist_saved)
                    _render(current_prompt, buf)
                elif key == "left":
                    buf.left(); _render(current_prompt, buf)
                elif key == "right":
                    buf.right(); _render(current_prompt, buf)
                elif key == "home":
                    buf.home(); _render(current_prompt, buf)
                elif key == "end":
                    buf.end(); _render(current_prompt, buf)
                elif key == "delete":
                    buf.delete(); _render(current_prompt, buf)
                elif key == "paste-start":
                    pasting = True
                elif key == "paste-end":
                    pasting = False
                continue
            if char in {"\r", "\n"}:
                _write("\n")
                return buf.text
            if char == "\x03":                # Ctrl-C fallback if ISIG is off
                raise KeyboardInterrupt
            if char in {"\x7f", "\x08"}:
                buf.backspace(); _render(current_prompt, buf)
            elif char == "\x04":              # Ctrl-D
                if not buf.text:
                    raise EOFError
                buf.delete(); _render(current_prompt, buf)
            elif char == "\x01":              # Ctrl-A
                buf.home(); _render(current_prompt, buf)
            elif char == "\x05":              # Ctrl-E
                buf.end(); _render(current_prompt, buf)
            elif char == "\x0b":              # Ctrl-K
                buf.clear_after(); _render(current_prompt, buf)
            elif char == "\x15":              # Ctrl-U
                buf.clear_before(); _render(current_prompt, buf)
            elif char == "\x17":              # Ctrl-W
                buf.delete_word(); _render(current_prompt, buf)
            elif char == "\x0c":              # Ctrl-L
                _write("\x1b[2J\x1b[H")
                _render(current_prompt, buf)
            elif char == "\t":
                if commands and _complete_slash(buf, commands):
                    _render(current_prompt, buf); continue
                if file_commands and _complete_at_file(buf, file_commands):
                    _render(current_prompt, buf); continue
                buf.insert("    "); _render(current_prompt, buf)
            elif char >= " ":
                buf.insert(char); _render(current_prompt, buf)
    finally:
        try:
            termios.tcsetattr(fd, termios.TCSADRAIN, old)
        except Exception:
            pass


def available() -> bool:
    try:
        import termios  # noqa: F401
        import tty  # noqa: F401
    except ImportError:
        return False
    return True
