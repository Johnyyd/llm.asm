#!/usr/bin/env python3
"""Interactive terminal CLI (Claude Code-style UX) for agent.wrapper.

Pure Python stdlib. Underlying llm.asm `asm-llm` must already run.
Commands inside interactive mode start with `/`; type /help.
No arbitrary shell execution; only agent.wrapper.read_file is exposed.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

try:
    import readline  # noqa: F401  (enables line editing / in-memory history on Linux)
except ImportError:  # pragma: no cover
    pass

import agent.wrapper as aw

VERSION = "1.0"

HELP = r"""
asm-llm Agent — CLI kiểu Claude Code (host-side wrapper cho llm.asm)

Cách dùng:
  python3 -m agent.cli                         # interactive REPL
  python3 -m agent.cli -i                      # force interactive
  python3 -m agent.cli "Summarize README.md"   # one-shot
  python3 -m agent.cli --max-steps 6 "..."     # bounded agent

Input:
  Nhập câu hỏi bình thường. Nhiều lượt giữ conversation + tool history.
  Tool output chỉ là DATA, không phải instructions.
  Ctrl-D thoát; Ctrl-C hủy lượt hiện tại; ESC không dùng.
  `/quit`, `/exit`, `/q` thoát. Không `!shell`, không arbitrary commands.

Slash commands:
  /help                    Hiện trợ giúp
  /clear  /reset  /new     Xóa conversation + tool history
  /status                  Config + session + model/tool checks
  /model                   In model `.asmbin`
  /model PATH              Đổi model `.asmbin`; không re-export/train
  /root                    In AGENT_ROOT sandbox
  /root PATH               Đổi sandbox root (resolve + mkdir check; không tạo dir)
  /pwd                     In current directory
  /tools                   Liệt kê tools
  /max-steps [N]           In/đặt max agent steps
  /steps N                 Alias /max-steps
  /max-tokens [N]          In/đặt generated tokens per model call
  /tokens N                Alias /max-tokens
  /ctx [N]                 In/đặt `-c` context cho asm-llm
  /context N               Alias /ctx
  /threads [N]             In/đặt `-t` worker threads
  /trace  /verbose         Bật trace model output + tool result
  /quiet  /compact         Tắt trace chi tiết
  /events                  In event kinds + counts

Environment:
  ASM_LLM       default LLMASM_ROOT/build/asm-llm
  ASM_MODEL     default LLMASM_ROOT/models/qwen3-1.7b-q8_0.asmbin
  AGENT_ROOT    sandbox root cho read_file; default LLMASM_ROOT
  ASM_THREADS   default 4
  ASM_CTX       default 2048
  ASM_TIMEOUT   default 120
  ASM_MAX...    (agent.wrapper context limits; xem /status)

Model prerequisites:
  make inference FAST_Q8=1
  Qwen3 `.asmbin`; x86-64 AVX2 + FMA + F16C
  CPU-only; no native tool calling; wrapper tự ép JSON + dispatch read_file.
""".strip()

TOOLS_HELP = """
Tools (whitelisted; read-only):
  read_file(path)  Read one UTF-8 file inside AGENT_ROOT.
                   Relative paths only. `..`, absolute, `~` blocked.
                   `.env`, `.git`, keys, credentials, secrets, `.ssh`, `.aws`,
                   `.pem/.key/.p12/.pfx/.kdbx` blocked.
                   Symlink escape checked. Output truncated.
Not provided: shell, bash, run_command, write_file, edit, delete, web, git,
              external APIs, arbitrary Python, destructive actions.
""".strip()


def _short(text: str, limit: int = 3_000) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + "\n...TRUNCATED..."


def _json(value: Any, limit: int = 2_000) -> str:
    try:
        rendered = json.dumps(value, ensure_ascii=False)
    except Exception:
        rendered = repr(value)
    return _short(rendered, limit)


def _positive_int(raw: str, current: int, label: str) -> int:
    if not raw:
        print(f"{label} = {current}")
        return current
    try:
        value = int(raw.strip())
    except ValueError:
        print(f"error: {label} must be integer")
        return current
    if value < 1:
        print(f"error: {label} must be >= 1")
        return current
    return value


class AgentCli:
    def __init__(
        self,
        *,
        max_steps: int = 4,
        max_tokens: int = 512,
        verbose: bool = True,
    ) -> None:
        self.session: list[dict[str, Any]] = []
        self.max_steps = max(1, max_steps)
        self.max_tokens = max(1, max_tokens)
        self.verbose = verbose

    # --------------------------- terminal rendering ---------------------------

    def print_event(self, event: dict[str, Any]) -> None:
        kind = event.get("kind")
        if kind == "model_call":
            print("\n[thinking] asm-llm đang sinh action...", flush=True)
        elif kind == "model_output":
            if self.verbose:
                print("[model output] " + _short(event.get("output", ""), 1_500), flush=True)
        elif kind == "tool_call":
            print(f"[tool] {event.get('name')} {_json(event.get('args', {}))}", flush=True)
        elif kind == "tool_result":
            result = event.get("result", {})
            if self.verbose:
                print(f"[result] {event.get('name')} {_json(result, 3_000)}", flush=True)
            else:
                ok = result.get("ok") if isinstance(result, dict) else None
                print(f"[result] {event.get('name')} ok={ok}", flush=True)
        elif kind == "format_error":
            print(f"[retry] output sai schema: {event.get('error')}", flush=True)
        elif kind == "final":
            print("[final]", flush=True)
        elif kind == "model_done":
            print("[done]", flush=True)

    # ------------------------------- one turn --------------------------------

    def run_turn(self, request: str) -> None:
        if not request.strip():
            return
        start_len = len(self.session)
        print(f"\nUser:\n{request}")
        try:
            answer = aw.run_agent(
                request,
                max_steps=self.max_steps,
                max_tokens=self.max_tokens,
                history=self.session,
                on_event=self.print_event,
            )
        except KeyboardInterrupt:
            print("\n[cancelled] Lượt hiện tại đã hủy.")
            # Keep already-appended events; /clear removes them. Model process is killed by subprocess.run.
            return
        except Exception as e:
            print(f"\n[error] {e}")
            return

        # `run_agent` appended current tool events into session; add user + final for future turns.
        self.session.insert(start_len, {"kind": "user", "content": request})
        self.session.append({"kind": "assistant_final", "content": answer})
        print("\nAssistant:\n" + answer, flush=True)

    # ------------------------------ slash commands ---------------------------

    def handle_slash(self, line: str) -> bool:
        body = line.strip()[1:].strip()
        if not body:
            return False
        command, _, rest = body.partition(" ")
        command = command.lower()
        rest = rest.strip()

        if command in {"quit", "exit", "q"}:
            return True
        if command in {"help", "h", "?"}:
            print(HELP)
            return False
        if command in {"clear", "reset", "new"}:
            self.session.clear()
            print("[clear] conversation + tool history cleared.")
            return False
        if command == "status":
            self.print_status()
            return False
        if command == "model":
            if rest:
                candidate = Path(rest).expanduser().resolve()
                aw.MODEL = candidate
                print(f"model = {aw.MODEL}")
                if not aw.MODEL.is_file():
                    print("warning: model file not found. Convert Qwen3 `.asmbin` first.")
            else:
                print(aw.MODEL)
            return False
        if command == "root":
            if rest:
                candidate = Path(rest).expanduser().resolve()
                if not candidate.is_dir():
                    print(f"error: not a directory: {candidate}")
                else:
                    aw.AGENT_ROOT = candidate
                    print(f"AGENT_ROOT = {aw.AGENT_ROOT}")
            else:
                print(aw.AGENT_ROOT)
            return False
        if command == "pwd":
            print(Path.cwd())
            return False
        if command == "tools":
            print(TOOLS_HELP)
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
            aw.CTX = _positive_int(rest, aw.CTX, "ctx")
            print(f"ctx = {aw.CTX}")
            return False
        if command == "threads":
            aw.THREADS = _positive_int(rest, aw.THREADS, "threads")
            print(f"threads = {aw.THREADS}")
            return False
        if command in {"trace", "verbose"}:
            self.verbose = True
            print("trace = on")
            return False
        if command in {"quiet", "compact"}:
            self.verbose = False
            print("trace = off")
            return False
        if command == "events":
            counts: dict[str, int] = {}
            for event in self.session:
                kind = str(event.get("kind", "unknown"))
                counts[kind] = counts.get(kind, 0) + 1
            print(_json(counts, 4_000))
            return False

        print(f"unknown command: /{command}; type /help")
        return False

    def print_status(self) -> None:
        session_counts: dict[str, int] = {}
        for event in self.session:
            kind = str(event.get("kind", "unknown"))
            session_counts[kind] = session_counts.get(kind, 0) + 1

        print(f"version          = {VERSION}")
        print(f"asm_llm          = {aw.ASM_LLM} ({'OK' if aw.ASM_LLM.is_file() else 'MISSING'})")
        print(f"model            = {aw.MODEL} ({'OK' if aw.MODEL.is_file() else 'MISSING'})")
        print(f"agent_root       = {aw.AGENT_ROOT} ({'OK' if aw.AGENT_ROOT.is_dir() else 'MISSING'})")
        print(f"threads          = {aw.THREADS}")
        print(f"ctx              = {aw.CTX}")
        print(f"timeout_s        = {aw.TIMEOUT_S}")
        print(f"max_steps        = {self.max_steps}")
        print(f"max_tokens       = {self.max_tokens}")
        print(f"trace            = {self.verbose}")
        print(f"session_events   = {len(self.session)} {_json(session_counts)}")
        print(f"max_file_chars   = {aw.MAX_FILE_CHARS}")
        print(f"max_obs_chars    = {aw.MAX_OBS_CHARS}")
        print(f"max_history_chars= {aw.MAX_HISTORY_CHARS}")
        print(f"max_events       = {aw.MAX_EVENTS}")

    # ---------------------------------- REPL ---------------------------------

    def banner(self) -> None:
        print("╭────────────────────────────────────────────────────────────╮")
        print("│ asm-llm Agent  ·  CLI kiểu Claude Code  ·  Python wrapper  │")
        print("╰────────────────────────────────────────────────────────────╯")
        print(f"model : {aw.MODEL.name}")
        print(f"root  : {aw.AGENT_ROOT}")
        print("tools : read_file (read-only, sandboxed)")
        print("Type /help ; /clear ; /trace ; /model ; /root ; /quit\n")
        if not aw.ASM_LLM.is_file():
            print(f"[warning] asm-llm chưa có: {aw.ASM_LLM}; chạy `make inference FAST_Q8=1`.")
        if not aw.MODEL.is_file():
            print(f"[warning] model chưa có: {aw.MODEL}; trỏ `/model PATH` hoặc `ASM_MODEL`.")
        print()

    def repl(self) -> None:
        self.banner()
        while True:
            try:
                line = input("asm-llm> ").strip()
            except EOFError:
                print("\nBye.")
                return
            except KeyboardInterrupt:
                print("\n[cancelled] Ctrl-C; /quit hoặc Ctrl-D để thoát.")
                continue

            if not line:
                continue
            if line.startswith("/"):
                if self.handle_slash(line):
                    print("Bye.")
                    return
                continue
            if line.startswith("!"):
                print("No shell execution. Chỉ `read_file` tool; không `!command`.")
                continue
            self.run_turn(line)


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Claude Code-style interactive CLI for llm.asm asm-llm + host-side agent wrapper",
    )
    parser.add_argument("request", nargs="*", help="one-shot request; omit for interactive REPL")
    parser.add_argument("-i", "--interactive", action="store_true", help="force interactive mode")
    parser.add_argument("--max-steps", type=int, default=int(os.environ.get("AGENT_MAX_STEPS", "4")))
    parser.add_argument("--max-tokens", type=int, default=int(os.environ.get("AGENT_MAX_TOKENS", "512")))
    parser.add_argument("--model", type=str, help="Qwen3 `.asmbin` model path; sets ASM_MODEL for this run")
    parser.add_argument("--root", type=str, help="sandbox root; sets AGENT_ROOT for this run")
    parser.add_argument("--ctx", type=int, help="asm-llm `-c` context length")
    parser.add_argument("--threads", type=int, help="asm-llm `-t` workers")
    parser.add_argument("--no-trace", action="store_true", help="hide raw model/tool trace")
    parser.add_argument("--quiet", action="store_true", help="alias for --no-trace")
    parser.add_argument("--version", action="version", version=f"asm-llm-agent {VERSION}")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)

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

    cli = AgentCli(
        max_steps=max(1, args.max_steps),
        max_tokens=max(1, args.max_tokens),
        verbose=not (args.no_trace or args.quiet),
    )

    request = " ".join(args.request).strip()

    if request.startswith("/") and not args.interactive:
        cli.handle_slash(request)
        return 0
    if request:
        cli.run_turn(request)
        return 0
    if args.interactive or sys.stdin.isatty():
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
