#!/usr/bin/env python3
"""CLI tests; no asm-llm model required."""
from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path

import agent.cli as c
import agent.wrapper as aw
from agent.cli import AgentCli, _render_compact_tool_listing, print_answer


class OutputTests(unittest.TestCase):
    def test_wrap_terminal(self) -> None:
        from agent.cli import wrap_terminal

        long_line = "word " * 30 + "x" * 100
        wrapped = wrap_terminal(long_line, width=50)
        self.assertIn("\n", wrapped)
        self.assertTrue(all(len(line) <= 49 for line in wrapped.splitlines()), wrapped)
        self.assertEqual(wrap_terminal("a\n\nb", width=50), "a\n\nb")

        unbreakable = "x" * 100
        broken = wrap_terminal(unbreakable, width=32)
        self.assertGreater(len(broken.splitlines()), 1)
        self.assertEqual("".join(broken.splitlines()), unbreakable)

    def test_slash_harness(self) -> None:
        from agent import harness

        cli = AgentCli(verbose=False)
        called: list[list[str]] = []
        old_main = harness.main
        harness.main = lambda argv: called.append(argv) or 0
        try:
            self.assertFalse(cli.handle_slash("/harness scenarios.json real -v"))
        finally:
            harness.main = old_main
        self.assertEqual(called, [["--backend", "real", "scenarios.json", "-v"]])


class SlashCommandTests(unittest.TestCase):
    def test_commands(self) -> None:
        cli = AgentCli(max_steps=4, max_tokens=512, verbose=True)
        cli.session.append({"kind": "user", "content": "x"})
        old_ctx, old_threads = aw.CTX, aw.THREADS
        try:
            self.assertFalse(cli.handle_slash("/max-steps 6"))
            self.assertEqual(cli.max_steps, 6)
            self.assertFalse(cli.handle_slash("/steps 8"))
            self.assertEqual(cli.max_steps, 8)
            self.assertFalse(cli.handle_slash("/max-tokens 128"))
            self.assertEqual(cli.max_tokens, 128)
            self.assertFalse(cli.handle_slash("/ctx 1024"))
            self.assertEqual(aw.CTX, 1024)
            self.assertFalse(cli.handle_slash("/threads 4"))
            self.assertEqual(aw.THREADS, 4)
            self.assertFalse(cli.handle_slash("/quiet"))
            self.assertFalse(cli.verbose)
            self.assertFalse(cli.handle_slash("/trace"))
            self.assertTrue(cli.verbose)
            self.assertFalse(cli.handle_slash("/clear"))
            self.assertEqual(cli.session, [])
            self.assertFalse(cli.handle_slash("/unknown"))
            self.assertTrue(cli.handle_slash("/quit"))
        finally:
            aw.CTX, aw.THREADS = old_ctx, old_threads

    def test_ctx_minimum_is_32(self) -> None:
        cli = AgentCli(verbose=False)
        old_ctx = aw.CTX
        try:
            aw.CTX = 4096
            self.assertFalse(cli.handle_slash("/ctx 4"))
            self.assertEqual(aw.CTX, 4096)
        finally:
            aw.CTX = old_ctx

    def test_failed_turn_rolls_back_partial_events(self) -> None:
        cli = AgentCli(verbose=False)
        cli.session.append({"kind": "user", "content": "x"})
        start_len = len(cli.session)
        old_run = aw.run_agent

        def boom(*_args: object, **_kwargs: object) -> str:
            history = _kwargs.get("history")
            if isinstance(history, list):
                history.append({"kind": "tool_call", "name": "read_file", "args": {"path": "x"}})
                history.append({"kind": "tool_result", "name": "read_file", "content": {"ok": True}})
            raise RuntimeError("boom")

        aw.run_agent = boom  # type: ignore[assignment]
        try:
            cli.run_turn("new request")
        finally:
            aw.run_agent = old_run
        self.assertEqual(len(cli.session), start_len)
        self.assertEqual([event["kind"] for event in cli.session], ["user"])

    def test_model_and_root(self) -> None:
        cli = AgentCli()
        old_model, old_root = aw.MODEL, aw.AGENT_ROOT
        try:
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp).resolve()
                model = root / "x.asmbin"
                model.write_bytes(b"ASML")
                self.assertFalse(cli.handle_slash(f"/root {root}"))
                self.assertEqual(aw.AGENT_ROOT, root)
                self.assertFalse(cli.handle_slash(f"/model {model}"))
                self.assertEqual(aw.MODEL, model)
        finally:
            aw.MODEL, aw.AGENT_ROOT = old_model, old_root

    def test_mode_aliases_and_last(self) -> None:
        cli = AgentCli(verbose=False)
        self.assertFalse(cli.handle_slash("/mode"))
        self.assertFalse(cli.handle_slash("/mode verbose"))
        self.assertEqual(cli.mode, "verbose")
        self.assertTrue(cli.verbose)
        self.assertFalse(cli.handle_slash("/quiet"))
        self.assertEqual(cli.mode, "final")
        self.assertFalse(cli.handle_slash("/compact"))
        self.assertEqual(cli.mode, "compact")
        self.assertFalse(cli.handle_slash("/mode nope"))
        self.assertEqual(cli.mode, "compact")
        self.assertFalse(cli.handle_slash("/last"))
        cli.last_answer = "hello"
        self.assertFalse(cli.handle_slash("/last"))

    def test_history_lists_prior_turns(self) -> None:
        import contextlib
        import io

        cli = AgentCli(verbose=False)
        cli.session.extend([
            {"kind": "user", "content": "Tên tôi là Nam."},
            {"kind": "assistant_final", "content": "Chào Nam."},
            {"kind": "user", "content": "Tôi tên gì?"},
            {"kind": "assistant_final", "content": "Bạn tên Nam."},
        ])
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            self.assertFalse(cli.handle_slash("/history 1"))
        rendered = output.getvalue()
        self.assertIn("User:", rendered)
        self.assertIn("Assistant:", rendered)
        self.assertIn("Tôi tên gì?", rendered)
        self.assertIn("Bạn tên Nam.", rendered)
        self.assertNotIn("Chào Nam.", rendered)
        self.assertFalse(cli.handle_slash("/history nope"))

    def test_chat_and_agent_modes(self) -> None:
        cli = AgentCli(verbose=False, max_tokens=512)
        old_routing = os.environ.get("AGENT_TOOL_ROUTING")
        old_enabled = os.environ.get("AGENT_ENABLE_TOOLS")
        try:
            cli.set_chat_mode()       # Shift+Tab from agent
            self.assertEqual(os.environ.get("AGENT_TOOL_ROUTING"), "never")
            self.assertEqual(os.environ.get("AGENT_ENABLE_TOOLS"), "0")
            self.assertEqual(cli.max_tokens, 256)
            cli.set_agent_mode()      # Shift+Tab from chat
            self.assertEqual(os.environ.get("AGENT_TOOL_ROUTING"), "auto")
            self.assertEqual(os.environ.get("AGENT_ENABLE_TOOLS"), "1")
            self.assertEqual(cli.max_tokens, 512)
        finally:
            for key, value in (("AGENT_TOOL_ROUTING", old_routing), ("AGENT_ENABLE_TOOLS", old_enabled)):
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value

    def test_shift_tab_toggle(self) -> None:
        cli = AgentCli(verbose=False, max_tokens=512)
        old_routing = os.environ.get("AGENT_TOOL_ROUTING")
        old_enabled = os.environ.get("AGENT_ENABLE_TOOLS")
        try:
            os.environ["AGENT_TOOL_ROUTING"] = "auto"
            os.environ["AGENT_ENABLE_TOOLS"] = "1"
            prompt = cli.toggle_agent_mode()
            self.assertEqual(cli.agent_mode(), "chat")
            self.assertIn("[chat]", prompt)
            prompt = cli.toggle_agent_mode()
            self.assertEqual(cli.agent_mode(), "agent")
            self.assertIn("[agent]", prompt)
        finally:
            for key, value in (("AGENT_TOOL_ROUTING", old_routing), ("AGENT_ENABLE_TOOLS", old_enabled)):
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value

    def test_bad_numbers_do_not_change(self) -> None:
        cli = AgentCli(max_steps=3)
        cli.handle_slash("/steps nope")
        self.assertEqual(cli.max_steps, 3)
        cli.handle_slash("/steps 0")
        self.assertEqual(cli.max_steps, 3)


class CliRenderingTests(unittest.TestCase):
    def render_event(self, cli: AgentCli, event: dict[str, object]) -> str:
        import contextlib
        import io

        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            cli.print_event(event)  # type: ignore[arg-type]
        return output.getvalue()

    def test_compact_hides_raw_model_output_and_tool_payload(self) -> None:
        cli = AgentCli(verbose=False, mode="compact")
        self.assertNotIn("RAW_MODEL_SECRET", self.render_event(cli, {
            "kind": "model_output", "output": "RAW_MODEL_SECRET",
        }))
        rendered = self.render_event(cli, {
            "kind": "tool_result",
            "name": "read_file",
            "result": {
                "ok": True, "path": "scenarios.json", "start_line": 1, "end_line": 80,
                "total_lines": 80, "lines_returned": 80, "truncated": False,
                "content": "FILE_CONTENT_SHOULD_NOT_DUMP", "extra": "EXTRA_SHOULD_NOT_DUMP",
            },
        })
        self.assertIn("scenarios.json", rendered)
        self.assertIn("lines 1-80/80", rendered)
        self.assertNotIn("FILE_CONTENT_SHOULD_NOT_DUMP", rendered)
        self.assertNotIn("EXTRA_SHOULD_NOT_DUMP", rendered)

    def test_compact_search_and_failure_summaries_keep_actionable_details(self) -> None:
        cli = AgentCli(verbose=False, mode="compact")
        search = self.render_event(cli, {
            "kind": "tool_result", "name": "search_files",
            "result": {
                "ok": True, "matches": [{"path": "a"}], "files_scanned": 10,
                "files_skipped": 1, "truncated": True, "did_you_mean": ["scenarios.json"],
            },
        })
        self.assertIn("1 matches", search)
        self.assertIn("scenarios.json", search)
        self.assertIn("truncated", search)
        failed = self.render_event(cli, {
            "kind": "tool_result", "name": "read_file",
            "result": {"ok": False, "error": "file not found", "did_you_mean": ["scenarios.json"]},
        })
        self.assertIn("file not found", failed)
        self.assertIn("scenarios.json", failed)

    def test_verbose_streaming_model_output_avoids_duplicate_final(self) -> None:
        cli = AgentCli(verbose=True, mode="verbose")
        self.render_event(cli, {"kind": "model_call", "step": 0})
        rendered = "".join([
            self.render_event(cli, {"kind": "model_output_chunk", "output": '{"action":'}),
            self.render_event(cli, {"kind": "model_output_chunk", "output": '"final"}'}),
            self.render_event(cli, {
                "kind": "model_output", "output": '{"action":"final","answer":"ok"}', "duration_s": 1.0,
            }),
        ])
        self.assertIn("[model output stream]", rendered)
        self.assertIn('{"action":"final"}', rendered)
        self.assertIn("[model output stream complete]", rendered)
        self.assertNotIn('"answer": "ok"', rendered)

    def test_verbose_pretty_model_output_and_final(self) -> None:
        cli = AgentCli(verbose=True, mode="verbose")
        rendered = self.render_event(cli, {
            "kind": "model_output", "output": '{"action":"final","answer":"ok"}', "duration_s": 1.25,
        })
        self.assertIn('"action": "final"', rendered)
        self.assertIn("1.250s", rendered)

    def test_final_mode_only_suppresses_nonessential_events(self) -> None:
        cli = AgentCli(verbose=False, mode="final")
        self.assertNotIn("x", self.render_event(cli, {"kind": "model_output", "output": "x"}))
        self.assertEqual(self.render_event(cli, {"kind": "tool_call", "name": "read_file", "args": {}}).strip(), "")

    def test_render_compact_tool_listing_short(self) -> None:
        compact = _render_compact_tool_listing()
        self.assertIn("list_tools", compact)
        self.assertIn("read_file", compact)
        self.assertIn("search_files", compact)
        self.assertNotIn("Provided: shell", compact)

    def test_compact_thought_marker_keeps_raw_hidden(self) -> None:
        cli = AgentCli(verbose=False, mode="compact")
        rendered = self.render_event(cli, {
            "kind": "model_output",
            "output": '{"action":"final","answer":"SECRET_ANSWER"}',
            "duration_s": 2.5,
        })
        self.assertIn("Thought", rendered)
        self.assertIn("2.5s", rendered)
        self.assertNotIn("SECRET_ANSWER", rendered)

    def test_user_message_echo_is_marked_and_indented(self) -> None:
        import contextlib
        import io

        cli = AgentCli(verbose=False)
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            cli._print_user_message("first line\nsecond line")
        rendered = output.getvalue()
        self.assertTrue("❯" in rendered or ">" in rendered)
        self.assertIn("first line", rendered)
        self.assertTrue("  second line" in rendered)

    def test_clear_scopes(self) -> None:
        import contextlib
        import io

        cli = AgentCli(verbose=False)
        cli.session.append({"kind": "user", "content": "x"})
        cli.last_answer = "old"
        self.assertFalse(cli.handle_slash("/clear screen"))
        self.assertEqual(len(cli.session), 1)
        self.assertFalse(cli.handle_slash("/clear history"))
        self.assertEqual(cli.session, [])
        self.assertEqual(cli.last_answer, "")
        cli.session.append({"kind": "user", "content": "y"})
        self.assertFalse(cli.handle_slash("/clear nope"))
        self.assertEqual(len(cli.session), 1)
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            self.assertFalse(cli.handle_slash("/clear"))
        self.assertEqual(cli.session, [])
        self.assertIn("asm-llm Agent", output.getvalue())
        self.assertIn("[clear]", output.getvalue())

    def test_read_input_propagates_eof_and_interrupt_from_lineedit(self) -> None:
        import sys
        from agent import lineedit

        class FakeStdin:
            def isatty(self) -> bool:
                return True

        cli = AgentCli(verbose=False)
        old_stdin, old_available, old_read_line = sys.stdin, lineedit.available, lineedit.read_line
        sys.stdin = FakeStdin()  # type: ignore[assignment]
        lineedit.available = lambda: True
        try:
            for exc_type in (EOFError, KeyboardInterrupt):
                def raise_exc(*_args: object, _e=exc_type, **_kwargs: object) -> str:
                    raise _e
                lineedit.read_line = raise_exc
                with self.assertRaises(exc_type):
                    cli.read_input()
        finally:
            sys.stdin = old_stdin
            lineedit.available = old_available
            lineedit.read_line = old_read_line

    def test_list_tools_does_not_preempt_mixed_request(self) -> None:
        import json as _json
        import contextlib
        import io

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            (root / "hello.txt").write_text("hello world", encoding="utf-8")
            old_root, old_call = aw.AGENT_ROOT, aw.call_asm_llm
            aw.AGENT_ROOT = root
            calls: list[str] = []

            def mixed_model(_prompt: str, max_tokens: int = 512) -> str:
                calls.append(_prompt)
                if len(calls) == 1:
                    return _json.dumps({"action": "tool", "name": "list_tools", "args": {}})
                if len(calls) == 2:
                    return _json.dumps({"action": "tool", "name": "read_file", "args": {"path": "hello.txt"}})
                return _json.dumps({"action": "final", "answer": "FILE_SAYS_HELLO"})

            aw.call_asm_llm = mixed_model
            try:
                output = io.StringIO()
                with contextlib.redirect_stdout(output):
                    AgentCli(verbose=False, mode="compact").run_turn("list tools then read hello.txt")
            finally:
                aw.AGENT_ROOT = old_root
                aw.call_asm_llm = old_call

        rendered = output.getvalue()
        self.assertIn("FILE_SAYS_HELLO", rendered)
        self.assertNotIn("Current tools (read-only; `/tools` for full schemas)", rendered.split("FILE_SAYS_HELLO")[-1])
        self.assertEqual(len(calls), 3)

    def test_reset_session_drops_context_and_input_cache(self) -> None:
        cli = AgentCli(verbose=False)
        cli.session.append({"kind": "user", "content": "x"})
        cli.last_answer = "old"
        cli._saw_list_tools = True
        cli._input_history.append("old prompt")
        cli.reset_session()
        self.assertEqual(cli.session, [])
        self.assertEqual(cli.last_answer, "")
        self.assertFalse(cli._saw_list_tools)
        self.assertEqual(cli._input_history, [])
        try:
            import readline
        except ImportError:
            return
        try:
            readline.add_history("old prompt")
            cli.reset_session()
            self.assertEqual(readline.get_current_history_length(), 0)
        except Exception:
            # readline may be a stub without history support.
            pass

    def test_run_turn_transcript_has_user_reasoning_and_answer(self) -> None:
        import contextlib
        import io

        calls: list[str] = []

        def fake_model(prompt: str, max_tokens: int = 512) -> str:
            calls.append(prompt)
            if len(calls) == 1:
                return json.dumps({
                    "action": "tool", "name": "read_file", "args": {"path": "hello.txt"},
                })
            return json.dumps({"action": "final", "answer": "TRANSCRIPT_ANSWER"})

        old_root, old_call = aw.AGENT_ROOT, aw.call_asm_llm
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            (root / "hello.txt").write_text("hello world", encoding="utf-8")
            aw.AGENT_ROOT = root
            aw.call_asm_llm = fake_model
            try:
                output = io.StringIO()
                with contextlib.redirect_stdout(output):
                    AgentCli(verbose=False, mode="compact").run_turn("read hello.txt")
            finally:
                aw.AGENT_ROOT = old_root
                aw.call_asm_llm = old_call
        rendered = output.getvalue()
        self.assertTrue("❯" in rendered or ">" in rendered)
        self.assertIn("read hello.txt", rendered)
        self.assertIn("Thought", rendered)
        self.assertIn("read_file", rendered)
        # Per new design: answer starts with ⏺ directly, no "Assistant · Xs" header
        self.assertIn("⏺", rendered)
        self.assertIn("TRANSCRIPT_ANSWER", rendered)

    def test_print_answer_preserves_fenced_code(self) -> None:
        import contextlib
        import io

        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            print_answer("Intro\n\n```json\n{\"a\":1}\n```\n\n- item")
        rendered = output.getvalue()
        self.assertIn("```json", rendered)
        self.assertIn('{"a":1}', rendered)
        self.assertIn("```", rendered)

    def test_run_turn_persists_and_restores_session(self) -> None:
        import json as _json
        import contextlib
        import io

        calls: list[str] = []

        def fake_model(prompt: str, max_tokens: int = 512) -> str:
            calls.append(prompt)
            return _json.dumps({"action": "final", "answer": f"answer to: {len(calls)}"})

        with tempfile.TemporaryDirectory() as tmp:
            memory_path = Path(tmp) / "session.json"
            old_call = aw.call_asm_llm
            aw.call_asm_llm = fake_model
            try:
                cli = AgentCli(verbose=False)
                cli.memory_path = memory_path
                with contextlib.redirect_stdout(io.StringIO()):
                    cli.run_turn("first question")
                    cli.run_turn("second question; remember first?")
                # Second prompt contains first turn because session was kept.
                self.assertIn("first question", calls[1])

                stored = _json.loads(memory_path.read_text(encoding="utf-8"))
                kinds = [event.get("kind") for event in stored]
                self.assertEqual(kinds, ["user", "assistant_final", "user", "assistant_final"])
                self.assertEqual(stored[0]["content"], "first question")

                restored = AgentCli(verbose=False)
                restored.memory_path = memory_path
                restored.load_memory()
                self.assertEqual(len(restored.session), 4)
                self.assertEqual(restored.session[0]["content"], "first question")
            finally:
                aw.call_asm_llm = old_call

    def test_reset_session_removes_disk_memory(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            memory_path = Path(tmp) / "session.json"
            memory_path.write_text("[]", encoding="utf-8")
            cli = AgentCli(verbose=False)
            cli.memory_path = memory_path
            cli.session.append({"kind": "user", "content": "x"})
            cli.reset_session()
            self.assertEqual(cli.session, [])
            self.assertFalse(memory_path.exists())

    def test_print_answer_renders_inline_markdown(self) -> None:
        import contextlib
        import io

        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            print_answer("### Tóm tắt\n- dùng `scenarios.json` và **bold**")
        rendered = output.getvalue()
        self.assertIn("Tóm tắt", rendered)
        self.assertNotIn("###", rendered)
        self.assertNotIn("**", rendered)
        self.assertNotIn("`scenarios.json`", rendered)
        self.assertIn("scenarios.json", rendered)
        bullet = "•" if "•" in rendered else "-"
        self.assertIn(bullet + " dùng", rendered)

    def test_split_table_row_supports_escaped_and_inline_pipes(self) -> None:
        from agent.cli import _split_table_row
        self.assertEqual(_split_table_row("| a\\|b | c |"), ["a|b", "c"])
        self.assertEqual(_split_table_row("| `x|y` | z |"), ["`x|y`", "z"])

    def test_syntax_highlight_basic_tokens_when_color_enabled(self) -> None:
        import agent.cli as cli

        old_color = cli.color_enabled
        cli.color_enabled = lambda: True
        try:
            rendered = cli._syntax_highlight('def f():\n    return "x"  # ok\n    value = 42', "python")
        finally:
            cli.color_enabled = old_color
        self.assertIn("\x1b[", rendered)
        self.assertIn("def", rendered)
        self.assertIn("return", rendered)
        self.assertIn('"x"', rendered)
        self.assertIn("42", rendered)
        self.assertIn("# ok", rendered)

    def test_print_answer_renders_tables(self) -> None:
        import contextlib
        import io

        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            print_answer("| Tool | Args |\n| --- | --- |\n| `read_file` | `path` |\n| list_files | path, recursive |")
        rendered = output.getvalue()
        self.assertIn("Tool", rendered)
        self.assertIn("read_file", rendered)
        self.assertIn("list_files", rendered)
        self.assertIn("path, recursive", rendered)
        self.assertRegex(rendered, r"\|-+\|-+\|")
        self.assertNotIn("```", rendered)
    def test_footer_shows_mode_context_elapsed_root_and_branch(self) -> None:
        import agent.wrapper as aw
        import contextlib
        import io

        cli = AgentCli(verbose=False, mode="compact")
        cli._last_context = {"prompt_tokens_est": 100, "prompt_budget_tokens": 1000, "ctx": 4096}
        old_root = aw.AGENT_ROOT
        aw.AGENT_ROOT = Path.cwd()
        try:
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                cli._footer(1.25)
        finally:
            aw.AGENT_ROOT = old_root
        rendered = output.getvalue()
        self.assertIn("agent", rendered)
        self.assertIn("compact", rendered)
        self.assertIn("ctx~100/1000", rendered)
        self.assertIn("1.2s", rendered)   # print_wrapped wraps; check fragments below if wrapped
        self.assertIn("1.2s", rendered.replace("\n", ""))


class RichPromptDiffTests(unittest.TestCase):
    def test_print_answer_rich_renders_markdown_code_and_tables(self) -> None:
        import contextlib
        import io

        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            c.print_answer_rich(
                "### Summary\n- `scenarios.json` + **bold**\n\n"
                "```json\n{\"a\":1}\n```\n\n"
                "| Tool | Args |\n| --- | --- |\n| `read_file` | `path` |"
            )
        rendered = output.getvalue()
        self.assertIn("Summary", rendered)
        self.assertIn("scenarios.json", rendered)
        self.assertIn('{"a":1}', rendered)
        self.assertIn("read_file", rendered)
        self.assertNotIn("```json", rendered)

    def test_render_diff_marks_insertion_and_deletion(self) -> None:
        rendered = c.render_diff("hello world", "hello brave world")
        self.assertIn("hello", rendered.plain)
        self.assertIn("brave", rendered.plain)
        self.assertTrue(any(span.style == "green" for span in rendered.spans))
        rendered = c.render_diff("hello world", "hello")
        self.assertTrue(any(span.style == "red strike" for span in rendered.spans))

    def test_prompt_toolkit_completion_for_slash_and_safe_files(self) -> None:
        from prompt_toolkit.document import Document

        completer = c._AgentCompleter()
        slash = [item.text for item in completer.get_completions(Document("/bac"), None)]
        self.assertIn("/backend", slash)

        old_candidates = c._safe_file_candidates
        c._safe_file_candidates = lambda: ["README.md", "agent/cli.py", ".env"]
        try:
            file_completions = list(completer.get_completions(Document("read @RE"), None))
            rendered = [item.text for item in file_completions]
            self.assertIn("@README.md", rendered)
        finally:
            c._safe_file_candidates = old_candidates

    def test_prompt_toolkit_shift_tab_binding_and_rendered_prompt(self) -> None:
        cli = AgentCli(verbose=False)
        session = cli._prompt_toolkit_session()

        prompt = c._pt_prompt("agent")
        self.assertTrue(any(text == "[agent]" for _style, text in prompt))
        self.assertIn("❯", "".join(text for _style, text in prompt))

        key_bindings = session.key_bindings
        assert key_bindings is not None
        rendered_keys = [
            str(getattr(binding.keys[0], "value", binding.keys[0]) if binding.keys else "")
            for binding in key_bindings.bindings
        ]
        self.assertIn("s-tab", rendered_keys)

    def test_diff_command_uses_previous_two_answers(self) -> None:
        import contextlib
        import io

        cli = AgentCli(verbose=False)
        cli.session = [
            {"kind": "assistant_final", "content": "hello world"},
            {"kind": "assistant_final", "content": "hello brave world"},
        ]
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            self.assertFalse(cli.handle_slash("/diff"))
        rendered = output.getvalue()
        self.assertIn("brave", rendered)


class CliUiTests(unittest.TestCase):
    def test_prompt_uses_compact_claude_style_arrow_without_brand_prefix(self) -> None:
        rendered = c._prompt("agent")
        self.assertTrue(rendered.startswith(c._marker("user") + "[agent]"))
        self.assertNotIn("asm-llm", rendered)
        self.assertNotIn("[agent]>", rendered)

    def test_banner_header_is_compact_without_full_width_box(self) -> None:
        import contextlib
        import io

        old_columns = os.environ.get("COLUMNS")
        os.environ["COLUMNS"] = "120"
        try:
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                AgentCli(verbose=False, mode="compact").banner()
            rendered = output.getvalue()
            self.assertIn("asm-llm Agent", rendered)
            self.assertNotIn("╭", rendered)
            self.assertNotIn("│", rendered)
            self.assertNotIn("╰", rendered)
            self.assertNotIn("╮", rendered)
        finally:
            if old_columns is None:
                os.environ.pop("COLUMNS", None)
            else:
                os.environ["COLUMNS"] = old_columns

    def test_gpu_banner_shows_backend_server_model_not_asmbin(self) -> None:
        import contextlib
        import io

        cli = AgentCli(verbose=False, mode="compact")
        old = (aw.BACKEND, aw.OPENAI_BASE_URL, aw.OPENAI_MODEL, aw.MODEL)
        aw.BACKEND = "gpu"
        aw.OPENAI_BASE_URL = "http://127.0.0.1:8090/v1"
        aw.OPENAI_MODEL = "server-default"
        try:
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                cli.banner()
            rendered = output.getvalue()
            self.assertIn("backend : gpu", rendered)
            self.assertIn("server  : http://127.0.0.1:8090/v1", rendered)
            self.assertIn("model   : server-default", rendered)
            self.assertNotIn(aw.MODEL.name, rendered)
            self.assertIn("/backend", rendered)
            self.assertIn("output  : compact", rendered)
        finally:
            aw.BACKEND, aw.OPENAI_BASE_URL, aw.OPENAI_MODEL, aw.MODEL = old

    def test_gpu_status_hides_cpu_only_checks(self) -> None:
        import contextlib
        import io

        cli = AgentCli(verbose=False)
        old_backend = aw.BACKEND
        aw.BACKEND = "gpu"
        try:
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                cli.print_status()
            rendered = output.getvalue()
            self.assertIn("backend = gpu", rendered)
            self.assertIn("gpu_url", rendered)
            self.assertNotIn("asm_llm", rendered)
            self.assertNotIn("timeout_est_s", rendered)
            self.assertNotIn("model = /", rendered)
        finally:
            aw.BACKEND = old_backend

    def test_model_command_is_backend_aware(self) -> None:
        import contextlib
        import io

        cli = AgentCli(verbose=False)
        old_backend = aw.BACKEND
        aw.BACKEND = "gpu"
        try:
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                cli.handle_slash("/model")
                cli.handle_slash("/model foo.asmbin")
            rendered = output.getvalue()
            self.assertIn("model is loaded by GPU server", rendered)
            self.assertIn("not an `.asmbin` file.", rendered)
            self.assertIn("GPU server", rendered)
            self.assertIn("`/model PATH` requires backend asm", rendered)
        finally:
            aw.BACKEND = old_backend


class RunTurnTests(unittest.TestCase):
    def test_session_and_tool_events(self) -> None:
        calls: list[str] = []

        def fake_model(prompt: str, max_tokens: int = 512) -> str:
            calls.append(prompt)
            if len(calls) == 1:
                return json.dumps({
                    "action": "tool", "name": "read_file", "args": {"path": "hello.txt"},
                })
            return json.dumps({"action": "final", "answer": "hello world"})

        old_root, old_call = aw.AGENT_ROOT, aw.call_asm_llm
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            (root / "hello.txt").write_text("hello world", encoding="utf-8")
            aw.AGENT_ROOT = root
            aw.call_asm_llm = fake_model
            cli = AgentCli(verbose=False)
            try:
                cli.run_turn("read hello.txt")
                rendered_next = aw.render_prompt("next", cli.session)
            finally:
                aw.AGENT_ROOT = old_root
                aw.call_asm_llm = old_call

        kinds = [event["kind"] for event in cli.session]
        self.assertIn("user", kinds)
        self.assertIn("tool_call", kinds)
        self.assertIn("tool_result", kinds)
        self.assertIn("assistant_final", kinds)
        user = next(event for event in cli.session if event["kind"] == "user")
        self.assertEqual(user["content"], "read hello.txt")
        final = next(event for event in cli.session if event["kind"] == "assistant_final")
        self.assertEqual(final["content"], "hello world")
        self.assertIn("hello world", rendered_next)


if __name__ == "__main__":
    unittest.main(verbosity=2)
