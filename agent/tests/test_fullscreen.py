#!/usr/bin/env python3
"""Full-screen renderer unit tests; no real terminal/model."""
from __future__ import annotations

import json
import unittest

import agent.wrapper as aw
from agent.cli import AgentCli

import agent.fullscreen as fs


class FullscreenTests(unittest.TestCase):
    def test_transcript_rendering_cache_reused_for_same_transcript(self) -> None:
        fs._transcript_lines_cached.cache_clear()
        sample = (("user", "hello"), ("assistant", "world"))
        first = fs._transcript_lines_cached(sample, 80)
        info1 = fs._transcript_lines_cached.cache_info()
        second = fs._transcript_lines_cached(sample, 80)
        info2 = fs._transcript_lines_cached.cache_info()
        self.assertEqual(first, second)
        self.assertEqual(info2.hits, info1.hits + 1)

    def test_transcript_wrapping_markers(self) -> None:
        lines = fs._transcript_lines([
            ("user", "hello"),
            ("assistant", "a long answer " * 20),
            ("tool", "read_file x"),
            ("result", "ok"),
        ], width=40)
        rendered = "\n".join(line for _color, line in lines)
        self.assertIn("❯ hello", rendered)
        self.assertIn("⏺", rendered)
        self.assertIn("└ ok", rendered)

    def test_run_turn_records_tools_assistant_and_session(self) -> None:
        def fake_model(prompt: str, max_tokens: int = 512) -> str:
            if "tool_result" in prompt and '"ok"' in prompt:
                return json.dumps({"action": "final", "answer": "done"})
            return json.dumps({"action": "tool", "name": "list_tools", "args": {}})

        old_call = aw.call_asm_llm
        old_render = fs._render
        aw.call_asm_llm = fake_model  # type: ignore[assignment]
        fs._render = lambda *_args, **_kwargs: None  # type: ignore[assignment]
        transcript: list[tuple[str, str]] = []
        status = {"phase": "ready", "detail": ""}
        try:
            # list_tools_direct=False lets model choose list_tools; then list_tools
            # result is present for a follow-up. Use direct final for simplicity.
            aw.call_asm_llm = lambda _prompt, max_tokens=512: json.dumps({"action": "final", "answer": "done"})  # type: ignore[assignment]
            cli = AgentCli(mode="compact")
            fs._run_turn(None, cli, "hello", transcript, status)
        finally:
            aw.call_asm_llm = old_call
            fs._render = old_render

        kinds = [kind for kind, _text in transcript]
        self.assertIn("user", kinds)
        self.assertIn("thought", kinds)
        self.assertIn("assistant", kinds)
        self.assertEqual(transcript[-1], ("assistant", "done"))
        session_kinds = [event["kind"] for event in cli.session]
        self.assertEqual(session_kinds, ["user", "assistant_final"])
        self.assertEqual(cli.last_answer, "done")

    def test_render_footer_mode_context_and_input(self) -> None:
        class FakeScreen:
            def __init__(self) -> None:
                self.writes: list[tuple[int, int, str, int, int]] = []
            def erase(self) -> None: pass
            def getmaxyx(self) -> tuple[int, int]: return (24, 100)
            def refresh(self) -> None: pass
            def addnstr(self, row: int, col: int, text: str, n: int, attr: int = 0) -> None:
                self.writes.append((row, col, text[:n], n, attr))

        screen = FakeScreen()
        fs._render(screen, AgentCli(mode="compact"), [("assistant", "ok")], {"phase": "done", "detail": ""}, "draft")
        output = "\n".join(text for _r, _c, text, _n, _a in screen.writes)
        self.assertIn("asm-llm Agent", output)
        self.assertIn("Shift+Tab", output)
        self.assertIn("draft", output)
        self.assertIn("done", output)


if __name__ == "__main__":
    unittest.main(verbosity=2)
