#!/usr/bin/env python3
"""CLI tests; no asm-llm model required."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import agent.wrapper as aw
from agent.cli import AgentCli


class SlashCommandTests(unittest.TestCase):
    def test_commands(self) -> None:
        cli = AgentCli(max_steps=4, max_tokens=512, verbose=True)
        cli.session.append({"kind": "user", "content": "x"})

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

    def test_bad_numbers_do_not_change(self) -> None:
        cli = AgentCli(max_steps=3)
        cli.handle_slash("/steps nope")
        self.assertEqual(cli.max_steps, 3)
        cli.handle_slash("/steps 0")
        self.assertEqual(cli.max_steps, 3)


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
                cli.run_turn("read hello")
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
        self.assertEqual(user["content"], "read hello")
        final = next(event for event in cli.session if event["kind"] == "assistant_final")
        self.assertEqual(final["content"], "hello world")
        self.assertIn("hello world", rendered_next)


if __name__ == "__main__":
    unittest.main(verbosity=2)
