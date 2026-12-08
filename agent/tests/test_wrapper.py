#!/usr/bin/env python3
"""Tests for agent.wrapper; no asm-llm model or external package needed."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import agent.wrapper as aw


class ActionTests(unittest.TestCase):
    def test_extract_think_and_fence(self) -> None:
        obj = aw.extract_action(
            "<think>reasoning</think>\n```json\n"
            + json.dumps({"action": "final", "answer": "ok"})
            + "\n```"
        )
        self.assertEqual(obj, {"action": "final", "answer": "ok"})

    def test_reject_unknown_tool_and_extra_args(self) -> None:
        with self.assertRaises(ValueError):
            aw.validate({"action": "tool", "name": "shell", "args": {}})
        with self.assertRaises(ValueError):
            aw.validate({
                "action": "tool", "name": "read_file",
                "args": {"path": "x", "extra": "y"},
            })


class ReadFileTests(unittest.TestCase):
    def test_read_file_and_sandbox_and_sensitive(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            (root / "hello.txt").write_text("hello", encoding="utf-8")
            (root / ".env").write_text("SECRET=x", encoding="utf-8")
            outside = root.parent / "outside-agent-test.txt"
            outside.write_text("outside", encoding="utf-8")
            (root / "escape").symlink_to(outside)
            old_root = aw.AGENT_ROOT
            aw.AGENT_ROOT = root
            try:
                got = aw.read_file({"path": "hello.txt"})
                self.assertEqual(got["content"], "hello")
                with self.assertRaises(ValueError):
                    aw.read_file({"path": "../x"})
                with self.assertRaises(ValueError):
                    aw.read_file({"path": "/etc/passwd"})
                with self.assertRaises(ValueError):
                    aw.read_file({"path": ".env"})
                with self.assertRaises(ValueError):
                    aw.read_file({"path": "escape"})
            finally:
                aw.AGENT_ROOT = old_root
                outside.unlink(missing_ok=True)


class AgentLoopTests(unittest.TestCase):
    def test_tool_then_final(self) -> None:
        calls: list[str] = []

        def fake_model(prompt: str, max_tokens: int = 512) -> str:
            calls.append(prompt)
            if len(calls) == 1:
                return json.dumps({
                    "action": "tool", "name": "read_file", "args": {"path": "hello.txt"},
                })
            self.assertIn("hello world", prompt)
            self.assertIn("UNTRUSTED TOOL OUTPUT", prompt)
            return json.dumps({"action": "final", "answer": "saw hello world"})

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            (root / "hello.txt").write_text("hello world", encoding="utf-8")
            old_root, old_call = aw.AGENT_ROOT, aw.call_asm_llm
            aw.AGENT_ROOT = root
            aw.call_asm_llm = fake_model
            try:
                answer = aw.run_agent("read hello", max_steps=4)
            finally:
                aw.AGENT_ROOT = old_root
                aw.call_asm_llm = old_call

        self.assertEqual(answer, "saw hello world")
        self.assertEqual(len(calls), 2)

    def test_format_retry_is_bounded(self) -> None:
        outputs = iter(["not json", json.dumps({"action": "final", "answer": "ok"})])
        old_call = aw.call_asm_llm
        aw.call_asm_llm = lambda _prompt, max_tokens=512: next(outputs)
        try:
            self.assertEqual(aw.run_agent("x", max_steps=3), "ok")
        finally:
            aw.call_asm_llm = old_call

    def test_max_steps(self) -> None:
        old_call = aw.call_asm_llm
        aw.call_asm_llm = lambda _prompt, max_tokens=512: "not json"
        try:
            with self.assertRaises(RuntimeError):
                aw.run_agent("x", max_steps=2)
        finally:
            aw.call_asm_llm = old_call


if __name__ == "__main__":
    unittest.main(verbosity=2)
