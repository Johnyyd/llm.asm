#!/usr/bin/env python3
"""Streaming output tests; no real asm-llm process."""
from __future__ import annotations

import json
import os
import unittest

import agent.wrapper as aw


class FakeStdout:
    def __init__(self, text: str) -> None:
        self.chars = list(text)
        self.closed = False

    def read(self, _n: int) -> str:
        if not self.chars:
            return ""
        return self.chars.pop(0)

    def close(self) -> None:
        self.closed = True


class FakeStderr:
    def __init__(self) -> None:
        self.closed = False

    def read(self) -> str:
        return ""

    def close(self) -> None:
        self.closed = True


class FakePopen:
    def __init__(self, text: str) -> None:
        self.stdout = FakeStdout(text)
        self.stderr = FakeStderr()
        self.returncode = 0
        self.killed = False

    def wait(self, timeout: float | None = None) -> int:
        return 0

    def poll(self) -> int:
        return self.returncode

    def kill(self) -> None:
        self.killed = True
        self.returncode = -9


class StreamingTests(unittest.TestCase):
    def test_call_asm_llm_stream_forwards_and_returns_chunks(self) -> None:
        old_popen = aw.subprocess.Popen
        proc = FakePopen('{"ok":true}')
        captured_cmd: list[str] = []

        def fake_popen(cmd: list[str], **_kwargs: object) -> FakePopen:
            captured_cmd.extend(cmd)
            return proc

        aw.subprocess.Popen = fake_popen  # type: ignore[assignment]
        chunks: list[str] = []
        try:
            result = aw.call_asm_llm_stream("hello", max_tokens=8, on_chunk=chunks.append)
        finally:
            aw.subprocess.Popen = old_popen

        self.assertEqual(result, '{"ok":true}')
        self.assertEqual("".join(chunks), result)
        self.assertIn("-n", captured_cmd)
        self.assertNotIn("shell", captured_cmd)

    def test_run_agent_emits_model_output_chunks_only_when_streaming(self) -> None:
        final = json.dumps({"action": "final", "answer": "ok"})
        old_call = aw.call_asm_llm
        old_stream = aw.call_asm_llm_stream
        old_mode = os.environ.get("AGENT_TOOL_ROUTING")
        old_enabled = os.environ.get("AGENT_ENABLE_TOOLS")
        os.environ["AGENT_TOOL_ROUTING"] = "never"
        os.environ["AGENT_ENABLE_TOOLS"] = "0"

        def no_stream(_prompt: str, max_tokens: int = 512) -> str:
            return final

        def fake_stream(
            _prompt: str,
            max_tokens: int = 512,
            on_chunk: object | None = None,
        ) -> str:
            if on_chunk is not None:
                callback = on_chunk
                assert callable(callback)
                callback("{")
                callback('"action":"final"}')
            return final

        aw.call_asm_llm = no_stream  # type: ignore[assignment]
        aw.call_asm_llm_stream = fake_stream  # type: ignore[assignment]
        try:
            quiet_events: list[dict[str, object]] = []
            aw.run_agent("x", max_steps=1, on_event=quiet_events.append)
            self.assertFalse(any(event.get("kind") == "model_output_chunk" for event in quiet_events))

            stream_events: list[dict[str, object]] = []
            aw.run_agent("x", max_steps=1, on_event=stream_events.append, stream_output=True)
            chunks = [event for event in stream_events if event.get("kind") == "model_output_chunk"]
            self.assertEqual(len(chunks), 2)
            self.assertEqual(chunks[0]["output"], "{")
        finally:
            aw.call_asm_llm = old_call
            aw.call_asm_llm_stream = old_stream
            if old_mode is None:
                os.environ.pop("AGENT_TOOL_ROUTING", None)
            else:
                os.environ["AGENT_TOOL_ROUTING"] = old_mode
            if old_enabled is None:
                os.environ.pop("AGENT_ENABLE_TOOLS", None)
            else:
                os.environ["AGENT_ENABLE_TOOLS"] = old_enabled


if __name__ == "__main__":
    unittest.main(verbosity=2)
