#!/usr/bin/env python3
"""Local persistent session memory tests."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from agent import memory


class MemoryTests(unittest.TestCase):
    def test_memory_enabled_env(self) -> None:
        self.assertTrue(memory.memory_enabled({}))
        self.assertFalse(memory.memory_enabled({"AGENT_MEMORY": "0"}))
        self.assertFalse(memory.memory_enabled({"AGENT_MEMORY": "false"}))
        self.assertTrue(memory.memory_enabled({"AGENT_MEMORY": "1"}))

    def test_path_per_root_and_custom(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root1 = Path(tmp) / "a"; root1.mkdir()
            root2 = Path(tmp) / "b"; root2.mkdir()
            path1 = memory.session_memory_path(root1, {})
            path2 = memory.session_memory_path(root2, {})
            self.assertNotEqual(path1, path2)
            custom = Path(tmp) / "mem.json"
            self.assertEqual(memory.session_memory_path(root1, {"AGENT_MEMORY_FILE": str(custom)}), custom.resolve())
            self.assertIsNone(memory.session_memory_path(root1, {"AGENT_MEMORY": "0"}))

    def test_save_load_roundtrip_and_bounds(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "memory.json"
            events = [{"kind": "user", "content": f"x{i}"} for i in range(10)]
            memory.save_session(path, events, max_events=4)
            loaded = memory.load_session(path, max_events=4)
            self.assertEqual(len(loaded), 4)
            self.assertEqual(loaded[0]["content"], "x6")
            memory.clear_session(path)
            self.assertEqual(memory.load_session(path), [])

    def test_load_ignores_corrupt_and_non_list(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "m.json"
            path.write_text("not json", encoding="utf-8")
            self.assertEqual(memory.load_session(path), [])
            path.write_text(json.dumps({"x": 1}), encoding="utf-8")
            self.assertEqual(memory.load_session(path), [])
            path.write_text(json.dumps([{"kind": "user"}, 1, None, "x"]), encoding="utf-8")
            self.assertEqual(memory.load_session(path), [{"kind": "user"}])

    def test_clear_missing_is_quiet(self) -> None:
        memory.clear_session(None)
        memory.clear_session(Path(tempfile.gettempdir()) / "definitely-missing-asm-memory.json")


if __name__ == "__main__":
    unittest.main(verbosity=2)
