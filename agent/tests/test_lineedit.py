#!/usr/bin/env python3
"""Raw line editor tests; no asm-llm model required."""
from __future__ import annotations

import unittest

from agent.lineedit import LineBuffer, visible_len


class LineBufferTests(unittest.TestCase):
    def test_insert_and_movement(self) -> None:
        buf = LineBuffer()
        buf.insert("hello")
        buf.insert(" world")
        self.assertEqual(buf.text, "hello world")
        self.assertEqual(buf.pos, 11)
        buf.left(); buf.left()
        buf.insert("X")
        self.assertEqual(buf.text, "hello worXld")
        buf.home(); self.assertEqual(buf.pos, 0)
        buf.end(); self.assertEqual(buf.pos, len(buf.text))

    def test_backspace_delete(self) -> None:
        buf = LineBuffer(); buf.insert("abc")
        buf.backspace(); self.assertEqual(buf.text, "ab")
        buf.home(); buf.delete(); self.assertEqual(buf.text, "b")
        buf.home(); buf.delete(); self.assertEqual(buf.text, "")
        buf.home(); buf.backspace(); buf.delete()   # no-op at bounds

    def test_clear_word(self) -> None:
        buf = LineBuffer(); buf.insert("hello   world  ")
        buf.delete_word(); self.assertEqual(buf.text, "hello   ")
        buf.clear_before(); self.assertEqual(buf.text, "")
        buf.insert("a b c"); buf.end(); buf.clear_after()
        self.assertEqual(buf.text, "a b c")

    def test_clear_after(self) -> None:
        buf = LineBuffer(); buf.insert("hello world"); buf.pos = 5
        buf.clear_after(); self.assertEqual(buf.text, "hello")

    def test_set(self) -> None:
        buf = LineBuffer(); buf.insert("x"); buf.set("abc")
        self.assertEqual((buf.text, buf.pos), ("abc", 3))

    def test_complete_slash(self) -> None:
        from agent.lineedit import _complete_slash
        buf = LineBuffer(); buf.insert("/cl"); buf.pos = len(buf.text)
        self.assertTrue(_complete_slash(buf, ["/clear", "/compact"]))
        self.assertEqual(buf.text, "/clear ")
        ordinary = LineBuffer(); ordinary.insert("hello /cl")
        self.assertFalse(_complete_slash(ordinary, ["/clear"]))

    def test_complete_at_file(self) -> None:
        from agent.lineedit import _complete_at_file
        buf = LineBuffer(); buf.insert("read @scen"); buf.pos = len(buf.text)
        self.assertTrue(_complete_at_file(buf, ["scenarios.json", "scenario.json", "README.md"]))
        self.assertEqual(buf.text, "read @scenario")   # common prefix
        other = LineBuffer(); other.insert("x @README"); other.pos = len(other.text)
        self.assertTrue(_complete_at_file(other, ["README.md"]))
        self.assertEqual(other.text, "x @README.md ")

    def test_complete_at_file_provider_is_lazy(self) -> None:
        from agent.lineedit import _complete_at_file
        called: list[bool] = []
        def provider() -> list[str]:
            called.append(True); return ["README.md"]
        buf = LineBuffer(); buf.insert("hello"); buf.pos = len(buf.text)
        self.assertFalse(_complete_at_file(buf, provider))
        self.assertEqual(called, [])

    def test_visible_len_strips_ansi(self) -> None:
        self.assertEqual(visible_len("\x1b[1mx\x1b[0m"), 1)
        self.assertEqual(visible_len("plain"), 5)


if __name__ == "__main__":
    unittest.main(verbosity=2)
