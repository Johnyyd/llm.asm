#!/usr/bin/env python3
from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

from agent.env_file import load_env_file


class EnvFileTests(unittest.TestCase):
    def test_load_comments_quotes_export_and_existing_environment(self) -> None:
        key = "AGENT_TEST_DOTENV"
        quoted = "AGENT_TEST_DOTENV_QUOTED"
        exported = "AGENT_TEST_DOTENV_EXPORT"
        existing = "AGENT_TEST_DOTENV_EXISTING"
        keys = [key, quoted, exported, existing]
        old = {k: os.environ.get(k) for k in keys}
        for k in keys:
            os.environ.pop(k, None)
        os.environ[existing] = "shell-wins"
        try:
            with tempfile.TemporaryDirectory() as tmp:
                env_path = Path(tmp) / ".env"
                env_path.write_text(
                    "\n".join([
                        "# comment",
                        f"{key}=hello",
                        f'{quoted}="hello world"',
                        f"export {exported}='x'",
                        f"{existing}=file-value",
                        "not an assignment",
                    ]),
                    encoding="utf-8",
                )
                loaded = load_env_file(env_path)
            self.assertEqual(os.environ[key], "hello")
            self.assertEqual(os.environ[quoted], "hello world")
            self.assertEqual(os.environ[exported], "x")
            self.assertEqual(os.environ[existing], "shell-wins")
            self.assertEqual(loaded[key], "hello")
            self.assertEqual(loaded[existing], "file-value")
        finally:
            for k in keys:
                os.environ.pop(k, None)
                if old[k] is not None:
                    os.environ[k] = old[k] or ""

    def test_missing_file_is_ok(self) -> None:
        self.assertEqual(load_env_file(Path("/definitely/missing/.env")), {})

    def test_inline_comments_and_hashes(self) -> None:
        key = "AGENT_TEST_INLINE"
        quoted = "AGENT_TEST_INLINE_QUOTED"
        hash_value = "AGENT_TEST_HASH"
        joined = "AGENT_TEST_JOINED"
        keys = [key, quoted, hash_value, joined]
        old = {k: os.environ.get(k) for k in keys}
        for k in keys:
            os.environ.pop(k, None)
        try:
            with tempfile.TemporaryDirectory() as tmp:
                env_path = Path(tmp) / ".env"
                env_path.write_text(
                    "\n".join([
                        f"{key}=claude       # theme names",
                        f'{quoted}="a # b"  # keep the hash inside quotes',
                        f"{hash_value}=#ff5f87",
                        f"{joined}=foo#bar",
                    ]),
                    encoding="utf-8",
                )
                load_env_file(env_path)
            self.assertEqual(os.environ[key], "claude")
            self.assertEqual(os.environ[quoted], "a # b")
            self.assertEqual(os.environ[hash_value], "#ff5f87")
            self.assertEqual(os.environ[joined], "foo#bar")
        finally:
            for k in keys:
                os.environ.pop(k, None)
                if old[k] is not None:
                    os.environ[k] = old[k] or ""


if __name__ == "__main__":
    unittest.main(verbosity=2)
