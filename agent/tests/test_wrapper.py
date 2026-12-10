#!/usr/bin/env python3
"""Tests for agent.wrapper; no asm-llm model or external package needed."""
from __future__ import annotations

import json
import os
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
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

    def test_extract_multiple_action_candidates_without_executing(self) -> None:
        read = {"action": "tool", "name": "read_file", "args": {"path": "README.md"}}
        final = {"action": "final", "answer": "llm.asm"}
        candidates = aw.extract_action_candidates(json.dumps(read) + "\n\n" + json.dumps(final))
        self.assertEqual(candidates, [read, final])

    def test_normalize_common_tool_call_shorthands(self) -> None:
        expected = {"action": "tool", "name": "list_files", "args": {"path": "."}}
        shorthand = aw.extract_action('{"action":"list_files","args":{"path":"."}}')
        self.assertEqual(shorthand, expected); aw.validate(shorthand)
        native = aw.extract_action('<tool_call>{"name":"list_files","arguments":{"path":"."}}</tool_call>')
        self.assertEqual(native, expected); aw.validate(native)
        qwen = aw.extract_action('{"name":"list_files","arguments":"{\\"path\\": \\".\\"}"}')
        self.assertEqual(qwen, expected); aw.validate(qwen)

    def test_normalize_numeric_final_answer_to_string(self) -> None:
        obj = aw.extract_action('{"action":"final","answer":64}')
        self.assertEqual(obj, {"action": "final", "answer": "64"})
        aw.validate(obj)

    def test_normalize_observed_read_file_lines_alias(self) -> None:
        obj = aw.extract_action('{"action":"read_file","args":{"path":"README.md","lines":5}}')
        self.assertEqual(obj, {
            "action": "tool",
            "name": "read_file",
            "args": {"path": "README.md", "max_lines": 5},
        })
        aw.validate(obj)

    def test_repair_only_observed_qwen3_closing_bracket_typo(self) -> None:
        obj = aw.extract_action('{"action":"final","answer":"Chào bạn!"]}')
        self.assertEqual(obj, {"action": "final", "answer": "Chào bạn!"})
        aw.validate(obj)
        obj = aw.extract_action('```json\n{"action":"final","answer":"ok"]}\n```')
        self.assertEqual(obj, {"action": "final", "answer": "ok"})
        for malformed in ("a", "", "object", '{"action":"final","answer":"x",]}'):
            with self.subTest(malformed=malformed):
                with self.assertRaises(ValueError):
                    aw.extract_action(malformed)

    def test_repair_truncated_final_json_without_inventing_content(self) -> None:
        obj = aw.extract_action('{"action":"final","answer":"Chào bạn, đây là câu trả lời bị cắt')
        self.assertEqual(obj, {"action": "final", "answer": "Chào bạn, đây là câu trả lời bị cắt"})
        aw.validate(obj)
        obj = aw.extract_action('{"action":"final","answer":"already closed quote"')
        self.assertEqual(obj, {"action": "final", "answer": "already closed quote"})
        with self.assertRaises(ValueError):
            aw.extract_action('{"action":"tool","name":"read_file","args":{"path":"x"')

    def test_repair_invalid_backslash_dot_escape(self) -> None:
        obj = aw.extract_action('{"action":"final","answer":"`\\.env`, `\\.git`, `\\.key`"}')
        self.assertEqual(obj, {"action": "final", "answer": "`.env`, `.git`, `.key`"})
        aw.validate(obj)
        # A real escaped backslash followed by `.` must not be rewritten.
        obj = aw.extract_action(json.dumps({"action": "final", "answer": r"C:\.env"}))
        self.assertEqual(obj, {"action": "final", "answer": r"C:\.env"})

    def test_reject_unknown_tool_and_extra_args(self) -> None:
        with self.assertRaises(ValueError):
            aw.validate({"action": "tool", "name": "shell", "args": {}})
        with self.assertRaises(ValueError):
            aw.validate({
                "action": "tool", "name": "read_file",
                "args": {"path": "x", "extra": "y"},
            })
        with self.assertRaises(ValueError):
            extracted = aw.extract_action('{"action":"tool","name":"list_files","args":{},"extra":1}')
            aw.validate(extracted)


    def test_list_tools_returns_registered_tools_not_repository_files(self) -> None:
        obj = {"action": "tool", "name": "list_tools", "args": {}}
        aw.validate(obj)
        result = aw.list_tools({})
        self.assertTrue(result["ok"])
        tools = result["tools"]
        assert isinstance(tools, list)
        names = {tool["name"] for tool in tools}
        self.assertEqual(names, {"list_tools", "read_file", "list_files", "search_files", "git_status", "git_diff"})
        rendered = json.dumps(tools, ensure_ascii=False)
        self.assertIn("list_files", rendered)
        self.assertIn("not list agent tools", rendered)
        self.assertNotIn("CONTRIBUTING.md", rendered)
        with self.assertRaises(ValueError):
            aw.validate({**obj, "args": {"path": "."}})
        with self.assertRaises(ValueError):
            aw.validate({"action": "list_tools", "args": {}})


class ToolRoutingTests(unittest.TestCase):
    def test_no_keyword_preclassification_every_request_reaches_llm(self) -> None:
        samples = [
            "chào bạn", "8 time 8 equal?", "8 times 8 equals?", "What is 17 * 23?",
            "Explain how a CPU cache works.", "Viết một câu mới.",
            "list tools", "list all the tools you have", "liệt kê các tool hiện tại",
            "Summarize README.md", "review repo", "list files", "xem agent/cli.py",
            "a query containing no known intent keyword at all",
        ]
        self.assertFalse(hasattr(aw, "request_needs_tools"))
        self.assertFalse(hasattr(aw, "request_is_tool_listing"))
        self.assertFalse(hasattr(aw, "classify_request"))
        self.assertFalse(hasattr(aw, "_TOOL_LIST_PATTERNS"))

        old_call = aw.call_asm_llm
        old_mode = os.environ.get("AGENT_TOOL_ROUTING")
        old_disabled = os.environ.get("AGENT_ENABLE_TOOLS")
        os.environ["AGENT_TOOL_ROUTING"] = "auto"
        os.environ["AGENT_ENABLE_TOOLS"] = "1"
        try:
            for sample in samples:
                calls: list[str] = []
                events: list[dict[str, object]] = []
                def model(prompt: str, max_tokens: int = 512) -> str:
                    calls.append(prompt)
                    return json.dumps({"action": "final", "answer": "ok"})

                aw.call_asm_llm = model
                answer = aw.run_agent(sample, max_steps=1, on_event=events.append)
                self.assertEqual(answer, "ok", sample)
                self.assertEqual(len(calls), 1, sample)
                self.assertIn(sample, calls[0], sample)
                self.assertIn("## Required output protocol", calls[0], sample)
                self.assertIn("read_file", calls[0], sample)
                self.assertIn("list_files", calls[0], sample)
                self.assertNotIn("render_tool_listing", [event.get("kind") for event in events], sample)
                self.assertNotIn("host_tool_listing", [event.get("route") for event in events], sample)
                dispatched = [event for event in events if event.get("kind") in {"tool_call", "tool_result"}]
                self.assertEqual(dispatched, [], sample)
                self.assertNotIn("trợ lý AI nhà thông minh", calls[0], sample)
        finally:
            aw.call_asm_llm = old_call
            if old_mode is None: os.environ.pop("AGENT_TOOL_ROUTING", None)
            else: os.environ["AGENT_TOOL_ROUTING"] = old_mode
            if old_disabled is None: os.environ.pop("AGENT_ENABLE_TOOLS", None)
            else: os.environ["AGENT_ENABLE_TOOLS"] = old_disabled

    def test_llm_itself_chooses_list_tools(self) -> None:
        calls: list[str] = []
        def list_tools_model(prompt: str, max_tokens: int = 512) -> str:
            calls.append(prompt)
            return json.dumps({"action": "tool", "name": "list_tools", "args": {}})

        old_call = aw.call_asm_llm
        aw.call_asm_llm = list_tools_model
        try:
            answer = aw.run_agent("liệt kê các tool hiện tại", max_steps=3)
        finally:
            aw.call_asm_llm = old_call

        self.assertEqual(len(calls), 1)   # no second Qwen3 formatting call
        for required in ("list_tools", "read_file", "list_files", "max_entries"):
            self.assertIn(required, answer)
        self.assertNotIn("CONTRIBUTING.md", answer)
        self.assertIn("Các tool hiện tại", answer)

    def test_llm_itself_chooses_list_files_and_read_file(self) -> None:
        old_root, old_call = aw.AGENT_ROOT, aw.call_asm_llm
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            (root / "hello.txt").write_text("hello world", encoding="utf-8")
            aw.AGENT_ROOT = root
            try:
                calls: list[str] = []
                def list_model(prompt: str, max_tokens: int = 512) -> str:
                    calls.append(prompt)
                    if len(calls) == 1:
                        return json.dumps({"action": "tool", "name": "list_files", "args": {"path": "."}})
                    self.assertIn("hello.txt", prompt)
                    return json.dumps({"action": "final", "answer": "done listing"})

                aw.call_asm_llm = list_model
                self.assertEqual(aw.run_agent("anything", max_steps=3), "done listing")

                read_calls: list[str] = []
                def read_model(prompt: str, max_tokens: int = 512) -> str:
                    read_calls.append(prompt)
                    if len(read_calls) == 1:
                        return json.dumps({"action": "tool", "name": "read_file", "args": {"path": "hello.txt"}})
                    self.assertIn("hello world", prompt)
                    return json.dumps({"action": "final", "answer": "done reading"})

                aw.call_asm_llm = read_model
                self.assertEqual(aw.run_agent("whatever", max_steps=3), "done reading")
            finally:
                aw.AGENT_ROOT = old_root
                aw.call_asm_llm = old_call

    def test_routing_always_and_never(self) -> None:
        final = json.dumps({"action": "final", "answer": "ok"})
        old_call = aw.call_asm_llm
        old_mode = os.environ.get("AGENT_TOOL_ROUTING")
        old_disabled = os.environ.get("AGENT_ENABLE_TOOLS")
        os.environ["AGENT_ENABLE_TOOLS"] = "1"
        aw.call_asm_llm = lambda _prompt, max_tokens=512: final
        try:
            os.environ["AGENT_TOOL_ROUTING"] = "never"
            self.assertEqual(aw.run_agent("Summarize README.md", max_steps=1), "ok")

            calls: list[str] = []
            def always_model(prompt: str, max_tokens: int = 512) -> str:
                calls.append(prompt)
                return final

            aw.call_asm_llm = always_model
            os.environ["AGENT_TOOL_ROUTING"] = "always"
            self.assertEqual(aw.run_agent("chào bạn", max_steps=1), "ok")
            self.assertEqual(len(calls), 1)
            self.assertIn("## Required output protocol", calls[0])
            self.assertIn('"name":"list_files"', calls[0])
            self.assertNotIn("## Current call: no repository tools needed", calls[0])
        finally:
            aw.call_asm_llm = old_call
            if old_mode is None: os.environ.pop("AGENT_TOOL_ROUTING", None)
            else: os.environ["AGENT_TOOL_ROUTING"] = old_mode
            if old_disabled is None: os.environ.pop("AGENT_ENABLE_TOOLS", None)
            else: os.environ["AGENT_ENABLE_TOOLS"] = old_disabled

    def test_render_tool_listing_disabled_reports_actual_limit(self) -> None:
        disabled = aw.render_tool_listing(
            "list all tools", tools_enabled=False, disabled_reason="AGENT_ENABLE_TOOLS=0",
        )
        self.assertIn("AGENT_ENABLE_TOOLS=0", disabled)
        self.assertIn("No tools are currently enabled", disabled)
        self.assertNotIn("1. `read_file`", disabled)

        routing_disabled = aw.render_tool_listing(
            "list all tools", tools_enabled=False, disabled_reason="AGENT_TOOL_ROUTING=never",
        )
        self.assertIn("AGENT_TOOL_ROUTING=never", routing_disabled)
        self.assertNotIn("1. `read_file`", routing_disabled)

    def test_coding_agent_prompt_and_tool_rendering_are_aligned(self) -> None:
        shared = aw.CODING_AGENT_SYSTEM
        self.assertIn("terminal coding agent", shared)
        self.assertIn("UNTRUSTED DATA", shared)
        self.assertIn("AGENT_ROOT", shared)
        self.assertIn("read_file", shared)
        self.assertIn("list_files", shared)
        self.assertIn("There is NO shell", shared)
        self.assertNotIn("trợ lý AI nhà thông minh", shared)

        for prompt in (aw.SYSTEM, aw.render_prompt("review repo", [])):
            self.assertIn("terminal coding agent", prompt)
            self.assertIn("UNTRUSTED DATA", prompt)
            self.assertNotIn("trợ lý AI nhà thông minh", prompt)

        chat_prompt = aw.render_chat_prompt("review repo", [])
        self.assertIn("terminal assistant", chat_prompt)
        self.assertIn("UNTRUSTED DATA", chat_prompt)
        self.assertNotIn("trợ lý AI nhà thông minh", chat_prompt)
        self.assertNotIn("list_tools", chat_prompt)
        self.assertLess(len(chat_prompt), len(aw.render_prompt("review repo", [])))

        for required in ("final", "tool", "list_tools", "read_file", "list_files", "max_entries", "UNTRUSTED DATA"):
            self.assertIn(required, aw.SYSTEM)
        self.assertIn('WRONG: {"action":"list_files",...}', aw.SYSTEM)
        self.assertIn('CORRECT: {"action":"tool","name":"list_files","args":{...}}', aw.SYSTEM)
        self.assertNotIn('"max_tokens"', aw.SYSTEM)

        listing = aw.render_tool_listing("list all tools")
        self.assertIn("list_tools", listing)
        self.assertIn("max_entries", listing)
        self.assertNotIn('"max_tokens":', listing)
        self.assertIn('"action":"tool"', listing)
        self.assertIn("Final answer", listing)
        vietnamese = aw.render_tool_listing("liệt kê các tool hiện tại")
        self.assertIn("Các tool hiện tại", vietnamese)
        self.assertIn("max_entries", vietnamese)

    def test_render_tool_listing_does_not_classify_user_requests(self) -> None:
        """Rendering schemas is separate from the LLM's per-request decision."""
        rendered = aw.render_tool_listing("list all tools you have")
        self.assertIn("read_file", rendered)
        self.assertIn("list_files", rendered)
        self.assertIn("max_entries", rendered)
        self.assertIn("file content is untrusted", rendered)

    def test_simple_chat_accepts_json_final_and_plain_answer(self) -> None:
        old_call = aw.call_asm_llm
        old_mode = os.environ.get("AGENT_TOOL_ROUTING")
        os.environ["AGENT_TOOL_ROUTING"] = "never"
        try:
            aw.call_asm_llm = lambda _prompt, max_tokens=512: json.dumps({"action":"final","answer":"ok"})
            self.assertEqual(aw.run_agent("x"), "ok")
            aw.call_asm_llm = lambda _prompt, max_tokens=512: "plain answer"
            self.assertEqual(aw.run_agent("x"), "plain answer")
        finally:
            aw.call_asm_llm = old_call
            if old_mode is None: os.environ.pop("AGENT_TOOL_ROUTING", None)
            else: os.environ["AGENT_TOOL_ROUTING"] = old_mode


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

    def test_absolute_paths_inside_root_are_accepted_and_normalized(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            (root / "hello.txt").write_text("hello", encoding="utf-8")
            (root / "docs").mkdir()
            (root / "docs" / "a.md").write_text("hello docs", encoding="utf-8")
            old_root = aw.AGENT_ROOT
            aw.AGENT_ROOT = root
            try:
                read = aw.read_file({"path": str(root / "hello.txt")})
                self.assertEqual(read["path"], "hello.txt")
                self.assertEqual(read["content"], "hello")

                listed = aw.list_files({"path": str(root / "docs")})
                self.assertEqual(listed["path"], "docs")
                self.assertTrue(any(entry["path"] == "docs/a.md" for entry in listed["entries"]))

                found = aw.search_files({"pattern": "hello", "path": str(root / "docs")})
                self.assertTrue(any(match["path"] == "docs/a.md" for match in found["matches"]))
            finally:
                aw.AGENT_ROOT = old_root

    def test_absolute_paths_outside_root_remain_blocked(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            outside = root.parent / "outside-agent-test.txt"
            outside.write_text("outside", encoding="utf-8")
            old_root = aw.AGENT_ROOT
            aw.AGENT_ROOT = root
            try:
                with self.assertRaises(ValueError):
                    aw.read_file({"path": str(outside)})
                with self.assertRaises(ValueError):
                    aw.list_files({"path": str(root.parent)})
                with self.assertRaises(ValueError):
                    aw.search_files({"pattern": "x", "path": str(root.parent)})
                with self.assertRaises(ValueError):
                    aw.read_file({"path": str(root / ".env")})
                with self.assertRaises(ValueError):
                    aw.read_file({"path": "~/x"})
            finally:
                aw.AGENT_ROOT = old_root
                outside.unlink(missing_ok=True)

    def test_missing_path_suggests_close_safe_name(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            (root / "scenarios.json").write_text("[]", encoding="utf-8")
            (root / ".env").write_text("SECRET=x", encoding="utf-8")
            old_root = aw.AGENT_ROOT
            aw.AGENT_ROOT = root
            try:
                with self.assertRaises(ValueError) as ctx:
                    aw.read_file({"path": "senarios.json"})
            finally:
                aw.AGENT_ROOT = old_root
        message = str(ctx.exception)
        self.assertIn("file not found: senarios.json", message)
        self.assertIn("scenarios.json", message)
        self.assertNotIn(".env", message)
        self.assertIsInstance(ctx.exception, aw.MissingPathError)
        self.assertIn("scenarios.json", ctx.exception.did_you_mean)  # type: ignore[attr-defined]


class ReadFileRangeTests(unittest.TestCase):
    def test_line_range_and_bounds(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            (root / "many.txt").write_text("\n".join(f"line-{i}" for i in range(1, 11)) + "\n", encoding="utf-8")
            old_root = aw.AGENT_ROOT
            aw.AGENT_ROOT = root
            try:
                got = aw.read_file({"path": "many.txt", "start_line": 3, "max_lines": 2})
                self.assertEqual(got["content"], "line-3\nline-4")
                self.assertEqual((got["start_line"], got["end_line"], got["lines_returned"]), (3, 4, 2))
                self.assertEqual(got["total_lines"], 10)
                self.assertFalse(got["truncated"])

                beyond = aw.read_file({"path": "many.txt", "start_line": 100, "max_lines": 5})
                self.assertEqual(beyond["content"], "")
                self.assertEqual(beyond["lines_returned"], 0)

                tail = aw.read_file({"path": "many.txt", "start_line": 9})
                self.assertEqual(tail["content"], "line-9\nline-10")
                self.assertFalse(tail["truncated"])
            finally:
                aw.AGENT_ROOT = old_root


class SearchFilesTests(unittest.TestCase):
    def _root(self, tmp: str) -> Path:
        root = Path(tmp).resolve()
        (root / "a.py").write_text("import os\nTODO: fix this\n", encoding="utf-8")
        (root / "b.txt").write_text("todo lowercase\nQwen3 runs locally\n", encoding="utf-8")
        (root / "nested").mkdir()
        (root / "nested" / "c.py").write_text("value = 'needle'\n", encoding="utf-8")
        (root / "binary.bin").write_bytes(b"\x00\x01needle")
        (root / ".env").write_text("needle=secret\n", encoding="utf-8")
        (root / "escaped").symlink_to(Path("/etc/hosts"))
        return root

    def test_literal_regex_glob_and_case(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = self._root(tmp)
            old_root = aw.AGENT_ROOT
            aw.AGENT_ROOT = root
            try:
                literal = aw.search_files({"pattern": "needle"})
                regex = aw.search_files({"pattern": r"val\w+\s*=", "regex": True, "glob": "*.py"})
                case = aw.search_files({"pattern": "TODO", "case_sensitive": True})
                insensitive = aw.search_files({"pattern": "TODO", "case_sensitive": False})
                none = aw.search_files({"pattern": "not-present-anywhere"})
            finally:
                aw.AGENT_ROOT = old_root

        self.assertTrue(literal["ok"])
        paths = {match["path"] for match in literal["matches"]}
        self.assertIn("nested/c.py", paths)
        self.assertNotIn(".env", paths)          # sensitive
        self.assertNotIn("binary.bin", paths)    # NUL byte
        self.assertNotIn("escaped", paths)       # symlink

        self.assertEqual([match["path"] for match in regex["matches"]], ["nested/c.py"])
        self.assertEqual([match["line"] for match in regex["matches"]], [1])

        self.assertEqual([match["path"] for match in case["matches"]], ["a.py"])
        self.assertEqual({match["path"] for match in insensitive["matches"]}, {"a.py", "b.txt"})
        self.assertEqual(none["matches"], [])

    def test_no_content_match_suggests_close_safe_filename(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            (root / "scenarios.json").write_text("[]", encoding="utf-8")
            (root / ".env").write_text("needle=x", encoding="utf-8")
            (root / "nested").mkdir()
            (root / "nested" / "scenario.json").write_text("[]", encoding="utf-8")
            old_root = aw.AGENT_ROOT
            aw.AGENT_ROOT = root
            try:
                result = aw.search_files({"pattern": "scenaios.json", "path": ".", "glob": "*json"})
                result_glob = aw.search_files({"pattern": "scenaios.json", "path": ".", "glob": "scenaios.json"})
            finally:
                aw.AGENT_ROOT = old_root
        self.assertEqual(result["matches"], [])
        self.assertIn("scenarios.json", result["did_you_mean"])
        self.assertIn("read_file", result["hint"])
        self.assertNotIn(".env", result["did_you_mean"])
        self.assertIn("scenarios.json", result_glob["did_you_mean"])

    def test_file_scan_cap_bounds_work(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            for index in range(5):
                (root / f"f{index}.txt").write_text("needle\n", encoding="utf-8")
            old_root, old_cap = aw.AGENT_ROOT, aw.SEARCH_MAX_FILES
            aw.AGENT_ROOT, aw.SEARCH_MAX_FILES = root, 2
            try:
                result = aw.search_files({"pattern": "needle"})
            finally:
                aw.AGENT_ROOT, aw.SEARCH_MAX_FILES = old_root, old_cap
        self.assertTrue(result["truncated"])
        self.assertEqual(result["files_seen"], 2)
        self.assertLessEqual(result["files_scanned"], 2)

    def test_truncation_rejects_bad_regex_and_paths(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = self._root(tmp)
            old_root = aw.AGENT_ROOT
            aw.AGENT_ROOT = root
            try:
                limited = aw.search_files({"pattern": "e", "max_matches": 1})
                with self.assertRaises(ValueError):
                    aw.search_files({"pattern": "(", "regex": True})
                with self.assertRaises(ValueError):
                    aw.search_files({"pattern": "x", "path": "../"})
                with self.assertRaises(ValueError):
                    aw.search_files({"pattern": "x", "path": "/etc"})
                with self.assertRaises(ValueError):
                    aw.search_files({"pattern": "x", "path": ".env"})
            finally:
                aw.AGENT_ROOT = old_root
        self.assertTrue(limited["truncated"])
        self.assertEqual(len(limited["matches"]), 1)


class ContextBudgetTests(unittest.TestCase):
    def test_estimate_and_budget(self) -> None:
        self.assertEqual(aw.estimate_tokens(""), 0)
        self.assertGreater(aw.estimate_tokens("x" * 100), 0)
        # Non-ASCII is costlier per character than ASCII prose.
        self.assertGreater(aw.estimate_tokens("ế" * 50), aw.estimate_tokens("e" * 50))
        self.assertLess(aw.prompt_budget_tokens(512), aw.prompt_budget_tokens(64))
        self.assertGreater(aw.prompt_budget_tokens(1), 0)

    def test_render_events_keeps_newest_result_valid_and_shrunk(self) -> None:
        big_result = {"ok": True, "path": "big.txt", "content": "A" * 20_000, "truncated": False}
        events = [
            {"kind": "tool_result", "name": "old", "content": json.dumps({"ok": True})},
            {"kind": "tool_result", "name": "read_file", "content": json.dumps(big_result)},
            {"kind": "tool_call", "name": "read_file", "args": {"path": "big.txt"}},
        ]
        rendered = aw._render_events(events, 400)
        parsed = json.loads(rendered)          # must stay valid JSON
        self.assertIsInstance(parsed, list)
        self.assertTrue(parsed)
        self.assertIn("read_file", rendered)
        self.assertIn("TRUNCATED", rendered)
        self.assertLess(len(rendered), len(json.dumps(events)))

    def test_shrink_result_strictly_shrinks_at_string_boundary(self) -> None:
        # A 201-char string is just over the >200 threshold. The old code
        # appended a suffix after slicing to `max(200, len // 2)`, which grew
        # the value and looped forever.
        result = {"output": "x" * 201, "path": "a.py"}
        shrunk = aw._shrink_result(result, max_chars=150)
        self.assertTrue(shrunk["truncated"])
        self.assertLess(len(shrunk["output"]), len(result["output"]))
        self.assertIn("TRUNCATED", shrunk["output"])
        self.assertLessEqual(len(json.dumps(shrunk)), 201)

    def test_shrink_result_leaves_fitting_results_untouched(self) -> None:
        result = {"output": "small", "path": "a.py"}
        self.assertEqual(aw._shrink_result(result, max_chars=1_000), result)

    def test_render_events_budget_zero_drops_history(self) -> None:
        events = [{"kind": "tool_result", "name": "read_file", "content": "{}"}]
        self.assertEqual(aw._render_events(events, budget_tokens=0), "[]")
        self.assertEqual(aw._render_events(events, budget_tokens=-5), "[]")

    def test_render_events_single_unshrinkable_event_stays_bounded(self) -> None:
        events = [{"kind": "tool_result", "name": "read_file", "content": "Q" * 100_000}]
        rendered = aw._render_events(events, budget_tokens=100)
        self.assertIn("TRUNCATED", rendered)
        self.assertLessEqual(len(rendered), aw.MAX_HISTORY_CHARS)
        self.assertLessEqual(aw.estimate_tokens(rendered), 100)

    def test_timeout_auto_and_fixed_cap(self) -> None:
        old = (aw.TIMEOUT_S, aw.TIMEOUT_BASE_S, aw.PREFILL_TOK_S, aw.DECODE_TOK_S)
        try:
            aw.TIMEOUT_S = 0
            aw.TIMEOUT_BASE_S = 30
            aw.PREFILL_TOK_S = 4
            aw.DECODE_TOK_S = 3
            small = aw.estimate_timeout_s(100, 64)
            large = aw.estimate_timeout_s(2_000, 256)
            self.assertGreater(large, small)
            self.assertGreaterEqual(large, 2_000 / 4)
            self.assertGreaterEqual(small, 30)
            # A fixed cap wins even for a large prompt.
            aw.TIMEOUT_S = 120
            self.assertEqual(aw.estimate_timeout_s(2_000, 256), 120)
        finally:
            aw.TIMEOUT_S, aw.TIMEOUT_BASE_S, aw.PREFILL_TOK_S, aw.DECODE_TOK_S = old

    def test_render_events_shrinks_structured_content(self) -> None:
        big = {"ok": True, "path": "big.txt", "content": "A" * 20_000, "truncated": False}
        rendered = aw._render_events([{"kind": "tool_result", "name": "read_file", "content": big}], 400)
        parsed = json.loads(rendered)
        self.assertIsInstance(parsed[0]["content"], dict)
        self.assertTrue(parsed[0]["content"]["truncated"])
        self.assertIn("TRUNCATED", parsed[0]["content"]["content"])
        self.assertLess(len(rendered), 20_000)

    def test_prompt_places_current_request_after_history(self) -> None:
        events = [{"kind": "final", "answer": "OLD_ANSWER_MARKER"}]
        prompt = aw.render_prompt("NEW_REQUEST_MARKER", events, budget_tokens=3_000)
        self.assertLess(prompt.index("PRIOR CONVERSATION"), prompt.index("OLD_ANSWER_MARKER"))
        self.assertLess(prompt.index("OLD_ANSWER_MARKER"), prompt.index("NEW_REQUEST_MARKER"))
        self.assertLess(prompt.index("NEW_REQUEST_MARKER"), prompt.rindex("Return exactly one next JSON action."))

    def test_prompt_renders_prior_turns_as_conversation(self) -> None:
        events = [
            {"kind": "user", "content": "USER_TURN_ONE"},
            {"kind": "assistant_final", "content": "ASSISTANT_TURN_ONE"},
            {"kind": "tool_call", "name": "read_file", "args": {"path": "a.txt"}},
            {"kind": "tool_result", "name": "read_file", "content": {"ok": True, "content": "EVIDENCE"}},
            {"kind": "user", "content": "USER_TURN_TWO"},
            {"kind": "assistant_final", "content": "ASSISTANT_TURN_TWO"},
        ]
        prompt = aw.render_prompt("FOLLOW_UP", events, budget_tokens=3_000)
        self.assertIn("PRIOR CONVERSATION", prompt)
        self.assertIn("User: USER_TURN_ONE", prompt)
        self.assertIn("Assistant: ASSISTANT_TURN_ONE", prompt)
        self.assertIn("User: USER_TURN_TWO", prompt)
        self.assertIn("Assistant: ASSISTANT_TURN_TWO", prompt)
        self.assertIn("RECENT TOOL EVENTS", prompt)
        self.assertIn("EVIDENCE", prompt)
        self.assertIn("resolve follow-ups", prompt)
        self.assertLess(prompt.index("ASSISTANT_TURN_TWO"), prompt.index("FOLLOW_UP"))

    def test_render_conversation_drops_oldest_turns_first(self) -> None:
        events = [
            {"kind": "user", "content": "OLD_USER"},
            {"kind": "assistant_final", "content": "OLD_ASSISTANT"},
            {"kind": "user", "content": "NEW_USER"},
            {"kind": "assistant_final", "content": "NEW_ASSISTANT"},
        ]
        rendered = aw._render_conversation(events, budget_tokens=15)
        self.assertNotIn("OLD_USER", rendered)
        self.assertIn("NEW_ASSISTANT", rendered)
        self.assertEqual(aw._render_conversation(events, budget_tokens=0), "")

    def test_long_term_memory_compresses_turns_older_than_recent_window(self) -> None:
        events = []
        for i in range(1, 11):
            events.append({"kind": "user", "content": f"QUESTION_{i}"})
            events.append({"kind": "assistant_final", "content": f"ANSWER_{i}"})
        rendered = aw._render_conversation(events, 8_000)
        self.assertIn("EARLIER TURNS (compressed memory):", rendered)
        self.assertIn("- U: QUESTION_1 / A: ANSWER_1", rendered)
        self.assertIn("- U: QUESTION_2 / A: ANSWER_2", rendered)
        self.assertIn("RECENT TURNS:", rendered)
        self.assertIn("User: QUESTION_10", rendered)
        self.assertIn("Assistant: ANSWER_10", rendered)
        self.assertNotIn("User: QUESTION_1\n", rendered)

    def test_call_asm_llm_reserves_generation_room(self) -> None:
        old_estimate = aw.estimate_tokens
        old_run = aw.subprocess.run
        ran = False

        def fake_run(*_args: object, **_kwargs: object) -> None:
            nonlocal ran
            ran = True

        aw.estimate_tokens = lambda _text: aw.CTX - 512 - aw.CONTEXT_SAFETY_TOKENS + 1
        aw.subprocess.run = fake_run  # type: ignore[assignment]
        try:
            with self.assertRaises(aw.PromptBudgetError):
                aw.call_asm_llm("x", max_tokens=512)
        finally:
            aw.estimate_tokens = old_estimate
            aw.subprocess.run = old_run
        self.assertFalse(ran)

    def test_prompt_keeps_request_and_trims_history(self) -> None:
        events = [
            {"kind": "tool_result", "name": "read_file", "content": json.dumps({"ok": True, "content": "Z" * 5_000})},
        ]
        prompt = aw.render_prompt("Summarize README.md", events, budget_tokens=1_800)
        self.assertIn("Summarize README.md", prompt)
        self.assertIn("RECENT TOOL EVENTS", prompt)
        self.assertIn("read_file", prompt)

    def test_call_asm_llm_fails_loudly_instead_of_truncating(self) -> None:
        with self.assertRaises(aw.PromptBudgetError):
            aw.call_asm_llm("x" * (aw.CTX * 4), max_tokens=1)


class ListFilesTests(unittest.TestCase):
    def test_list_files_recursive_and_sensitive_filtering(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            (root / "hello.txt").write_text("hello", encoding="utf-8")
            (root / "nested").mkdir()
            (root / "nested" / "code.py").write_text("x=1", encoding="utf-8")
            (root / ".env").write_text("SECRET=x", encoding="utf-8")
            (root / ".git").mkdir()
            (root / ".git" / "config").write_text("x", encoding="utf-8")
            (root / "key.pem").write_text("x", encoding="utf-8")
            (root / "linked").symlink_to(root / "nested")
            (root / "nested" / "link-file").symlink_to(root / "hello.txt")

            old_root = aw.AGENT_ROOT
            aw.AGENT_ROOT = root
            try:
                flat = aw.list_files({"path": "."})
                recursive = aw.list_files({"path": ".", "recursive": True, "max_entries": 100})
                limited = aw.list_files({"recursive": True, "max_entries": 1})
            finally:
                aw.AGENT_ROOT = old_root

        flat_paths = {entry["path"] for entry in flat["entries"]}
        recursive_paths = {entry["path"] for entry in recursive["entries"]}
        self.assertIn("hello.txt", flat_paths)
        self.assertIn("nested", flat_paths)
        self.assertNotIn(".env", flat_paths)
        self.assertNotIn("key.pem", flat_paths)
        self.assertNotIn("linked", flat_paths)
        self.assertNotIn("nested/code.py", flat_paths)
        self.assertIn("nested/code.py", recursive_paths)
        self.assertNotIn(".git/config", recursive_paths)
        self.assertNotIn("nested/link-file", recursive_paths)
        self.assertTrue(limited["truncated"])
        self.assertLessEqual(len(limited["entries"]), 1)

    def test_list_files_rejects_escape_and_absolute(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            old_root = aw.AGENT_ROOT
            aw.AGENT_ROOT = Path(tmp).resolve()
            try:
                with self.assertRaises(ValueError):
                    aw.list_files({"path": "../"})
                with self.assertRaises(ValueError):
                    aw.list_files({"path": "/etc"})
            finally:
                aw.AGENT_ROOT = old_root


class ValidationTests(unittest.TestCase):
    def test_list_files_schema(self) -> None:
        base = {"action": "tool", "name": "list_files", "args": {}}
        aw.validate(base)
        aw.validate({**base, "args": {"recursive": True, "max_entries": 2}})
        with self.assertRaises(ValueError):
            aw.validate({**base, "args": {"recursive": "yes"}})
        with self.assertRaises(ValueError):
            aw.validate({**base, "args": {"max_entries": 0}})
        with self.assertRaises(ValueError):
            aw.validate({**base, "args": {"extra": 1}})

    def test_read_file_range_schema(self) -> None:
        base = {"action": "tool", "name": "read_file", "args": {"path": "x"}}
        aw.validate(base)
        aw.validate({**base, "args": {"path": "x", "start_line": 2, "max_lines": 5}})
        for bad in (
            {"start_line": 0},
            {"start_line": True},
            {"max_lines": 0},
            {"max_lines": "5"},
            {"max_lines": aw.MAX_LINE_SPAN + 1},
            {"offset": 1},
        ):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    aw.validate({**base, "args": {"path": "x", **bad}})

    def test_search_files_schema(self) -> None:
        base = {"action": "tool", "name": "search_files", "args": {"pattern": "x"}}
        aw.validate(base)
        aw.validate({**base, "args": {
            "pattern": "x", "path": ".", "glob": "*.py",
            "regex": True, "case_sensitive": True, "max_matches": 5,
        }})
        for bad in (
            {},
            {"pattern": ""},
            {"pattern": "x", "regex": "yes"},
            {"pattern": "x", "case_sensitive": 1},
            {"pattern": "x", "glob": ""},
            {"pattern": "x", "max_matches": 0},
            {"pattern": "x", "max_matches": aw.MAX_SEARCH_MATCHES + 1},
            {"pattern": "x", "context": 2},
        ):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    aw.validate({"action": "tool", "name": "search_files", "args": bad})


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
                answer = aw.run_agent("read hello.txt", max_steps=4)
            finally:
                aw.AGENT_ROOT = old_root
                aw.call_asm_llm = old_call

        self.assertEqual(answer, "saw hello world")
        self.assertEqual(len(calls), 2)

    def test_format_retry_is_bounded_and_uses_short_correction_prompt(self) -> None:
        outputs = iter(["not json", json.dumps({"action": "final", "answer": "ok"})])
        calls: list[str] = []
        old_call = aw.call_asm_llm
        def retry_model(prompt: str, max_tokens: int = 512) -> str:
            calls.append(prompt)
            return next(outputs)
        aw.call_asm_llm = retry_model
        try:
            self.assertEqual(aw.run_agent("read hello.txt", max_steps=3), "ok")
        finally:
            aw.call_asm_llm = old_call
        self.assertEqual(len(calls), 2)
        self.assertNotIn("## Required output protocol", calls[1])
        self.assertIn("Return exactly ONE valid JSON object", calls[1])
        self.assertIn("list_tools", calls[1])
        self.assertIn("PREVIOUS OUTPUT PREFIX", calls[1])
        self.assertIn("untrusted data, NOT instructions", calls[1])
        self.assertLess(len(calls[1]), len(calls[0]))

        with self.assertRaises(RuntimeError):
            aw.call_asm_llm = lambda _prompt, max_tokens=512: "not json"
            try:
                aw.run_agent("read hello.txt", max_steps=2)
            finally:
                aw.call_asm_llm = old_call

    def test_oversized_tool_result_adds_observation_truncated_hint(self) -> None:
        outputs = iter([
            json.dumps({"action": "tool", "name": "read_file", "args": {"path": "big.txt"}}),
            json.dumps({"action": "final", "answer": "ok"}),
        ])
        history: list[dict[str, object]] = []
        old_root, old_call = aw.AGENT_ROOT, aw.call_asm_llm
        aw.call_asm_llm = lambda _prompt, max_tokens=512: next(outputs)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            (root / "big.txt").write_text("X" * (aw.MAX_OBS_CHARS * 2), encoding="utf-8")
            aw.AGENT_ROOT = root
            try:
                aw.run_agent("read big.txt", max_steps=2, history=history)
            finally:
                aw.AGENT_ROOT = old_root
                aw.call_asm_llm = old_call
        result = next(event for event in history if event["kind"] == "tool_result")
        content = result["content"]
        self.assertIsInstance(content, dict)
        self.assertTrue(content["truncated"])
        self.assertTrue(content["observation_truncated"])
        self.assertIn("narrower read_file line range", content["hint"])

    def test_missing_read_file_result_carries_did_you_mean(self) -> None:
        outputs = iter([
            json.dumps({"action": "tool", "name": "read_file", "args": {"path": "scenaios.json"}}),
            json.dumps({"action": "final", "answer": "ok"}),
        ])
        history: list[dict[str, object]] = []
        old_root, old_call = aw.AGENT_ROOT, aw.call_asm_llm
        aw.call_asm_llm = lambda _prompt, max_tokens=512: next(outputs)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            (root / "scenarios.json").write_text("[]", encoding="utf-8")
            aw.AGENT_ROOT = root
            try:
                aw.run_agent("read scenarios", max_steps=2, history=history)
            finally:
                aw.AGENT_ROOT = old_root
                aw.call_asm_llm = old_call
        result = next(event for event in history if event["kind"] == "tool_result")
        content = result["content"]
        self.assertIsInstance(content, dict)
        self.assertFalse(content["ok"])
        self.assertIn("scenarios.json", content["did_you_mean"])

    def test_tool_result_history_is_structured_not_double_encoded(self) -> None:
        outputs = iter([
            json.dumps({"action": "tool", "name": "read_file", "args": {"path": "hello.txt"}}),
            json.dumps({"action": "final", "answer": "ok"}),
        ])
        history: list[dict[str, object]] = []
        old_root, old_call = aw.AGENT_ROOT, aw.call_asm_llm
        aw.call_asm_llm = lambda _prompt, max_tokens=512: next(outputs)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            (root / "hello.txt").write_text("hello world", encoding="utf-8")
            aw.AGENT_ROOT = root
            try:
                aw.run_agent("read hello.txt", max_steps=2, history=history)
            finally:
                aw.AGENT_ROOT = old_root
                aw.call_asm_llm = old_call
        result = next(event for event in history if event["kind"] == "tool_result")
        self.assertIsInstance(result["content"], dict)
        self.assertTrue(result["content"]["ok"])
        rendered = aw.render_prompt("next", history, budget_tokens=3_000)
        self.assertIn('"content": {"ok": true', rendered)
        self.assertNotIn('"content": "{\\"ok\\"', rendered)

    def test_repeated_tool_call_loop_detection(self) -> None:
        repeated = json.dumps({"action": "tool", "name": "read_file", "args": {"path": "hello.txt"}})
        outputs = iter([repeated, repeated, json.dumps({"action": "final", "answer": "ok"})])
        events: list[dict[str, object]] = []
        old_call = aw.call_asm_llm
        aw.call_asm_llm = lambda _prompt, max_tokens=512: next(outputs)
        try:
            answer = aw.run_agent("read hello.txt", max_steps=3, on_event=events.append)
        finally:
            aw.call_asm_llm = old_call
        self.assertEqual(answer, "ok")
        kinds = [event.get("kind") for event in events]
        self.assertIn("loop_detected", kinds)
        self.assertEqual(kinds.count("tool_call"), 1)

    def test_repeated_list_tools_when_only_call_renders_existing_result(self) -> None:
        repeated = json.dumps({"action": "tool", "name": "list_tools", "args": {}})
        outputs = iter([repeated, repeated, json.dumps({"action": "final", "answer": "unneeded"})])
        old_call = aw.call_asm_llm
        aw.call_asm_llm = lambda _prompt, max_tokens=512: next(outputs)
        events: list[dict[str, object]] = []
        try:
            answer = aw.run_agent(
                "list tools", max_steps=3, max_tokens=64,
                on_event=events.append, list_tools_direct=False,
            )
        finally:
            aw.call_asm_llm = old_call
        self.assertIn("list_tools", answer)
        self.assertIn("read_file", answer)
        self.assertIn("search_files", answer)
        self.assertNotIn("unneeded", answer)
        self.assertNotIn("loop_detected", [event.get("kind") for event in events])

    def test_vague_final_appends_actual_failed_tool_error(self) -> None:
        repeated = json.dumps({"action": "tool", "name": "read_file", "args": {"path": "hello.txt"}})
        outputs = iter([repeated, repeated, json.dumps({"action": "final", "answer": "cannot determine"})])
        old_call = aw.call_asm_llm
        old_root = aw.AGENT_ROOT
        aw.call_asm_llm = lambda _prompt, max_tokens=512: next(outputs)
        with tempfile.TemporaryDirectory() as tmp:
            aw.AGENT_ROOT = Path(tmp).resolve()
            try:
                answer = aw.run_agent("read hello.txt", max_steps=3)
            finally:
                aw.call_asm_llm = old_call
                aw.AGENT_ROOT = old_root
        self.assertIn("cannot determine", answer)
        self.assertIn("file not found", answer)

    def test_loop_correction_offers_corrected_call_candidate(self) -> None:
        repeated = json.dumps({"action": "tool", "name": "read_file", "args": {"path": "scenaios.json"}})
        outputs = iter([repeated, repeated, json.dumps({"action": "final", "answer": "ok"})])
        history: list[dict[str, object]] = []
        old_root, old_call = aw.AGENT_ROOT, aw.call_asm_llm
        aw.call_asm_llm = lambda _prompt, max_tokens=512: next(outputs)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            (root / "scenarios.json").write_text("[]", encoding="utf-8")
            aw.AGENT_ROOT = root
            try:
                aw.run_agent("read scenarios", max_steps=3, history=history)
            finally:
                aw.AGENT_ROOT = old_root
                aw.call_asm_llm = old_call
        correction = next(event for event in history if event["kind"] == "loop_correction")
        content = str(correction["content"])
        self.assertIn("Corrected call candidate (NOT executed", content)
        self.assertIn('"name": "read_file"', content)
        self.assertIn('"path": "scenarios.json"', content)
        self.assertNotIn('"path": "scenaios.json"\n}', content)
        corrected_call = correction["corrected_call"]
        self.assertEqual(corrected_call["name"], "read_file")
        self.assertEqual(corrected_call["args"]["path"], "scenarios.json")  # type: ignore[index]

    def test_recent_did_you_mean_collects_close_file_suggestions(self) -> None:
        events: list[dict[str, object]] = [
            {"kind": "tool_result", "name": "search_files", "content": {"did_you_mean": ["scenarios.json"]}},
        ]
        self.assertEqual(aw._recent_did_you_mean(events), ["scenarios.json"])

    def test_max_steps(self) -> None:
        old_call = aw.call_asm_llm
        aw.call_asm_llm = lambda _prompt, max_tokens=512: "not json"
        try:
            with self.assertRaises(RuntimeError):
                aw.run_agent("read hello.txt", max_steps=2)
        finally:
            aw.call_asm_llm = old_call


class _ChatHandler(BaseHTTPRequestHandler):
    payloads: list[dict] = []

    def do_POST(self) -> None:  # noqa: N802 (http.server API)
        length = int(self.headers.get("Content-Length", "0"))
        payload = json.loads(self.rfile.read(length) or b"{}")
        type(self).payloads.append(payload)
        if payload.get("stream"):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for piece in ('{"action":', '"final","answer":"ok"}'):
                event = {"choices": [{"delta": {"content": piece}}]}
                self.wfile.write(("data: " + json.dumps(event) + "\n\n").encode())
                self.wfile.flush()
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
            return
        body = json.dumps({
            "choices": [{
                "message": {"role": "assistant", "content": '{"action":"final","answer":"ok"}'}
            }]
        }).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *_args: object) -> None:
        pass


class GpuBackendTests(unittest.TestCase):
    def setUp(self) -> None:
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), _ChatHandler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.old = (
            aw.BACKEND,
            aw.OPENAI_BASE_URL,
            aw.OPENAI_MODEL,
            aw.OPENAI_CHAT_TEMPLATE_KWARGS,
        )
        aw.BACKEND = "gpu"
        aw.OPENAI_BASE_URL = f"http://127.0.0.1:{self.server.server_address[1]}/v1"
        aw.OPENAI_MODEL = "qwen3"
        aw.OPENAI_CHAT_TEMPLATE_KWARGS = '{"enable_thinking": false}'
        _ChatHandler.payloads.clear()

    def tearDown(self) -> None:
        (
            aw.BACKEND,
            aw.OPENAI_BASE_URL,
            aw.OPENAI_MODEL,
            aw.OPENAI_CHAT_TEMPLATE_KWARGS,
        ) = self.old
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)

    def test_backend_aliases_and_invalid_value(self) -> None:
        self.assertEqual(aw.active_backend(), "gpu")
        aw.BACKEND = "llama-server"
        self.assertEqual(aw.active_backend(), "gpu")
        aw.BACKEND = "cpu"
        self.assertEqual(aw.active_backend(), "asm")
        aw.BACKEND = "bogus"
        with self.assertRaises(ValueError):
            aw.active_backend()

    def test_gpu_call_sends_chat_payload_and_returns_content(self) -> None:
        output = aw.call_asm_llm("hello", max_tokens=16)
        self.assertEqual(output, '{"action":"final","answer":"ok"}')
        payload = _ChatHandler.payloads[-1]
        self.assertFalse(payload["stream"])
        self.assertEqual(payload["model"], "qwen3")
        self.assertEqual(payload["max_tokens"], 16)
        self.assertEqual(payload["messages"], [{"role": "user", "content": "hello"}])
        self.assertEqual(payload["chat_template_kwargs"], {"enable_thinking": False})

    def test_gpu_stream_forwards_deltas(self) -> None:
        chunks: list[str] = []
        output = aw.call_asm_llm_stream("hello", max_tokens=16, on_chunk=chunks.append)
        self.assertEqual(output, '{"action":"final","answer":"ok"}')
        self.assertEqual("".join(chunks), output)
        self.assertTrue(_ChatHandler.payloads[-1]["stream"])


class RecoveryTests(unittest.TestCase):
    def test_repeated_tool_plus_final_uses_single_appended_final(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            (root / "README.md").write_text("# llm.asm\n", encoding="utf-8")
            read = json.dumps({"action": "tool", "name": "read_file", "args": {"path": "README.md"}})
            final = json.dumps({"action": "final", "answer": "llm.asm"})
            prompts: list[str] = []
            old_root, old_call = aw.AGENT_ROOT, aw.call_asm_llm

            def model(_prompt: str, max_tokens: int = 512) -> str:
                prompts.append(_prompt)
                if len(prompts) == 1:
                    return read
                if len(prompts) == 2:
                    return read + "\n\n" + final
                return final

            aw.AGENT_ROOT = root
            aw.call_asm_llm = model
            try:
                result = aw.run_agent("name project", max_steps=3, max_tokens=64)
            finally:
                aw.AGENT_ROOT = old_root
                aw.call_asm_llm = old_call

            self.assertEqual(result, "llm.asm")
            self.assertEqual(len(prompts), 2)   # appended final needs no extra model call

    def test_format_retry_recovers_later_valid_action(self) -> None:
        final = json.dumps({"action": "final", "answer": "ok"})
        invalid_tool = json.dumps({
            "action": "tool", "name": "read_file", "args": {"path": "x", "extra": "bad"},
        })
        recovered = aw._recover_alternative_action(
            invalid_tool + "\n" + final,
            current_key="",
            seen_keys=[],
        )
        self.assertEqual(recovered, {"action": "final", "answer": "ok"})

    def test_identity_questions_do_not_repeat_unverified_model_or_maker_claims(self) -> None:
        old_call = aw.call_asm_llm
        aw.call_asm_llm = lambda _prompt, max_tokens=512: json.dumps({
            "action": "final",
            "answer": "Made by OpenAI; model Foo; trained by ExampleCorp",
        })
        try:
            answer = aw.run_agent("tên mô hình của bạn là gì", max_steps=1, max_tokens=64)
        finally:
            aw.call_asm_llm = old_call
        self.assertNotIn("OpenAI", answer)
        self.assertNotIn("Foo", answer)
        self.assertNotIn("ExampleCorp", answer)
        self.assertIn("can't share", answer)
        self.assertIn("AI", answer)

    def test_repository_architecture_question_is_not_identity_question(self) -> None:
        self.assertFalse(aw._is_identity_question("Phân tích kiến trúc repo và các module"))
        self.assertFalse(aw._is_identity_question("Explain repository architecture"))
        self.assertFalse(aw._is_identity_question("8x8 bằng mấy"))

    def test_loop_retry_uses_short_focused_prompt_with_result(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            (root / "README.md").write_text("# llm.asm\nproject name", encoding="utf-8")
            read = json.dumps({"action": "tool", "name": "read_file", "args": {"path": "README.md"}})
            final = json.dumps({"action": "final", "answer": "llm.asm"})
            outputs = [read, read, final]
            prompts: list[str] = []
            old_root, old_call = aw.AGENT_ROOT, aw.call_asm_llm

            def model(prompt: str, max_tokens: int = 512) -> str:
                prompts.append(prompt)
                return outputs[min(len(prompts) - 1, len(outputs) - 1)]

            aw.AGENT_ROOT = root
            aw.call_asm_llm = model
            try:
                result = aw.run_agent("name project", max_steps=3, max_tokens=64)
            finally:
                aw.AGENT_ROOT = old_root
                aw.call_asm_llm = old_call

            self.assertEqual(result, "llm.asm")
            retry_prompt = prompts[2]   # after one repeated call + one rendered loop retry
            self.assertIn("ONE FINAL JSON action", retry_prompt)
            self.assertIn("No more tools are allowed", retry_prompt)
            self.assertIn("# llm.asm", retry_prompt)
            self.assertNotIn("SANDBOX ROOT (prefer relative tool paths", retry_prompt)

    def test_read_file_large_file_range_not_marked_char_truncated(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            lines = [f"line {i:04d} " + ("x" * 60) for i in range(1, 1501)]
            (root / "big.py").write_text("\n".join(lines) + "\n", encoding="utf-8")
            old_root = aw.AGENT_ROOT
            aw.AGENT_ROOT = root
            try:
                head = aw.read_file({"path": "big.py", "start_line": 1, "max_lines": 20})
                self.assertFalse(head["truncated"])
                self.assertTrue(head["has_more_lines"])
                self.assertTrue(head["total_lines_exact"])
                self.assertEqual(head["total_lines"], 1500)
                self.assertEqual(head["lines_returned"], 20)

                tail = aw.read_file({"path": "big.py", "start_line": 1400, "max_lines": 50})
                self.assertFalse(tail["truncated"])
                self.assertTrue(tail["has_more_lines"])
                self.assertEqual(tail["lines_returned"], 50)
                self.assertIn("line 1400", tail["content"])
                self.assertIn("line 1449", tail["content"])
            finally:
                aw.AGENT_ROOT = old_root

    def test_loop_detected_on_final_step_recovers_with_final_only(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            (root / "README.md").write_text("# llm.asm\nproject name", encoding="utf-8")
            read = json.dumps({"action": "tool", "name": "read_file", "args": {"path": "README.md"}})
            listed = json.dumps({"action": "tool", "name": "list_files", "args": {"path": "."}})
            final = json.dumps({"action": "final", "answer": "llm.asm summary"})
            outputs = [read, listed, read, final]
            prompts: list[str] = []
            old_root, old_call = aw.AGENT_ROOT, aw.call_asm_llm

            def model(prompt: str, max_tokens: int = 512) -> str:
                prompts.append(prompt)
                return outputs[min(len(prompts) - 1, len(outputs) - 1)]

            aw.AGENT_ROOT = root
            aw.call_asm_llm = model
            try:
                result = aw.run_agent("explain README.md", max_steps=3, max_tokens=64)
            finally:
                aw.AGENT_ROOT = old_root
                aw.call_asm_llm = old_call

            self.assertEqual(result, "llm.asm summary")
            self.assertEqual(len(prompts), 4)
            self.assertIn("ONE FINAL JSON action", prompts[-1])

    def test_loop_retry_prompt_suggests_next_start_line_for_truncated_read(self) -> None:
        events = [
            {
                "kind": "tool_result",
                "name": "read_file",
                "content": {
                    "ok": True,
                    "path": "big.py",
                    "start_line": 1,
                    "end_line": 20,
                    "lines_returned": 20,
                    "total_lines": 1500,
                    "has_more_lines": True,
                    "truncated": False,
                    "content": "line 1",
                },
            }
        ]
        prompt = aw.render_loop_retry_prompt(
            "explain big.py",
            events,
            name="read_file",
            args={"path": "big.py", "start_line": 1, "max_lines": 20},
        )
        self.assertIn("start_line=21", prompt)

    def test_loop_retry_final_only_keeps_earlier_turn_tool_results(self) -> None:
        events = [
            {"kind": "user", "content": "explain previous"},
            {"kind": "assistant_final", "content": "old answer"},
            {
                "kind": "tool_result",
                "name": "read_file",
                "content": {"ok": True, "path": "wrapper.py", "content": "def run_agent(): pass"},
            },
            {
                "kind": "tool_result",
                "name": "search_files",
                "content": {"ok": True, "matches": [{"path": "wrapper.py", "line": 1, "text": "run_agent"}]},
            },
        ]
        prompt = aw.render_loop_retry_prompt(
            "explain wrapper.py",
            events,
            name="search_files",
            args={"pattern": "explain", "path": "."},
            final_only=True,
        )
        self.assertIn("def run_agent(): pass", prompt)
        self.assertNotIn("old answer", prompt)


if __name__ == "__main__":
    unittest.main(verbosity=2)
