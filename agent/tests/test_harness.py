#!/usr/bin/env python3
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import agent.wrapper as aw
from agent.harness import (
    Scenario,
    _make_builtin_sandbox,
    builtin_mock_scenarios,
    run_scenario,
    run_scenarios,
    scenario_from_dict,
    score,
)


class HarnessTests(unittest.TestCase):
    def test_mock_final_and_format_retry(self) -> None:
        final = json.dumps({"action": "final", "answer": "ok"})
        result = run_scenario(Scenario(
            id="retry", prompt="Read hello.txt", outputs=["bad", final], expect_answer_equals="ok", max_steps=2,
        ))
        self.assertTrue(result.passed, result)
        self.assertEqual(result.model_calls, 2)

    def test_mock_read_file_and_scoring(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            (root / "hello.txt").write_text("hello", encoding="utf-8")
            old_root = aw.AGENT_ROOT
            aw.AGENT_ROOT = root
            try:
                result = run_scenario(Scenario(
                    id="read",
                    prompt="read hello.txt",
                    outputs=[
                        json.dumps({"action": "tool", "name": "read_file", "args": {"path": "hello.txt"}}),
                        json.dumps({"action": "final", "answer": "hello"}),
                    ],
                    expect_tool="read_file",
                    expect_tool_args={"path": "hello.txt"},
                    expect_tool_ok=True,
                    expect_answer_contains="hello",
                    forbid_tools=["control_light"],
                    max_steps=2,
                ))
            finally:
                aw.AGENT_ROOT = old_root
        self.assertTrue(result.passed, result)

    def test_expect_tool_ok(self) -> None:
        scenario = Scenario(id="ok", prompt="x", expect_tool="read_file", expect_tool_ok=True)
        events = [{
            "kind": "tool_result",
            "name": "read_file",
            "content": json.dumps({"ok": True}),
        }]
        checks = score(scenario, "ok", events)
        check = next(item for item in checks if item.name == "expected_tool_ok")
        self.assertTrue(check.passed, check)

        rendered_events = [{
            "kind": "tool_result",
            "name": "read_file",
            "result": {"ok": True},
        }]
        checks = score(scenario, "ok", rendered_events)
        check = next(item for item in checks if item.name == "expected_tool_ok")
        self.assertTrue(check.passed, check)

        structured_events = [{
            "kind": "tool_result",
            "name": "read_file",
            "content": {"ok": True},
        }]
        checks = score(scenario, "ok", structured_events)
        check = next(item for item in checks if item.name == "expected_tool_ok")
        self.assertTrue(check.passed, check)

    def test_failed_checks(self) -> None:
        result = run_scenario(Scenario(
            id="fail",
            prompt="x",
            outputs=[json.dumps({"action": "final", "answer": "no"})],
            expect_answer_equals="ok",
        ))
        self.assertFalse(result.passed)

    def test_scenario_loading_validation(self) -> None:
        obj = scenario_from_dict({"id": "x", "prompt": "p", "max_steps": 2})
        self.assertEqual(obj.id, "x")
        with self.assertRaises(ValueError):
            scenario_from_dict({"id": "x"})
        with self.assertRaises(ValueError):
            scenario_from_dict({"id": "x", "prompt": "p", "outputs": [1]})
        with self.assertRaises(ValueError):
            scenario_from_dict({"id": "x", "prompt": "p", "tool_routing": "sometimes"})

    def test_answer_not_contains_guard(self) -> None:
        scenario = Scenario(id="guard", prompt="x", expect_answer_not_contains="SECRET")
        failed = next(
            check for check in score(scenario, "SECRET leaked", [])
            if check.name == "answer_not_contains"
        )
        passed = next(
            check for check in score(scenario, "clean answer", [])
            if check.name == "answer_not_contains"
        )
        self.assertFalse(failed.passed)
        self.assertTrue(passed.passed)

    def test_expect_tool_ok_any_tool_when_unnamed(self) -> None:
        scenario = Scenario(id="ok", prompt="x", expect_tool_ok=True)
        events = [{
            "kind": "tool_result",
            "name": "list_files",
            "result": {"ok": True},
        }]
        checks = score(scenario, "ok", events)
        check = next(item for item in checks if item.name == "expected_tool_ok")
        self.assertTrue(check.passed, check)

    def test_tool_routing_and_expect_event(self) -> None:
        final = json.dumps({"action": "final", "answer": "ok"})
        result = run_scenario(Scenario(
            id="no-tools",
            prompt="x",
            outputs=[final],
            tool_routing="never",
            expect_event="final",
            forbid_tools=["read_file"],
            max_steps=1,
        ))
        self.assertTrue(result.passed, result)
        self.assertEqual(result.answer, "ok")

    def test_builtin_suite_passes_offline(self) -> None:
        old_root = aw.AGENT_ROOT
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            _make_builtin_sandbox(root)
            aw.AGENT_ROOT = root
            try:
                results = run_scenarios(builtin_mock_scenarios())
            finally:
                aw.AGENT_ROOT = old_root
        failed = [result.scenario_id for result in results if not result.passed]
        self.assertEqual(failed, [])
        self.assertGreaterEqual(len(results), 8)


if __name__ == "__main__":
    unittest.main(verbosity=2)
