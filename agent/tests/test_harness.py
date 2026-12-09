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

    def test_gpu_switches_and_restores_backend(self) -> None:
        final = json.dumps({"action": "final", "answer": "ok"})
        calls: list[str] = []
        original_call = aw.call_asm_llm
        original_backend = aw.BACKEND

        def fake(_prompt: str, max_tokens: int = 512) -> str:
            calls.append(aw.BACKEND)
            return final

        aw.call_asm_llm = fake
        aw.BACKEND = "asm"
        try:
            result = run_scenario(Scenario(id="gpu", prompt="x", max_steps=1), backend="gpu")
            self.assertTrue(result.passed, result)
            self.assertEqual(calls, ["gpu"])
            self.assertEqual(aw.BACKEND, "asm")
            self.assertIs(aw.call_asm_llm, fake)
        finally:
            aw.call_asm_llm = original_call
            aw.BACKEND = original_backend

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

    def test_partial_checks_kept_on_error(self) -> None:
        original_run_agent = aw.run_agent
        original_call = aw.call_asm_llm
        original_backend = aw.BACKEND

        def fail_after_tool_result(
            _user_request: str,
            *,
            max_steps: int = 4,
            max_tokens: int = 512,
            history: list[dict] | None = None,
            on_event: object | None = None,
            **_kwargs: object,
        ) -> str:
            emit = on_event if callable(on_event) else lambda _event: None
            emit({"kind": "tool_call", "name": "read_file", "args": {"path": "README.md"}})
            emit({"kind": "tool_result", "name": "read_file", "result": {"ok": True, "content": "# llm.asm"}})
            raise RuntimeError("stop after partial progress")

        aw.run_agent = fail_after_tool_result  # type: ignore[assignment]
        try:
            result = run_scenario(Scenario(
                id="partial",
                prompt="x",
                expect_tool="read_file",
                expect_tool_args={"path": "README.md"},
                expect_tool_ok=True,
                max_steps=2,
            ), backend="gpu")
        finally:
            aw.run_agent = original_run_agent
            aw.call_asm_llm = original_call
            aw.BACKEND = original_backend

        checks = {check.name: check for check in result.checks}
        self.assertTrue(checks["expected_tool"].passed, checks["expected_tool"].detail)
        self.assertTrue(checks["expected_tool_args"].passed, checks["expected_tool_args"].detail)
        self.assertTrue(checks["expected_tool_ok"].passed, checks["expected_tool_ok"].detail)
        self.assertIn("'ok': True", checks["expected_tool_ok"].detail)
        self.assertFalse(result.passed)
        self.assertIn("stop after partial progress", result.error)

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
