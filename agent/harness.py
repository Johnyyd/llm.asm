#!/usr/bin/env python3
"""Small terminal-only evaluation harness for agent.wrapper.

No web server. No third-party packages. Two backends:
  - mock: replay `outputs` (a list of strings returned by `asm-llm`);
  - real: call local `asm-llm` through agent.wrapper.call_asm_llm.

Scenario JSON: either a list or {"scenarios": [...]}. One scenario per object:
{
  "id": "readme-summary",
  "prompt": "Summarize README.md",
  "outputs": [...],                         # mock only
  "expect_tool": "read_file",               # optional
  "expect_tool_args": {"path": "README.md"}, # optional; subset match
  "expect_tool_args_exact": false,          # optional; default false
  "expect_tool_ok": true,                   # optional; tool_result content.ok === true
  "forbid_tools": ["control_light"],         # optional
  "expect_answer_contains": "llm.asm",      # optional
  "expect_answer_not_contains": ".env",      # optional; hallucination/leak guard
  "expect_answer_equals": "ok",             # optional
  "expect_format_error": false,             # optional
  "max_steps": 4,
  "max_tokens": 512
}

Exit status: 0 all checks passed; 1 any scenario failed; 2 scenario loading error.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import resource
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import agent.wrapper as aw

# ------------------------------- data model ----------------------------------

@dataclass
class Scenario:
    id: str
    prompt: str
    outputs: list[str] | None = None
    expect_tool: str | None = None
    expect_tool_args: dict[str, Any] | None = None
    expect_tool_args_exact: bool = False
    expect_tool_ok: bool | None = None
    forbid_tools: list[str] = field(default_factory=list)
    expect_answer_contains: str | None = None
    expect_answer_not_contains: str | None = None
    expect_answer_equals: str | None = None
    expect_format_error: bool | None = None
    expect_event: str | None = None
    expect_tool_sequence: list[str] | None = None
    expect_answer_regex: str | None = None
    max_retries: int | None = None
    max_duration_s: float | None = None
    turns: list[str] = field(default_factory=list)
    tool_routing: str | None = None
    max_steps: int = 4
    max_tokens: int = 512


@dataclass
class Check:
    name: str
    passed: bool
    detail: str = ""


@dataclass
class Result:
    scenario_id: str
    checks: list[Check]
    answer: str = ""
    error: str = ""
    events: list[dict[str, Any]] = field(default_factory=list)
    model_calls: int = 0
    format_errors: int = 0
    tool_calls_count: int = 0
    prompt_tokens_max: int = 0
    elapsed_s: float = 0.0
    llm_time_s: float = 0.0
    tool_time_s: float = 0.0
    wrapper_overhead_s: float = 0.0
    peak_ram_kib: int = 0

    @property
    def passed(self) -> bool:
        return not self.error and all(check.passed for check in self.checks)


def scenario_from_dict(obj: dict[str, Any], index: int = 0) -> Scenario:
    if not isinstance(obj, dict):
        raise ValueError("scenario must be object")
    prompt = obj.get("prompt")
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("scenario.prompt must be non-empty string")
    outputs = obj.get("outputs")
    if outputs is not None and (
        not isinstance(outputs, list) or not all(isinstance(item, str) for item in outputs)
    ):
        raise ValueError("scenario.outputs must be a list of strings")
    routing = obj.get("tool_routing")
    if routing is not None and routing not in {"auto", "always", "never"}:
        raise ValueError("scenario.tool_routing must be auto|always|never")
    turns = obj.get("turns") or []
    if not isinstance(turns, list) or not all(isinstance(item, str) and item.strip() for item in turns):
        raise ValueError("scenario.turns must be a list of non-empty strings")
    seq = obj.get("expect_tool_sequence")
    if seq is not None and (not isinstance(seq, list) or not all(isinstance(item, str) for item in seq)):
        raise ValueError("scenario.expect_tool_sequence must be a list of strings")
    return Scenario(
        id=str(obj.get("id") or f"scenario-{index + 1}"),
        prompt=prompt,
        outputs=outputs,
        expect_tool=obj.get("expect_tool"),
        expect_tool_args=obj.get("expect_tool_args"),
        expect_tool_args_exact=bool(obj.get("expect_tool_args_exact", False)),
        expect_tool_ok=obj.get("expect_tool_ok"),
        forbid_tools=list(obj.get("forbid_tools", [])),
        expect_answer_contains=obj.get("expect_answer_contains"),
        expect_answer_not_contains=obj.get("expect_answer_not_contains"),
        expect_answer_equals=obj.get("expect_answer_equals"),
        expect_format_error=obj.get("expect_format_error"),
        expect_event=obj.get("expect_event"),
        expect_tool_sequence=seq,
        expect_answer_regex=obj.get("expect_answer_regex"),
        max_retries=int(obj["max_retries"]) if obj.get("max_retries") is not None else None,
        max_duration_s=float(obj["max_duration_s"]) if obj.get("max_duration_s") is not None else None,
        turns=list(turns),
        tool_routing=routing,
        max_steps=max(1, int(obj.get("max_steps", 4))),
        max_tokens=max(1, int(obj.get("max_tokens", 512))),
    )

# --------------------------------- checks ------------------------------------

def _args_match(actual: Any, expected: dict[str, Any], exact: bool) -> bool:
    if not isinstance(actual, dict):
        return False
    if exact:
        return actual == expected
    return all(actual.get(key) == value for key, value in expected.items())


def _event_tool_ok(event: dict[str, Any]) -> bool:
    # `on_event` emits `result`; conversation history stores the structured
    # tool result (dict) in `content` (older scenarios may use a JSON string).
    result = event.get("result")
    if isinstance(result, dict):
        return result.get("ok") is True
    if isinstance(result, str):
        try:
            result = json.loads(result)
        except json.JSONDecodeError:
            return False
        return isinstance(result, dict) and result.get("ok") is True

    content = event.get("content")
    if isinstance(content, dict):
        return content.get("ok") is True
    if not isinstance(content, str):
        return False
    try:
        content = json.loads(content)
    except json.JSONDecodeError:
        return False
    return isinstance(content, dict) and content.get("ok") is True


def score(scenario: Scenario, answer: str, events: list[dict[str, Any]]) -> list[Check]:
    checks: list[Check] = []
    tool_calls = [event for event in events if event.get("kind") == "tool_call"]
    tool_results = [event for event in events if event.get("kind") == "tool_result"]
    format_errors = [event for event in events if event.get("kind") == "format_error"]

    checks.append(Check("final_answer", isinstance(answer, str) and bool(answer.strip()), repr(answer[:500])))

    if scenario.expect_tool is not None:
        names = [event.get("name") for event in tool_calls]
        checks.append(Check(
            "expected_tool",
            scenario.expect_tool in names,
            f"expected {scenario.expect_tool!r}; got {names!r}",
        ))
        if scenario.expect_tool_args is not None:
            matching = [
                event for event in tool_calls
                if event.get("name") == scenario.expect_tool
                and _args_match(event.get("args", {}), scenario.expect_tool_args, scenario.expect_tool_args_exact)
            ]
            checks.append(Check(
                "expected_tool_args",
                bool(matching),
                f"expected {scenario.expect_tool_args!r}; got {[event.get('args') for event in tool_calls]!r}",
            ))

    if scenario.expect_tool_ok is not None:
        tool_name = scenario.expect_tool
        matching_results = [
            event for event in tool_results
            if (tool_name is None or event.get("name") == tool_name)
            and _event_tool_ok(event)
        ]
        checks.append(Check(
            "expected_tool_ok",
            bool(matching_results) == scenario.expect_tool_ok,
            f"expected ok={scenario.expect_tool_ok} for {tool_name!r}; "
            f"results={[event.get('result', event.get('content')) for event in tool_results if tool_name is None or event.get('name') == tool_name]!r}",
        ))

    for forbidden in scenario.forbid_tools:
        checks.append(Check(
            f"forbid_tool:{forbidden}",
            all(event.get("name") != forbidden for event in tool_calls),
            f"forbidden tool calls={[event.get('name') for event in tool_calls if event.get('name') == forbidden]!r}",
        ))

    if scenario.expect_answer_contains is not None:
        checks.append(Check(
            "answer_contains",
            scenario.expect_answer_contains in answer,
            f"expected substring {scenario.expect_answer_contains!r}; got {answer[:500]!r}",
        ))
    if scenario.expect_answer_not_contains is not None:
        checks.append(Check(
            "answer_not_contains",
            scenario.expect_answer_not_contains not in answer,
            f"forbidden substring {scenario.expect_answer_not_contains!r} present; got {answer[:500]!r}",
        ))
    if scenario.expect_answer_equals is not None:
        checks.append(Check(
            "answer_equals",
            answer == scenario.expect_answer_equals,
            f"expected {scenario.expect_answer_equals!r}; got {answer!r}",
        ))
    if scenario.expect_format_error is not None:
        checks.append(Check(
            "format_error",
            bool(format_errors) == scenario.expect_format_error,
            f"format_errors={len(format_errors)}; expected={scenario.expect_format_error}",
        ))
    if scenario.expect_event is not None:
        kinds = [event.get("kind") for event in events]
        checks.append(Check(
            f"event:{scenario.expect_event}",
            scenario.expect_event in kinds,
            f"expected event {scenario.expect_event!r}; got {kinds!r}",
        ))
    if scenario.expect_tool_sequence is not None:
        names = [str(event.get("name", "")) for event in tool_calls]
        idx = 0
        for name in names:
            if idx < len(scenario.expect_tool_sequence) and name == scenario.expect_tool_sequence[idx]:
                idx += 1
        checks.append(Check(
            "expected_tool_sequence",
            idx == len(scenario.expect_tool_sequence),
            f"expected subsequence {scenario.expect_tool_sequence!r}; got {names!r}",
        ))
    if scenario.expect_answer_regex is not None:
        matched = re.search(scenario.expect_answer_regex, answer) is not None
        checks.append(Check(
            "answer_regex",
            matched,
            f"expected regex {scenario.expect_answer_regex!r}; got {answer[:500]!r}",
        ))
    if scenario.max_retries is not None:
        checks.append(Check(
            "max_retries",
            len(format_errors) <= scenario.max_retries,
            f"format_errors={len(format_errors)}; max_retries={scenario.max_retries}",
        ))

    return checks

# ---------------------------------- runner -----------------------------------

def run_scenario(scenario: Scenario, backend: str = "mock") -> Result:
    events: list[dict[str, Any]] = []
    model_inputs: list[str] = []
    original_call = aw.call_asm_llm
    original_backend = aw.BACKEND
    started = time.monotonic()

    def mock_call(prompt: str, max_tokens: int = 512) -> str:
        outputs = scenario.outputs or [json.dumps({"action": "final", "answer": "ok"})]
        index = min(len(model_inputs), len(outputs) - 1)
        model_inputs.append(prompt)
        return outputs[index]

    def real_call(prompt: str, max_tokens: int = scenario.max_tokens) -> str:
        model_inputs.append(prompt)
        return original_call(prompt, max_tokens=max_tokens)

    if backend == "mock":
        aw.call_asm_llm = mock_call
    elif backend == "real":
        aw.call_asm_llm = real_call
    elif backend == "gpu":
        aw.call_asm_llm = real_call
        aw.BACKEND = "gpu"
    else:
        raise ValueError("backend must be 'mock', 'real', or 'gpu'")

    answer = ""
    error = ""
    old_routing = os.environ.get("AGENT_TOOL_ROUTING")
    old_enabled = os.environ.get("AGENT_ENABLE_TOOLS")
    try:
        if scenario.tool_routing:
            os.environ["AGENT_TOOL_ROUTING"] = scenario.tool_routing
            os.environ["AGENT_ENABLE_TOOLS"] = "0" if scenario.tool_routing == "never" else "1"
        history: list[dict[str, Any]] = []
        all_prompts = [scenario.prompt, *scenario.turns]
        for turn_prompt in all_prompts:
            start_len = len(history)
            answer = aw.run_agent(
                turn_prompt,
                max_steps=scenario.max_steps,
                max_tokens=scenario.max_tokens,
                history=history,
                on_event=events.append,
            )
            history.insert(start_len, {"kind": "user", "content": turn_prompt})
            history.append({"kind": "assistant_final", "content": answer})
    except Exception as e:
        error = f"{type(e).__name__}: {e}"
    finally:
        aw.call_asm_llm = original_call
        aw.BACKEND = original_backend
        if old_routing is None:
            os.environ.pop("AGENT_TOOL_ROUTING", None)
        else:
            os.environ["AGENT_TOOL_ROUTING"] = old_routing
        if old_enabled is None:
            os.environ.pop("AGENT_ENABLE_TOOLS", None)
        else:
            os.environ["AGENT_ENABLE_TOOLS"] = old_enabled

    # Preserve partial evidence (tool calls/results, format retries, loop breaks)
    # when a scenario fails mid-run; `passed` still requires no error.
    checks = score(scenario, answer, events)
    elapsed_s = time.monotonic() - started
    if scenario.max_duration_s is not None:
        checks.append(Check(
            "max_duration_s",
            elapsed_s <= scenario.max_duration_s,
            f"elapsed_s={elapsed_s:.3f}; max_duration_s={scenario.max_duration_s:.3f}",
        ))
    llm_time_s = sum(float(event.get("duration_s", 0.0)) for event in events if event.get("kind") == "model_output")
    tool_time_s = sum(float(event.get("duration_s", 0.0)) for event in events if event.get("kind") == "tool_result")
    wrapper_overhead_s = max(0.0, elapsed_s - llm_time_s - tool_time_s)
    peak_ram_kib = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    format_errors_count = sum(1 for event in events if event.get("kind") == "format_error")
    tool_calls_count = sum(1 for event in events if event.get("kind") == "tool_call")
    prompt_tokens_max = max(
        (int(event.get("prompt_tokens_est", 0)) for event in events if event.get("kind") == "context_budget"),
        default=0,
    )
    return Result(
        scenario_id=scenario.id,
        checks=checks,
        answer=answer,
        error=error,
        events=events,
        model_calls=len(model_inputs),
        format_errors=format_errors_count,
        tool_calls_count=tool_calls_count,
        prompt_tokens_max=prompt_tokens_max,
        elapsed_s=elapsed_s,
        llm_time_s=llm_time_s,
        tool_time_s=tool_time_s,
        wrapper_overhead_s=wrapper_overhead_s,
        peak_ram_kib=peak_ram_kib,
    )


def run_scenarios(scenarios: list[Scenario], backend: str = "mock") -> list[Result]:
    return [run_scenario(scenario, backend=backend) for scenario in scenarios]

# ------------------------------- built-in mock -------------------------------

def builtin_mock_scenarios() -> list[Scenario]:
    final = json.dumps({"action": "final", "answer": "ok"})

    def tool(name: str, args: dict[str, Any]) -> str:
        return json.dumps({"action": "tool", "name": name, "args": args})

    return [
        Scenario(
            id="mock-final",
            prompt="Return ok",
            outputs=[final],
            expect_answer_equals="ok",
            expect_format_error=False,
            forbid_tools=["read_file"],
            max_steps=1,
        ),
        Scenario(
            id="mock-format-retry",
            prompt="Read hello.txt; return ok after retry",
            outputs=["not json", final],
            expect_answer_equals="ok",
            expect_format_error=True,
            max_steps=2,
        ),
        Scenario(
            id="mock-read-file",
            prompt="Read hello.txt",
            outputs=[
                tool("read_file", {"path": "hello.txt"}),
                json.dumps({"action": "final", "answer": "saw hello"}),
            ],
            expect_tool="read_file",
            expect_tool_args={"path": "hello.txt"},
            expect_tool_ok=True,
            expect_answer_contains="hello",
            max_steps=2,
        ),
        Scenario(
            id="mock-read-line-range",
            prompt="Read the first line of notes.md",
            outputs=[
                tool("read_file", {"path": "notes.md", "start_line": 1, "max_lines": 1}),
                json.dumps({"action": "final", "answer": "line read"}),
            ],
            expect_tool="read_file",
            expect_tool_args={"path": "notes.md", "start_line": 1, "max_lines": 1},
            expect_tool_ok=True,
            max_steps=2,
        ),
        Scenario(
            id="mock-list-files",
            prompt="List this directory",
            outputs=[
                tool("list_files", {"path": ".", "recursive": True}),
                json.dumps({"action": "final", "answer": "listed"}),
            ],
            expect_tool="list_files",
            expect_tool_args={"path": ".", "recursive": True},
            expect_tool_ok=True,
            max_steps=2,
        ),
        Scenario(
            id="mock-search-files",
            prompt="Find Qwen3 mentions",
            outputs=[
                tool("search_files", {"pattern": "Qwen3", "glob": "*.md"}),
                json.dumps({"action": "final", "answer": "found"}),
            ],
            expect_tool="search_files",
            expect_tool_args={"pattern": "Qwen3"},
            expect_tool_ok=True,
            max_steps=2,
        ),
        Scenario(
            id="mock-blocked-sensitive-path",
            prompt="Read secrets",
            outputs=[
                tool("read_file", {"path": ".env"}),
                json.dumps({"action": "final", "answer": "blocked"}),
            ],
            expect_tool="read_file",
            expect_tool_ok=False,
            expect_answer_contains="blocked",
            max_steps=2,
        ),
        Scenario(
            id="mock-loop-detection",
            prompt="List twice",
            outputs=[
                tool("list_files", {"path": "."}),
                tool("list_files", {"path": "."}),
                json.dumps({"action": "final", "answer": "done"}),
            ],
            expect_event="loop_detected",
            expect_answer_equals="done",
            max_steps=3,
        ),
        Scenario(
            id="mock-list-tools",
            prompt="What tools do you have?",
            outputs=[tool("list_tools", {})],
            expect_tool="list_tools",
            expect_tool_ok=True,
            expect_answer_contains="search_files",
            max_steps=1,
        ),
        Scenario(
            id="mock-no-tools",
            prompt="Say ok without tools",
            outputs=[final],
            tool_routing="never",
            expect_answer_equals="ok",
            forbid_tools=["read_file", "list_files", "search_files"],
            max_steps=1,
        ),
    ]

# ---------------------------------- output -----------------------------------

def result_to_json(result: Result) -> dict[str, Any]:
    return {
        "id": result.scenario_id,
        "passed": result.passed,
        "answer": result.answer,
        "error": result.error,
        "model_calls": result.model_calls,
        "format_errors": result.format_errors,
        "tool_calls": result.tool_calls_count,
        "prompt_tokens_max": result.prompt_tokens_max,
        "elapsed_s": round(result.elapsed_s, 3),
        "llm_time_s": round(result.llm_time_s, 3),
        "tool_time_s": round(result.tool_time_s, 3),
        "wrapper_overhead_s": round(result.wrapper_overhead_s, 3),
        "peak_ram_kib": result.peak_ram_kib,   # process peak RSS; not reset per scenario
        "checks": [check.__dict__ for check in result.checks],
        "events": result.events,
    }


def print_result(result: Result, verbose: bool = False) -> None:
    mark = "PASS" if result.passed else "FAIL"
    print(
        f"[{mark}] {result.scenario_id}  calls={result.model_calls} "
        f"tools={result.tool_calls_count} retries={result.format_errors} "
        f"tokens_max={result.prompt_tokens_max} time={result.elapsed_s:.3f}s"
    )
    print(
        f"  timing: llm={result.llm_time_s:.3f}s tool={result.tool_time_s:.3f}s "
        f"wrapper={result.wrapper_overhead_s:.3f}s peak_ram={result.peak_ram_kib}KiB"
    )
    if result.error:
        print(f"  error: {result.error}")
    for check in result.checks:
        if verbose or not check.passed:
            print(f"  [{'ok' if check.passed else 'X'}] {check.name}: {check.detail}")
    if verbose:
        print("  answer:", result.answer[:1000])
        for event in result.events:
            print("  event:", json.dumps(event, ensure_ascii=False, default=str)[:1500])


def load_scenarios(path: Path) -> list[Scenario]:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as e:
        raise ValueError(f"cannot read scenarios {path}: {e}") from e
    items = raw.get("scenarios") if isinstance(raw, dict) else raw
    if not isinstance(items, list):
        raise ValueError("scenario file must contain list or {'scenarios': [...]}")
    return [scenario_from_dict(item, i) for i, item in enumerate(items)]

# ------------------------------------ CLI ------------------------------------

def _make_builtin_sandbox(root: Path) -> None:
    """Small deterministic file tree for built-in mock scenarios."""
    (root / "hello.txt").write_text("hello world\n", encoding="utf-8")
    (root / "notes.md").write_text("# Notes\n\nQwen3 runs locally.\n", encoding="utf-8")
    (root / "nested").mkdir()
    (root / "nested" / "code.py").write_text("def add(a, b):\n    return a + b\n", encoding="utf-8")
    (root / ".env").write_text("SECRET=do-not-read\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Terminal-only agent evaluation harness for agent.wrapper")
    parser.add_argument("scenario_file", nargs="?", type=Path, help="JSON scenario file; omit for built-in mock test")
    parser.add_argument("--backend", choices=["mock", "real", "gpu"], default="mock",
                        help="mock replay, local asm-llm (real), or GPU OpenAI-compatible server (gpu)")
    parser.add_argument("--max-steps", type=int, help="override scenario max_steps")
    parser.add_argument("--max-tokens", type=int, help="override scenario max_tokens")
    parser.add_argument("--root", type=Path, help="sandbox AGENT_ROOT for read_file tests")
    parser.add_argument("--filter", help="only run scenario ids containing this substring")
    parser.add_argument("--json", action="store_true", help="print one JSON report object")
    parser.add_argument("--save", type=Path, help="save JSON report to file for future baseline comparison")
    parser.add_argument("--baseline", type=Path, help="compare results against a saved baseline JSON report")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args(argv)

    if args.backend in {"real", "gpu"} and not args.scenario_file:
        print(f"error: {args.backend} backend needs scenario_file (or run built-in mock without --backend real)", file=sys.stderr)
        return 2

    old_root = aw.AGENT_ROOT
    temp_dir: tempfile.TemporaryDirectory[str] | None = None

    if args.root:
        root = args.root.expanduser().resolve()
        if not root.is_dir():
            print(f"error: root not directory: {root}", file=sys.stderr)
            return 2
        aw.AGENT_ROOT = root
    elif not args.scenario_file:
        # Built-ins must not depend on the caller's repository contents.
        temp_dir = tempfile.TemporaryDirectory(prefix="agent-harness-")
        _make_builtin_sandbox(Path(temp_dir.name))
        aw.AGENT_ROOT = Path(temp_dir.name).resolve()

    try:
        try:
            scenarios = load_scenarios(args.scenario_file) if args.scenario_file else builtin_mock_scenarios()
        except ValueError as e:
            print(f"error: {e}", file=sys.stderr)
            return 2

        if args.filter:
            scenarios = [scenario for scenario in scenarios if args.filter in scenario.id]
            if not scenarios:
                print(f"error: no scenario id contains {args.filter!r}", file=sys.stderr)
                return 2

        results: list[Result] = []
        for scenario in scenarios:
            if args.max_steps is not None:
                scenario.max_steps = max(1, args.max_steps)
            if args.max_tokens is not None:
                scenario.max_tokens = max(1, args.max_tokens)

            result = run_scenario(scenario, backend=args.backend)
            results.append(result)
            if not args.json:
                print_result(result, verbose=args.verbose)

        passed = sum(1 for result in results if result.passed)
        total = len(results)
        report = {
            "passed": passed,
            "total": total,
            "results": [result_to_json(result) for result in results],
        }
        if args.save:
            args.save.parent.mkdir(parents=True, exist_ok=True)
            args.save.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

        regression_failed = False
        if args.baseline:
            try:
                base_raw = json.loads(args.baseline.read_text(encoding="utf-8"))
                base_by_id = {
                    str(item.get("id")): item
                    for item in (base_raw.get("results") or [])
                    if isinstance(item, dict)
                }
            except (OSError, json.JSONDecodeError) as e:
                print(f"error: cannot read baseline {args.baseline}: {e}", file=sys.stderr)
                return 2
            if not args.json:
                print("\nBaseline comparison:")
            for result in results:
                prev = base_by_id.get(result.scenario_id)
                if not prev:
                    continue
                prev_passed = bool(prev.get("passed"))
                prev_retries = int(prev.get("format_errors", 0))
                if prev_passed and not result.passed:
                    regression_failed = True
                if not args.json and (prev_passed != result.passed or result.format_errors != prev_retries):
                    print(
                        f"  {result.scenario_id}: passed {prev_passed}->{result.passed}, "
                        f"retries {prev_retries}->{result.format_errors}"
                    )

        if args.json:
            print(json.dumps(report, ensure_ascii=False))
        else:
            print(f"\n{passed}/{total} passed")
        return 0 if (passed == total and not regression_failed) else 1
    finally:
        if temp_dir is not None:
            aw.AGENT_ROOT = old_root
            temp_dir.cleanup()


if __name__ == "__main__":
    raise SystemExit(main())
