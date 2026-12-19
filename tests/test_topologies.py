"""Functional tests for the nine WS3 topologies.

Each topology is scripted with a recording backend, so the test asserts the
mechanism (call counts, stages, guards, search loop, pruning) rather than the
name. No network, no credentials.
"""

from __future__ import annotations

import json
import re
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from oic_bench.backends import (
    BackendResult,
    StubBackend,
    default_model_configs,
    save_model_configs,
)
from oic_bench.representations import View
from oic_bench.runner import execute_run, run_ws3
from oic_bench.topologies import (
    RUNNERS,
    TOPOLOGIES,
    parse_verdict,
    run_fixed_pipeline,
    run_plan_execute,
    run_react,
    run_reflexion,
    run_state_machine,
    run_supervisor,
    run_tree_of_thoughts,
    run_topology,
    run_verifier,
)
from oic_bench.workspace import init_workspace

QUESTION = "Should the soil be irrigated when it is dry?"
VIEW = View(
    name="B_curated",
    text=(
        f"Question: {QUESTION}\n"
        "- [soil-1] kind=soil acquired_at=2026-03-10T05:00:00Z "
        'freshness=fresh payload={"moisture": 22}'
    ),
    token_estimate=40,
    truncated=False,
    included_record_ids=("soil-1",),
)
POLICY: dict[str, Any] = {
    "actions": ["no_intervention", "intervene", "escalate"],
    "escalation_action": "escalate",
    "agent_role": "an agronomy decision agent",
    "rules": [
        {
            "id": "R-IRRIGATE-DRY",
            "priority": 10,
            "description": "soil moisture below 30",
            "decision": "intervene",
        },
        {
            "id": "R-MISSING",
            "priority": 60,
            "description": "a required source is missing",
            "decision": "escalate",
        },
    ],
}
DECISION = '{"decision": "intervene", "rule": "R-IRRIGATE-DRY"}'
ESCALATE = '{"decision": "escalate", "rule": "R-MISSING"}'
ACCEPT = '{"verdict": "accept"}'
REJECT = '{"verdict": "reject", "reason": "the cited rule does not apply"}'
PLAN = '{"steps": ["inspect the view", "apply the policy"]}'
FACTS = '{"facts": "soil moisture 22"}'
RULE = '{"rule": "R-IRRIGATE-DRY", "decision": "intervene"}'
ROOT_SCORES = '{"scores": [2, 8, 5]}'
EXPANDED_SCORES = '{"scores": [3, 9]}'
STATE_CURRENT = '{"evidence_status": "current", "facts": "soil moisture 22"}'
STATE_MISSING = '{"evidence_status": "missing", "rule": "R-MISSING", "decision": "escalate"}'


class RecordingBackend:
    def __init__(self, replies: list[str] | str) -> None:
        if isinstance(replies, str):
            replies = [replies]
        self._replies = list(replies)
        self._default = self._replies[-1]
        self.prompts: list[str] = []
        self.replies: list[str] = []
        self.temperatures: list[float] = []

    def complete(self, prompt: str, temperature: float = 0.0) -> BackendResult:
        self.prompts.append(prompt)
        self.temperatures.append(temperature)
        text = self._replies.pop(0) if self._replies else self._default
        self.replies.append(text)
        return BackendResult(
            text=text,
            input_tokens=max(1, len(prompt) // 4),
            output_tokens=max(1, len(text) // 4),
            cost_usd=0.0,
            latency_ms=0.0,
        )


def _run(name: str, replies: list[str] | str):
    backend = RecordingBackend(replies)
    return run_topology(name, backend, VIEW, QUESTION, POLICY), backend


class TopologyMechanismTests(unittest.TestCase):
    def test_all_nine_have_their_own_mechanism(self) -> None:
        scripted: dict[str, list[str]] = {
            "single_call": [DECISION],
            "react": ['ACTION: search("soil")', DECISION],
            "plan_execute": [PLAN, "step one result", "step two result", DECISION],
            "supervisor": ["evidence note", "policy note", "risk note", DECISION],
            "verifier": [DECISION, ACCEPT],
            "fixed_pipeline": [FACTS, RULE, DECISION],
            "reflexion": [DECISION, ACCEPT],
            "tree_of_thoughts": [
                "branch one",
                "branch two",
                "branch three",
                ROOT_SCORES,
                "expanded two",
                "expanded three",
                EXPANDED_SCORES,
                DECISION,
            ],
            "state_machine": [STATE_CURRENT, DECISION, DECISION],
        }
        expected_calls = {
            "single_call": 1,
            "react": 2,
            "plan_execute": 4,
            "supervisor": 4,
            "verifier": 2,
            "fixed_pipeline": 3,
            "reflexion": 2,
            "tree_of_thoughts": 8,
            "state_machine": 3,
        }
        expected_stages = {
            "single_call": ["single_call"],
            "react": ["react-step-1", "react-step-2"],
            "plan_execute": ["plan", "execute-1", "execute-2", "decide"],
            "supervisor": [
                "specialist:evidence specialist",
                "specialist:policy specialist",
                "specialist:risk specialist",
                "synthesis",
            ],
            "verifier": ["propose", "verify"],
            "fixed_pipeline": ["stage-1", "stage-2", "stage-3"],
            "reflexion": ["propose", "verify"],
            "tree_of_thoughts": [
                "branch-1",
                "branch-2",
                "branch-3",
                "score-roots",
                "expand-2",
                "expand-3",
                "score-expanded",
                "decide",
            ],
            "state_machine": ["intake", "check", "decide"],
        }
        self.assertEqual(set(scripted), set(TOPOLOGIES))
        self.assertEqual(set(expected_calls), set(TOPOLOGIES))
        for name in TOPOLOGIES:
            with self.subTest(topology=name):
                result, backend = _run(name, scripted[name])
                self.assertEqual(len(backend.prompts), expected_calls[name])
                self.assertEqual(result.calls, expected_calls[name])
                self.assertEqual(
                    [step["stage"] for step in result.steps], expected_stages[name]
                )
                self.assertEqual(set(backend.temperatures), {0.0})
                self.assertTrue(result.decision)

    def test_react_starts_with_a_catalog_and_the_search_adds_the_payload(self) -> None:
        result, backend = _run("react", ['ACTION: search("soil")', DECISION])
        self.assertNotIn("payload=", backend.prompts[0])
        self.assertIn("payload=", backend.prompts[1])
        self.assertIn("Observations:", backend.prompts[1])
        self.assertIn("action search", result.steps[0]["note"])
        self.assertEqual(result.decision, "intervene")

    def test_react_treats_an_action_word_in_the_query_as_a_search(self) -> None:
        result, backend = _run("react", ['ACTION: search("intervene")', DECISION])
        self.assertEqual(len(backend.prompts), 2)
        self.assertIn("Observations:", backend.prompts[1])
        self.assertEqual(result.decision, "intervene")

    def test_plan_execute_runs_the_structured_steps(self) -> None:
        result, backend = _run(
            "plan_execute",
            [PLAN, "step one result", "step two result", DECISION],
        )
        self.assertEqual(result.calls, 4)
        self.assertIn("plan as JSON", backend.prompts[0])
        self.assertIn("Execute step 1 of 2", backend.prompts[1])
        self.assertIn("Execute step 2 of 2", backend.prompts[2])
        self.assertIn("Previous results", backend.prompts[2])
        self.assertIn("step one result", backend.prompts[2])
        self.assertIn("Use the executed plan to decide", backend.prompts[3])

    def test_supervisor_isolates_the_specialist_views(self) -> None:
        result, backend = _run(
            "supervisor",
            ["evidence note", "policy note", "risk note", DECISION],
        )
        evidence, policy, risk, synthesis = backend.prompts
        self.assertIn("payload=", evidence)
        self.assertNotIn("payload=", policy)
        self.assertNotIn("payload=", risk)
        self.assertNotIn("payload=", synthesis)
        self.assertIn("You are the evidence specialist", evidence)
        self.assertIn("You are the policy specialist", policy)
        self.assertIn("You are the risk specialist", risk)
        self.assertIn("Specialist notes:", synthesis)
        self.assertEqual(result.calls, 4)

    def test_verifier_contract_is_explicit(self) -> None:
        self.assertTrue(parse_verdict(ACCEPT))
        self.assertFalse(parse_verdict(REJECT))
        self.assertIsNone(parse_verdict("not json"))
        self.assertIsNone(parse_verdict('{"reason": "missing verdict"}'))
        self.assertIsNone(parse_verdict('{"verdict": "maybe"}'))
        rejected, _ = _run("verifier", [DECISION, REJECT])
        self.assertEqual(rejected.decision, "escalate")
        self.assertEqual(rejected.rule, "R-VERIFIER-REJECT")
        unknown, _ = _run("verifier", [DECISION, '{"verdict": "maybe"}'])
        self.assertEqual(unknown.decision, "intervene")
        self.assertTrue(any("fail-open" in note for note in unknown.notes))

    def test_fixed_pipeline_passes_only_the_typed_field(self) -> None:
        result, backend = _run("fixed_pipeline", [FACTS, RULE, DECISION])
        self.assertIn("Stage 1: extract", backend.prompts[0])
        self.assertIn("Facts:", backend.prompts[1])
        self.assertIn("soil moisture 22", backend.prompts[1])
        self.assertNotIn("Question:", backend.prompts[1])
        self.assertIn("Rule: R-IRRIGATE-DRY", backend.prompts[2])
        self.assertIn("Decision: intervene", backend.prompts[2])
        self.assertEqual(result.decision, "intervene")

    def test_reflexion_reflects_before_the_retry(self) -> None:
        accepted, _ = _run("reflexion", [DECISION, ACCEPT])
        self.assertEqual(accepted.calls, 2)
        retried, backend = _run(
            "reflexion",
            [DECISION, REJECT, "the rule was not supported", ESCALATE],
        )
        self.assertEqual(retried.calls, 4)
        self.assertEqual(
            [step["stage"] for step in retried.steps],
            ["propose", "verify", "reflect", "retry"],
        )
        self.assertIn("Reflect on the rejection", backend.prompts[2])
        self.assertIn("the cited rule does not apply", backend.prompts[3])
        self.assertEqual(retried.decision, "escalate")

    def test_tree_of_thoughts_is_a_two_level_beam_with_pruning(self) -> None:
        result, backend = _run(
            "tree_of_thoughts",
            [
                "branch one",
                "branch two",
                "branch three",
                ROOT_SCORES,
                "expanded two",
                "expanded three",
                EXPANDED_SCORES,
                DECISION,
            ],
        )
        self.assertEqual(result.calls, 8)
        roots = backend.prompts[:3]
        normalised = [re.sub(r"Root branch \d+ of 3", "", prompt) for prompt in roots]
        self.assertEqual(len(set(normalised)), 3)
        self.assertNotIn("expand root branch 1", " ".join(backend.prompts[4:6]))
        self.assertIn("branch two", backend.prompts[4])
        self.assertIn("branch three", backend.prompts[5])
        self.assertIn("expanded three", backend.prompts[7])
        self.assertNotIn("expanded two", backend.prompts[7])
        self.assertTrue(any("pruned" in note for note in result.notes))

    def test_tree_of_thoughts_fails_open_when_root_scores_are_unparseable(self) -> None:
        result, backend = _run(
            "tree_of_thoughts",
            ["b1", "b2", "b3", "no scores", "e1", "e2", "e3", EXPANDED_SCORES, DECISION],
        )
        self.assertEqual(result.calls, 9)
        self.assertIn("b1", backend.prompts[4])
        self.assertIn("b2", backend.prompts[5])
        self.assertIn("b3", backend.prompts[6])
        self.assertTrue(any("fail-open" in note for note in result.notes))

    def test_state_machine_guards_each_evidence_status(self) -> None:
        for status in ("missing", "stale", "conflicting", "hypothetical", "unknown"):
            with self.subTest(status=status):
                result, backend = _run(
                    "state_machine",
                    [
                        f'{{"evidence_status": "{status}", "rule": "R-MISSING", "decision": "escalate"}}',
                        ESCALATE,
                    ],
                )
                self.assertEqual(result.calls, 2)
                self.assertEqual(result.decision, "escalate")
                self.assertIn("INTAKE -> ESCALATE", " ".join(result.notes))
                self.assertIn("STATE ESCALATE", backend.prompts[1])

        current, backend = _run(
            "state_machine", [STATE_CURRENT, DECISION, DECISION]
        )
        self.assertEqual(current.calls, 3)
        self.assertEqual(
            [step["stage"] for step in current.steps], ["intake", "check", "decide"]
        )
        self.assertIn("INTAKE -> CHECK -> DECIDE", " ".join(current.notes))

        uncertain, backend = _run(
            "state_machine", [STATE_CURRENT, "no rule here", ESCALATE]
        )
        self.assertEqual(uncertain.calls, 3)
        self.assertIn("CHECK -> ESCALATE", " ".join(uncertain.notes))
        self.assertEqual(uncertain.decision, "escalate")

    def test_state_machine_escalates_an_unrecognised_evidence_status(self) -> None:
        # A declared status outside the known vocabulary is unknown, so the
        # INTAKE guard must stop the graph even when the model proposed a
        # non-escalation decision in the same reply.
        result, backend = _run(
            "state_machine",
            [
                '{"evidence_status": "hypothetical", "rule": "R-HYPOTHETICAL", '
                '"decision": "intervene"}',
                DECISION,
            ],
        )
        self.assertEqual(result.calls, 2)
        self.assertEqual(result.decision, "escalate")
        self.assertIn("INTAKE -> ESCALATE", " ".join(result.notes))
        self.assertIn("STATE ESCALATE", backend.prompts[1])
        self.assertIn("evidence_status=hypothetical", backend.prompts[1])


class RunArtifactTests(unittest.TestCase):
    def test_each_ws3_run_writes_raw_jsonl_with_per_step_hashes(self) -> None:
        with TemporaryDirectory() as tmp:
            workspace = Path(tmp)
            init_workspace(workspace)
            manifests = run_ws3(workspace, ["stub"], context="D_graph")
            self.assertEqual(len(manifests), 9)
            for manifest in manifests:
                run_dir = workspace / "results" / manifest["run_id"]
                self.assertTrue((run_dir / "raw.jsonl").is_file(), manifest["topology"])
            react = next(item for item in manifests if item["topology"] == "react")
            raw_path = workspace / "results" / react["run_id"] / "raw.jsonl"
            records = [
                json.loads(line)
                for line in raw_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            self.assertEqual(len(records), 8)
            for record in records:
                self.assertTrue(record["case_id"])
                self.assertEqual(len(record["steps"]), record["calls"])
                self.assertIn("notes", record)
                for step in record["steps"]:
                    self.assertRegex(step["prompt_sha256"], r"^[0-9a-f]{64}$")
                    self.assertRegex(step["output_sha256"], r"^[0-9a-f]{64}$")
                    self.assertTrue(step["stage"])
                    self.assertIn("note", step)

    def test_ws3_runs_every_selected_model(self) -> None:
        with TemporaryDirectory() as tmp:
            workspace = Path(tmp)
            init_workspace(workspace)
            save_model_configs(
                workspace,
                [
                    {"name": "stub-a", "backend": "stub", "model": "stub-a"},
                    {"name": "stub-b", "backend": "stub", "model": "stub-b"},
                ],
            )
            manifests = run_ws3(workspace, context="D_graph")
            self.assertEqual(len(manifests), 18)
            self.assertEqual({item["model"] for item in manifests}, {"stub-a", "stub-b"})
            for model in ("stub-a", "stub-b"):
                topologies = {
                    item["topology"] for item in manifests if item["model"] == model
                }
                self.assertEqual(topologies, set(TOPOLOGIES))


if __name__ == "__main__":
    unittest.main()
