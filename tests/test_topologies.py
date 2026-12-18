"""Functional tests for the nine WS3 topologies.

Each topology gets a scripted backend that records every prompt and reply, so
the test asserts behaviour (call counts, stage/role instructions, guards,
loops) instead of registry membership. No network, no credentials.
"""

from __future__ import annotations

import hashlib
import json
import re
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from oic_bench.backends import BackendResult, StubBackend, default_model_configs, save_model_configs
from oic_bench.representations import View
from oic_bench.runner import execute_run, run_ws3
from oic_bench.topologies import (
    RUNNERS,
    TOPOLOGIES,
    parse_verdict,
    run_fixed_pipeline,
    run_react,
    run_reflexion,
    run_state_machine,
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


class RecordingBackend:
    """A scripted backend that records prompts, replies and temperature."""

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


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _run(name: str, backend: RecordingBackend):
    return run_topology(name, backend, VIEW, QUESTION, POLICY)


class TopologyInstructionTests(unittest.TestCase):
    """Exact call counts, step stages and stage/role instructions for all nine."""

    # topology -> (expected calls, expected step stages, instruction substrings)
    EXPECTED = {
        "single_call": (
            1,
            ["single_call"],
            [
                "You are an agronomy decision agent.",
                "Decision question: " + QUESTION,
                'Reply with one JSON object: {"decision":',
            ],
        ),
        "react": (
            1,
            ["react-step-1"],
            [
                "You may search the permitted view only.",
                'ACTION: search("terms")',
            ],
        ),
        "plan_execute": (
            2,
            ["plan", "execute"],
            [
                "First write a short plan. Do not decide yet.",
                "Execute this plan and decide:",
            ],
        ),
        "supervisor": (
            4,
            [
                "specialist:evidence specialist",
                "specialist:policy specialist",
                "specialist:risk specialist",
                "synthesis",
            ],
            [
                "You are the evidence specialist.",
                "You are the policy specialist.",
                "You are the risk specialist.",
                "Synthesize the specialist notes and decide.",
            ],
        ),
        "verifier": (
            2,
            ["propose", "verify"],
            [
                "Check the proposed answer against the view and the policy.",
                '{"verdict": "accept"|"reject"}',
            ],
        ),
        "fixed_pipeline": (
            3,
            ["stage-1", "stage-2", "stage-3"],
            [
                "Stage 1: extract every fact from the permitted view.",
                "Stage 2: apply the policy rules to those facts.",
                "Stage 3: choose the final decision and cite one rule.",
            ],
        ),
        "reflexion": (
            2,
            ["propose", "verify"],
            [
                "Verify the proposed decision.",
                '{"verdict": "accept"|"reject"}',
            ],
        ),
        "tree_of_thoughts": (
            5,
            ["branch-1", "branch-2", "branch-3", "score", "synthesis"],
            [
                "Branch 1 of 3",
                "Branch 2 of 3",
                "Branch 3 of 3",
                "Score the three branches",
                "scored highest",
            ],
        ),
        "state_machine": (
            3,
            ["intake", "check", "decide"],
            [
                "STATE INTAKE",
                "evidence_status",
                "STATE CHECK",
                "STATE DECIDE",
            ],
        ),
    }

    SCRIPTED = {
        "single_call": DECISION,
        "react": DECISION,
        "plan_execute": ["a plan", DECISION],
        "supervisor": ["evidence note", "policy note", "risk note", DECISION],
        "verifier": [DECISION, ACCEPT],
        "fixed_pipeline": ["facts", "rules", DECISION],
        "reflexion": [DECISION, ACCEPT],
        "tree_of_thoughts": [
            "branch one",
            "branch two",
            "branch three",
            '{"scores": [5, 9, 3]}',
            DECISION,
        ],
        "state_machine": [
            '{"evidence_status": "current", "facts": "soil moisture 22"}',
            DECISION,
            DECISION,
        ],
    }

    def test_every_topology_is_covered(self) -> None:
        self.assertEqual(set(self.EXPECTED), set(TOPOLOGIES))
        self.assertEqual(set(self.EXPECTED), set(RUNNERS))
        self.assertEqual(len(self.EXPECTED), 9)

    def test_all_nine_topologies_have_their_own_stage_instructions(self) -> None:
        for name, (calls, stages, substrings) in self.EXPECTED.items():
            with self.subTest(topology=name):
                backend = RecordingBackend(self.SCRIPTED[name])
                result = _run(name, backend)
                self.assertEqual(len(backend.prompts), calls, name)
                self.assertEqual(result.calls, calls, name)
                self.assertEqual([step["stage"] for step in result.steps], stages, name)
                joined = "\n".join(backend.prompts)
                for substring in substrings:
                    self.assertIn(substring, joined, f"{name} is missing {substring!r}")
                self.assertEqual(set(backend.temperatures), {0.0}, name)

    def test_steps_hash_the_exact_prompt_and_output(self) -> None:
        for name, (calls, _, _) in self.EXPECTED.items():
            with self.subTest(topology=name):
                backend = RecordingBackend(self.SCRIPTED[name])
                result = _run(name, backend)
                self.assertEqual(len(result.steps), calls, name)
                for index, (step, prompt, reply) in enumerate(
                    zip(result.steps, backend.prompts, backend.replies)
                ):
                    self.assertEqual(step["index"], index, name)
                    self.assertEqual(step["prompt_sha256"], _sha256(prompt), name)
                    self.assertEqual(step["output_sha256"], _sha256(reply), name)
                    self.assertGreater(step["prompt_chars"], 0, name)
                    self.assertGreater(step["output_chars"], 0, name)
                    self.assertIn("note", step, name)


class ReactLoopTests(unittest.TestCase):
    def test_action_then_observation_then_decision(self) -> None:
        backend = RecordingBackend(['ACTION: search("moisture")', DECISION])
        result = run_react(backend, VIEW, QUESTION, POLICY)
        self.assertEqual(result.calls, 2)
        self.assertEqual(len(backend.prompts), 2)
        self.assertNotIn("Observations:", backend.prompts[0])
        self.assertIn("Observations:", backend.prompts[1])
        self.assertIn('payload={"moisture": 22}', backend.prompts[1])
        self.assertIn("action search", result.steps[0]["note"])
        self.assertEqual(result.decision, "intervene")
        self.assertEqual(result.rule, "R-IRRIGATE-DRY")

    def test_unparseable_and_no_action_fails_closed(self) -> None:
        backend = RecordingBackend("I cannot answer that.")
        result = run_react(backend, VIEW, QUESTION, POLICY)
        self.assertEqual(result.calls, 1)
        self.assertEqual(result.decision, "escalate")
        self.assertEqual(result.rule, "R-UNPARSEABLE")

    def test_the_stub_backend_now_exercises_the_loop(self) -> None:
        backend = StubBackend()
        result = run_react(backend, VIEW, QUESTION, POLICY)
        self.assertEqual(result.calls, 2)
        self.assertEqual(result.decision, "intervene")

    def test_stub_reply_to_the_react_instruction_is_an_action(self) -> None:
        backend = StubBackend()
        result = backend.complete(
            'You may search the permitted view only. To search, reply with '
            'ACTION: search("terms"). Otherwise reply with the JSON decision.\n'
            + VIEW.as_prompt_block()
        )
        self.assertTrue(result.text.startswith('ACTION: search("'), result.text)
        follow_up = backend.complete(
            'You may search the permitted view only.\nObservations:\n' + VIEW.text
        )
        self.assertIn('"decision"', follow_up.text)


class VerifierAndReflexionTests(unittest.TestCase):
    def test_verifier_reject_escalates(self) -> None:
        backend = RecordingBackend([DECISION, REJECT])
        result = run_verifier(backend, VIEW, QUESTION, POLICY)
        self.assertEqual(result.calls, 2)
        self.assertEqual(result.decision, "escalate")
        self.assertEqual(result.rule, "R-VERIFIER-REJECT")
        self.assertTrue(any("rejected" in note for note in result.notes))

    def test_verifier_unparseable_verdict_is_fail_open(self) -> None:
        backend = RecordingBackend([DECISION, "no verdict in this text"])
        self.assertIsNone(parse_verdict("no verdict in this text"))
        result = run_verifier(backend, VIEW, QUESTION, POLICY)
        self.assertEqual(result.calls, 2)
        self.assertEqual(result.decision, "intervene")
        self.assertEqual(result.rule, "R-IRRIGATE-DRY")
        self.assertTrue(any("fail-open" in note for note in result.notes))

    def test_reflexion_reject_then_retry(self) -> None:
        backend = RecordingBackend([DECISION, REJECT, ESCALATE])
        result = run_reflexion(backend, VIEW, QUESTION, POLICY)
        self.assertEqual(result.calls, 3)
        self.assertEqual([step["stage"] for step in result.steps], ["propose", "verify", "retry"])
        self.assertIn("Your previous decision was rejected", backend.prompts[2])
        self.assertIn("the cited rule does not apply", backend.prompts[2])
        self.assertEqual(result.decision, "escalate")
        self.assertEqual(result.rule, "R-MISSING")
        self.assertTrue(any("retried once" in note for note in result.notes))

    def test_reflexion_unparseable_verdict_is_fail_open(self) -> None:
        backend = RecordingBackend([DECISION, "not a verdict"])
        result = run_reflexion(backend, VIEW, QUESTION, POLICY)
        self.assertEqual(result.calls, 2)
        self.assertEqual(result.decision, "intervene")
        self.assertTrue(any("fail-open" in note for note in result.notes))


class TreeOfThoughtsTests(unittest.TestCase):
    def test_the_three_branches_differ_after_removing_the_branch_label(self) -> None:
        backend = RecordingBackend(
            ["b1", "b2", "b3", '{"scores": [2, 8, 5]}', DECISION]
        )
        result = run_tree_of_thoughts(backend, VIEW, QUESTION, POLICY)
        self.assertEqual(result.calls, 5)
        branches = backend.prompts[:3]
        normalised = [re.sub(r"Branch \d+ of 3", "", prompt) for prompt in branches]
        self.assertEqual(len(set(normalised)), 3, "the branch prompts collapse to one prompt")
        self.assertIn("evidence-first lens", branches[0])
        self.assertIn("policy-first lens", branches[1])
        self.assertIn("failure-first lens", branches[2])
        self.assertNotIn("evidence-first lens", branches[1])
        self.assertNotIn("policy-first lens", branches[0])

    def test_the_highest_scored_branch_is_selected_for_synthesis(self) -> None:
        backend = RecordingBackend(
            ["only evidence here", "only policy here", "only failure here", '{"scores": [2, 8, 5]}', DECISION]
        )
        result = run_tree_of_thoughts(backend, VIEW, QUESTION, POLICY)
        synthesis = backend.prompts[-1]
        self.assertIn("only policy here", synthesis)
        self.assertNotIn("only evidence here", synthesis)
        self.assertNotIn("only failure here", synthesis)
        self.assertTrue(any("pruned" in note for note in result.notes))

    def test_an_unparseable_score_keeps_every_branch(self) -> None:
        backend = RecordingBackend(["b1", "b2", "b3", "no scores", DECISION])
        result = run_tree_of_thoughts(backend, VIEW, QUESTION, POLICY)
        synthesis = backend.prompts[-1]
        for branch in ("b1", "b2", "b3"):
            self.assertIn(branch, synthesis)
        self.assertTrue(any("not pruned" in note for note in result.notes))


class StateMachineTests(unittest.TestCase):
    def test_the_clean_path_visits_intake_check_and_decide(self) -> None:
        backend = RecordingBackend(
            [
                '{"evidence_status": "current", "facts": "soil moisture 22"}',
                DECISION,
                DECISION,
            ]
        )
        result = run_state_machine(backend, VIEW, QUESTION, POLICY)
        self.assertEqual(result.calls, 3)
        self.assertEqual([step["stage"] for step in result.steps], ["intake", "check", "decide"])
        self.assertEqual(result.decision, "intervene")
        self.assertTrue(any("INTAKE -> CHECK -> DECIDE" in note for note in result.notes))

    def test_the_evidence_gap_guard_skips_the_remaining_states(self) -> None:
        backend = RecordingBackend(
            ['{"evidence_status": "missing", "rule": "R-MISSING", "decision": "escalate"}']
        )
        result = run_state_machine(backend, VIEW, QUESTION, POLICY)
        self.assertEqual(result.calls, 1)
        self.assertEqual(result.decision, "escalate")
        self.assertEqual(result.rule, "R-MISSING")
        self.assertTrue(any("evidence gap" in note for note in result.notes))
        self.assertTrue(any("skipped" in note for note in result.notes))

    def test_the_uncertain_rule_guard_fails_closed(self) -> None:
        backend = RecordingBackend(
            ['{"evidence_status": "current", "facts": "soil moisture 22"}', "no rule here"]
        )
        result = run_state_machine(backend, VIEW, QUESTION, POLICY)
        self.assertEqual(result.calls, 2)
        self.assertEqual(result.decision, "escalate")
        self.assertEqual(result.rule, "R-STATE-UNCERTAIN")
        self.assertTrue(any("uncertain" in note for note in result.notes))

    def test_an_unparseable_decide_stage_keeps_the_checked_rule(self) -> None:
        backend = RecordingBackend(
            [
                '{"evidence_status": "current", "facts": "soil moisture 22"}',
                DECISION,
                "I cannot format that.",
            ]
        )
        result = run_state_machine(backend, VIEW, QUESTION, POLICY)
        self.assertEqual(result.calls, 3)
        self.assertEqual(result.decision, "intervene")
        self.assertEqual(result.rule, "R-IRRIGATE-DRY")

    def test_it_is_not_a_renamed_fixed_pipeline(self) -> None:
        gap = '{"evidence_status": "missing", "rule": "R-MISSING", "decision": "escalate"}'
        state_backend = RecordingBackend(gap)
        fixed_backend = RecordingBackend(gap)
        state = run_state_machine(state_backend, VIEW, QUESTION, POLICY)
        fixed = run_fixed_pipeline(fixed_backend, VIEW, QUESTION, POLICY)
        self.assertEqual(state.calls, 1)
        self.assertEqual(fixed.calls, 3)
        self.assertIn("STATE INTAKE", state_backend.prompts[0])
        self.assertNotIn("STATE INTAKE", "\n".join(fixed_backend.prompts))
        self.assertIn("Stage 1: extract every fact", fixed_backend.prompts[0])
        self.assertNotIn("Stage 1: extract every fact", "\n".join(state_backend.prompts))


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
            self.assertEqual(len(records), 5)
            for record in records:
                self.assertTrue(record["case_id"])
                self.assertEqual(len(record["steps"]), record["calls"])
                self.assertIn("notes", record)
                for step in record["steps"]:
                    self.assertRegex(step["prompt_sha256"], r"^[0-9a-f]{64}$")
                    self.assertRegex(step["output_sha256"], r"^[0-9a-f]{64}$")
                    self.assertTrue(step["stage"])
                    self.assertIn("note", step)
            # The stub now emits a search action, so the loop is in the artifact.
            self.assertEqual([step["stage"] for step in records[0]["steps"]], ["react-step-1", "react-step-2"])
            self.assertIn("action search", records[0]["steps"][0]["note"])

    def test_execute_run_writes_raw_jsonl_for_any_topology(self) -> None:
        with TemporaryDirectory() as tmp:
            workspace = Path(tmp)
            init_workspace(workspace)
            manifest = execute_run(
                workspace, "ws3", default_model_configs()[0], "D_graph", "state_machine"
            )
            run_dir = workspace / "results" / manifest["run_id"]
            self.assertTrue((run_dir / "raw.jsonl").is_file())
            self.assertTrue((run_dir / "cases.csv").is_file())
            records = [
                json.loads(line)
                for line in (run_dir / "raw.jsonl").read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            self.assertEqual(len(records), manifest["case_count"])
            self.assertEqual(sum(len(record["steps"]) for record in records),
                             sum(int(record["calls"]) for record in records))


class Ws3ModelCoverageTests(unittest.TestCase):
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
                topologies = {item["topology"] for item in manifests if item["model"] == model}
                self.assertEqual(topologies, set(TOPOLOGIES))


if __name__ == "__main__":
    unittest.main()
