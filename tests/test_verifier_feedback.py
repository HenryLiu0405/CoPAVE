"""Synthetic continuation, annotation and decision-time feature checks."""
from dataclasses import replace
from pathlib import Path
import hashlib

import numpy as np
import pytest

from mode_gate import planner_account
from mode_gate.incidents import IncidentMemory, VerifierDecisionRecord
from mode_gate.io_utils import sha256_file
from mode_gate.verifier import CandidateVerifierInput, load_verifier_input, save_verifier_input
from mode_gate.verifier_feedback import derive_verifier_feedback, publish_verifier_feedback
from mode_gate.verifier_training import build_verifier_examples, validate_independent_groups


def decision(memory, *, identity="r", proposal="EXPANSION", route="EXECUTE", remaining=2,
             decision_rule="head_argmax"):
    feature = save_verifier_input(memory.root / f"{identity}.npz", CandidateVerifierInput(
        np.random.default_rng(len(identity)).normal(size=2048).astype(np.float32),
        np.ones((3, 4, 15), dtype=np.float32), np.zeros((0, 15), np.float32),
        remaining, context_id=identity, backbone_id="frozen-v44", decision_step=30),
        metadata={"policy_id": "p", "snapshot_id": "snapshot-" + identity})
    row = VerifierDecisionRecord(identity, "context-" + identity, "p", "snapshot-" + identity,
        hashlib.sha256(identity.encode()).hexdigest(), "", route, proposal,
        (0., 1.) if proposal == "EXPANSION" else (1., 0.), .8,
        decision_rule, "learned_verifier", 1, remaining, retry_index=50 - remaining,
        verifier_feature_path=str(feature), provenance={"episode_id": "episode-" + identity})
    memory.record_decision(row)
    memory.record_fact(episode_id=row.provenance["episode_id"], context_id=identity,
        kind="decision_context", payload={"step": 30, "policy_id": "p", "route": route,
            "retry_index": row.retry_index, "remaining_budget": remaining,
            "verifier_proposal": proposal, "verifier_id": "old-head"})
    return row


def continuation(memory, row, count, *, success_at=None, policy_id="p", mutate=None):
    retry = row.retry_index
    episode_id = row.provenance["episode_id"]
    for i in range(1, count + 1):
        chunk = (i - 1) // 10
        context = row.record_id if not chunk else f"{row.record_id}-chunk-{chunk}"
        if i % 10 == 1:
            if chunk:
                memory.record_fact(episode_id=episode_id, context_id=context, kind="decision_context",
                    payload={"step": 30 + i - 1, "policy_id": policy_id, "route": row.route,
                             "retry_index": retry, "remaining_budget": 50 - retry})
            retry += int(row.route == "RE-STEER")
        payload = {"step": 30 + i, "policy_id": policy_id, "native_success": i == success_at,
                   "retry_index": retry, "action_osc": [0.] * 7, "observed_pose": [0.] * 7}
        if mutate:
            mutate(i, payload)
        memory.record_fact(episode_id=episode_id, context_id=context, kind="executed_step", payload=payload)


@pytest.mark.parametrize("proposal,route,reward", [
    ("EXPANSION", "EXECUTE", -1), ("EXPANSION", "RE-STEER", -1), ("RE-STEER", "RE-STEER", 1)])
def test_native_success_corrects_or_rewards_original_proposal(tmp_path, proposal, route, reward):
    memory = IncidentMemory(tmp_path)
    row = decision(memory, proposal=proposal, route=route)
    original = memory.decisions.path.read_bytes()
    input_hash = sha256_file(row.verifier_feature_path)
    assert derive_verifier_feedback(memory)[0]["status"] == "PENDING"
    continuation(memory, row, 17, success_at=17)
    first = publish_verifier_feedback(memory)
    feedback = first["observed"][0]
    assert feedback["target_label"] == "RE-STEER" and feedback["decision_reward"] == reward
    assert feedback["continuation_steps"] == 17 and feedback["maximum_continuation_steps"] == 20
    assert feedback["verifier_id"] == "old-head" and feedback["actual_initial_route"] == route
    assert publish_verifier_feedback(memory)["new_observed"] == 0 and first["new_observed"] == 1
    assert memory.decisions.path.read_bytes() == original
    assert sha256_file(row.verifier_feature_path) == input_hash
    assert not list(memory.experiences.interpretations.iter_valid())
    assert load_verifier_input(row.verifier_feature_path).executed_history.shape == (0, 15)


@pytest.mark.parametrize("proposal,reward", [("EXPANSION", 1), ("RE-STEER", -1)])
def test_only_actual_remaining_retry_exhaustion_supports_failure(tmp_path, proposal, reward):
    memory = IncidentMemory(tmp_path)
    row = decision(memory, proposal=proposal, route="RE-STEER")
    continuation(memory, row, 20)
    feedback = derive_verifier_feedback(memory)[0]
    assert feedback["target_label"] == "EXPANSION" and feedback["decision_reward"] == reward
    assert feedback["reason"] == "observed_remaining_retry_chunks_exhausted"


@pytest.mark.parametrize("success_at,observed", [(20, True), (21, False)])
def test_success_horizon_counts_actual_steps_not_unchanged_retry_index(tmp_path, success_at, observed):
    memory = IncidentMemory(tmp_path)
    row = decision(memory, route="EXECUTE")
    continuation(memory, row, success_at, success_at=success_at)
    feedback = derive_verifier_feedback(memory)[0]
    assert (feedback["status"] == "OBSERVED") is observed
    if not observed:
        assert feedback["target_label"] is None and feedback["decision_reward"] is None
    # Out-of-feedback-horizon native success is still task success, never altered.
    assert list(memory.experiences.facts.iter_valid())[-1]["payload"]["native_success"] is True


@pytest.mark.parametrize("problem", ["gap", "duplicate", "retry_reset", "changed_policy", "non_native_success",
    "missing_action", "excluded", "early_stop", "terminal", "restore", "route_only", "unexecuted_decision"])
def test_insufficient_or_wrong_lineage_never_gets_automatic_reward(tmp_path, problem):
    memory = IncidentMemory(tmp_path)
    row = decision(memory, route="EXPANSION" if problem == "route_only" else "RE-STEER")
    def mutate(i, payload):
        if i == 2:
            if problem == "gap":
                payload["step"] += 1
            if problem == "duplicate":
                payload["step"] -= 1
            if problem == "retry_reset":
                payload["retry_index"] = 0
            if problem == "missing_action":
                payload.pop("action_osc")
        if problem == "non_native_success":
            payload.update(native_success=False, success=True, planner_success=True, reward=1.)
    kind = {"terminal": "rollout_completed", "restore": "snapshot_restored",
            "early_stop": "retry_outcome", "unexecuted_decision": "decision_context"}.get(problem)
    if kind:
        memory.record_fact(episode_id=row.provenance["episode_id"], context_id="replacement",
            kind=kind, payload={"censored": True, "native_success": False,
                                "policy_id": "p", "step": 30, "route": "RE-STEER"})
    continuation(memory, row, 5, success_at=5, mutate=mutate,
                 policy_id="merged-p" if problem == "changed_policy" else "p")
    if problem == "excluded":
        memory.record_fact(episode_id=row.provenance["episode_id"], context_id=row.record_id,
            kind="formal_attempt_excluded_by_protocol_update", payload={"use_for_training": False})
    result = derive_verifier_feedback(memory)[0]
    assert result["status"] in {"PENDING", "CENSORED"} and result["decision_reward"] is None
    assert not publish_verifier_feedback(memory)["observed"]


def test_different_episode_success_and_non_head_routes_are_not_rewards(tmp_path):
    memory = IncidentMemory(tmp_path)
    row = decision(memory)
    other = decision(memory, identity="other", proposal=None, route="EXECUTE", decision_rule="fixed_budget_50")
    continuation(memory, other, 1, success_at=1)
    result = derive_verifier_feedback(memory)
    assert len(result) == 1 and result[0]["record_id"] == row.record_id
    assert result[0]["status"] == "PENDING"


@pytest.fixture
def reviewed_continuation(tmp_path, monkeypatch):
    reviewer = {"planner_thread_id": "test-reviewer"}
    monkeypatch.setattr(planner_account, "load_planner_account_config", lambda: reviewer)
    memory = IncidentMemory(tmp_path)
    row = decision(memory)
    continuation(memory, row, 1, success_at=1)
    feedback, = derive_verifier_feedback(memory)
    note = {
        "record_id": row.record_id,
        "episode_id": row.provenance["episode_id"],
        "label_version": row.label_version,
        "label": feedback["target_label"],
        "reason": "The same policy succeeded within the original horizon.",
        "evidence_refs": feedback["evidence_refs"],
        "use_for_training": True,
        "source": "observed_verifier_feedback",
        "weight": 1.5,
        "feedback_id": feedback["feedback_id"],
        "decision_reward": feedback["decision_reward"],
        "planner_provenance": reviewer,
    }
    return memory, row, note


@pytest.mark.parametrize("change, error", [
    ({"label": "EXPANSION"}, "mismatch"),
    ({"decision_reward": 1}, "mismatch"),
    ({"feedback_id": "unknown"}, "unknown"),
    ({"feedback_id": None}, "requires validated"),
    ({"evidence_refs": []}, "must cite"),
    ({"weight": -1.}, "weight"),
    ({"weight": 0.}, "weight"),
    ({"weight": float("nan")}, "weight"),
    ({"weight": float("inf")}, "weight"),
])
def test_annotation_revalidates_observed_feedback(reviewed_continuation, change, error):
    memory, _, note = reviewed_continuation
    with pytest.raises(ValueError, match=error):
        memory.annotate({**note, **change})
    assert not memory.experiences.latest_annotations()


@pytest.fixture
def selected_annotation(reviewed_continuation):
    memory, row, note = reviewed_continuation
    annotated = memory.annotate(note)
    selection = {"train_annotation_ids": [annotated["annotation_id"]], "independent_annotation_ids": []}
    return memory, row, selection


def test_corrected_target_uses_positive_weight_and_original_inputs(selected_annotation):
    memory, row, selection = selected_annotation
    path = Path(row.verifier_feature_path)
    digest = sha256_file(path)
    example, = build_verifier_examples(memory, policy_id="p", request=selection)
    assert example.target_class == 0
    assert example.weight == 1.5
    assert example.feature_sha256 == digest == sha256_file(path)


@pytest.mark.parametrize("change", [{"remaining_budget": 1}, {"decision_step": 31}])
def test_reject_rewritten_budget_or_future_input(selected_annotation, change):
    memory, row, selection = selected_annotation
    path = Path(row.verifier_feature_path)
    save_verifier_input(path, replace(load_verifier_input(path), **change),
                        metadata={"policy_id": "p", "snapshot_id": row.snapshot_id})
    with pytest.raises(ValueError, match="provenance/time"):
        build_verifier_examples(memory, policy_id="p", request=selection)


@pytest.mark.parametrize("field", ["group_id", "snapshot_hash", "feature_sha256"])
def test_independent_check_rejects_shared_evidence(selected_annotation, field):
    memory, _, selection = selected_annotation
    example, = build_verifier_examples(memory, policy_id="p", request=selection)
    other = replace(example, record_id="other", annotation_id="other-note", split="test",
                    group_id="other-group", snapshot_hash="other-snapshot", feature_sha256="other-feature")
    validate_independent_groups([example, other])
    with pytest.raises(ValueError, match="leakage"):
        validate_independent_groups([example, replace(other, **{field: getattr(example, field)})])
