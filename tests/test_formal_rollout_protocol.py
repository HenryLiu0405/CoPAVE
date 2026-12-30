"""State-machine subset of the formal protocol tests, without a live rollout."""
from dataclasses import replace

import pytest

from mode_gate.config import ModeGateConfig
from mode_gate.state_machine import EpisodeChunkController
from mode_gate.types import ControllerRoute, ProgressEvidence


def formal_config():
    return ModeGateConfig(controller_mode='learned_verifier', require_learned_verifier=True,
                          require_complete_rollout_before_expansion=True)


def route(controller, choice):
    controller.state.verification_due = True
    controller.begin_sampling()
    controller.mark_abstracted()
    controller.mark_scored(has_safe_candidate=True)
    return controller.route_scored_batch(verifier_decision=choice)


def test_formal_rejects_fixed_budget_fallback_and_baseline_override():
    formal_config().validate()
    with pytest.raises(ValueError, match='fixed-budget routing'):
        replace(formal_config(), controller_mode='fixed_budget_50').validate()
    with pytest.raises(ValueError, match='fixed-budget routing'):
        replace(formal_config(), baseline_kind='resteer_only').validate()


def test_early_expansion_is_only_proposal_until_native_rollout_completes():
    controller = EpisodeChunkController(formal_config())
    controller.start_episode()
    decision = route(controller, ControllerRoute.EXPAND)
    assert decision.route is ControllerRoute.EXECUTE
    assert decision.reason == 'expansion_deferred_until_complete_rollout'
    assert decision.verifier_called and not decision.label_eligible
    assert controller.state.retry_index == 0 and not controller.state.terminal
    final = controller.observe_chunk(ProgressEvidence('UNKNOWN', False, 0., 'native_terminal'),
                                     terminal_timeout=True)
    assert final.route is ControllerRoute.EXPAND and controller.state.rollout_complete
    assert not final.label_eligible


def test_resteer_cap_is_not_a_quota_or_refilled_for_completion_continuation():
    controller = EpisodeChunkController(formal_config())
    controller.start_episode()
    assert route(controller, ControllerRoute.RESTEER).route is ControllerRoute.RESTEER
    assert controller.state.retry_index == 1
    controller.state.retry_index = 50
    final = route(controller, ControllerRoute.RESTEER)
    assert final.route is ControllerRoute.EXECUTE
    assert final.reason == 'retry_cap_reached_waiting_for_complete_rollout'
    assert controller.state.retry_index == 50 and final.remaining_budget == 0
    assert not final.verifier_called and not final.label_eligible


def test_safety_veto_never_forces_unsafe_completion_or_premature_expansion():
    controller = EpisodeChunkController(formal_config())
    controller.start_episode()
    decision = controller.force_expand('no_safe_candidates')
    assert decision.route is ControllerRoute.ABORT and not decision.label_eligible
    assert not controller.state.rollout_complete


def test_new_attempt_cannot_reuse_a_previous_completed_rollout():
    controller = EpisodeChunkController(formal_config())
    controller.start_episode()
    controller.state.rollout_complete = True
    assert route(controller, ControllerRoute.EXPAND).route is ControllerRoute.EXPAND
    controller.start_episode()
    assert route(controller, ControllerRoute.EXPAND).route is ControllerRoute.EXECUTE


def test_native_success_completes_rollout_without_expansion():
    controller = EpisodeChunkController(formal_config())
    controller.start_episode()
    route(controller, ControllerRoute.EXPAND)
    decision = controller.observe_chunk(ProgressEvidence('native', False, 1., 'predicate', True))
    assert decision.route is ControllerRoute.EXECUTE and decision.reason == 'task_success'
    assert controller.state.rollout_complete and not decision.label_eligible


def test_complete_rollout_requirement_is_not_fifty_forced_retries():
    controller = EpisodeChunkController(formal_config())
    controller.start_episode()
    for chunk in range(72):
        decision = route(controller, ControllerRoute.EXPAND)
        assert decision.route is ControllerRoute.EXECUTE
        assert controller.state.retry_index == 0
        observed = controller.observe_chunk(ProgressEvidence('same', False, 1., 'predicate'),
                                            terminal_timeout=chunk == 71)
        assert (observed.route is ControllerRoute.EXPAND) == (chunk == 71)


def test_formal_promotion_cannot_drop_initialized_verifier(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from mode_gate import promotion

    installed = []
    registry = SimpleNamespace(
        active=lambda: SimpleNamespace(controller_mode="learned_verifier"),
        install_artifact=lambda *args: installed.append(args),
    )
    monkeypatch.setattr(promotion, "checkpoint_digest", lambda path: "digest")
    winner = {
        "policy_id": "new", "checkpoint_path": str(tmp_path), "checkpoint_digest": "digest", "alpha_l": .8,
    }
    report = {
        "schema_version": "raw-policy-gate-report-v1",
        "decision": {"status": "POLICY_STAGED", "winner": winner},
    }
    with pytest.raises(RuntimeError, match="fixed-budget fallback"):
        promotion.deploy_policy_gate(report=report, registry=registry, expected_revision=2)
    assert not installed


def test_advancing_stages_never_replenishes_retry_budget():
    controller = EpisodeChunkController(formal_config())
    controller.start_episode()
    for index in range(50):
        assert route(controller, ControllerRoute.RESTEER).route is ControllerRoute.RESTEER
        controller.observe_chunk(ProgressEvidence(f"stage_{index + 1}", True, 1., "predicate", False))
        assert controller.state.remaining_budget == 49 - index
    assert route(controller, ControllerRoute.RESTEER).route is ControllerRoute.EXECUTE
    assert controller.state.remaining_budget == 0
