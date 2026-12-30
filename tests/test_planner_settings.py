"""Exercise local account selection without a deployment, credentials or a worker."""
import json
from types import SimpleNamespace

import pytest

from mode_gate import ModeGateConfig, planner_account
from mode_gate.planner_account import CodexPlannerClient, load_planner_account_config
from mode_gate.semantic_planner import SemanticPlanner
from mode_gate.tickets import TicketCollectionPlanner


@pytest.fixture
def profile(tmp_path):
    return {
        "schema_version": "codex-top-level-planner-v1",
        "auth_mode": "chatgpt",
        "planner_thread_id": "test-reviewer",
        "model": "test-planner-v2",
        "reasoning_effort": "extended",
        "timeout_seconds": 25,
        "queue_root": str(tmp_path / "queue"),
    }


def test_one_local_profile_controls_planner_calls(monkeypatch, tmp_path, profile):
    path = tmp_path / "account.json"
    path.write_text(json.dumps(profile))
    monkeypatch.setattr(planner_account, "load_planner_account_config",
                        lambda: load_planner_account_config(path))
    config = ModeGateConfig.from_mapping({"planner_model": None, "planner_reasoning_effort": None})
    ledger = tmp_path / "ledger.jsonl"
    planner = SemanticPlanner(
        model=config.planner_model, thinking_level=config.planner_reasoning_effort,
        max_provider_calls=1, call_ledger_path=ledger,
    )
    tickets = TicketCollectionPlanner()
    for consumer in (planner, tickets):
        assert consumer.model == profile["model"]
        assert consumer.thinking_level == profile["reasoning_effort"]
    # The model availability check is local and should use the account budget.
    planner.preflight()
    event = json.loads(ledger.read_text())
    assert event["event"] == "ACCOUNT_PLANNER_CALL_RESERVED"
    assert event["auth_mode"] == profile["auth_mode"]
    assert event["model"] == profile["model"]
    assert not (tmp_path / "queue").exists()


@pytest.mark.parametrize(("field", "value"), [
    ("model", None), ("model", "auto"), ("reasoning_effort", ""),
    ("reasoning_effort", False), ("planner_thread_id", " "),
    ("auth_mode", "api"), ("queue_root", "relative"), ("timeout_seconds", "nan"),
])
def test_missing_or_invalid_profile_fails_closed(tmp_path, profile, field, value):
    profile[field] = value
    path = tmp_path / "account.json"
    path.write_text(json.dumps(profile))
    with pytest.raises(ValueError):
        load_planner_account_config(path)
    with pytest.raises(ValueError):
        CodexPlannerClient(profile)


def test_cannot_substitute_model_or_effort(profile):
    client = CodexPlannerClient(profile)
    for consumer in (SemanticPlanner, TicketCollectionPlanner):
        with pytest.raises(ValueError, match="model"):
            consumer(client=client, model="another-model")
        with pytest.raises(ValueError, match="reasoning"):
            consumer(client=client, thinking_level="another-effort")
    with pytest.raises(ValueError, match="reasoning"):
        client.create(model=client.model, system_instruction="", input=[], response_format={},
                      generation_config={"thinking_level": "another-effort"})
    with pytest.raises(ValueError, match="reasoning"):
        client.generate_content(model=client.model, contents=[], config={"reasoning_effort": "other"})


def test_injected_client_does_not_load_private_profile(monkeypatch):
    monkeypatch.setattr(planner_account, "load_planner_account_config",
                        lambda: pytest.fail("unexpected profile access"))
    captured = {}
    client = SimpleNamespace(models=SimpleNamespace(
        generate_content=lambda **kwargs: captured.update(kwargs)
    ))
    planner = TicketCollectionPlanner(client=client, model="mock", thinking_level="custom")
    planner._call("test")
    assert captured["model"] == "mock"
    assert captured["config"]["reasoning_effort"] == "custom"
