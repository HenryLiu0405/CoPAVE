"""Offline checks for model selection and diagnostic output. Use synthetic values only."""
from copy import deepcopy
import json
import logging
from pathlib import Path

import pytest
import yaml

from baseline.io import write_json
from mode_gate.policy_evaluator import _warm_episode_log
from mode_gate.redaction import MASK, RedactingFormatter, planner_summary, redact_for_log, redact_text
from utils.logging_utils import ColoredFormatter
from vlm_query.settings import reward_model


def test_snapshots_remove_nested_credentials_without_changing_runtime(tmp_path):
    config = {
        "perception": {"vlm_agent": {
            "api_key": "canary credential", "base_url": "https://canary.invalid",
            "model": "vision-unit", "max_completion_tokens": 1024,
        }},
        "policy": {"tokenizer_path": "./workspace/tokenizer", "tokenizer": "text"},
        "queue": [{"planner_thread_id": "canary-id", "queue_root": "/canary/private",
                   "request_path": "/canary/request.json", "headers": {"X-API-Key": "canary"},
                   "client_secret": "canary", "accessToken": "canary", "api_key": None}],
        "retry_budget": 50, "active": False, "context_id": "example",
    }
    before = deepcopy(config)
    snapshot = redact_for_log(config)
    write_json(tmp_path / "config.json", snapshot)
    assert "canary" not in (tmp_path / "config.json").read_text()
    assert snapshot["perception"]["vlm_agent"] == {
        "api_key": MASK, "base_url": MASK, "model": "vision-unit", "max_completion_tokens": 1024,
    }
    assert snapshot["queue"][0]["api_key"] is None
    for field in ("policy", "retry_budget", "active", "context_id"):
        assert snapshot[field] == before[field]
    assert config == before


def test_planner_plan_is_an_allowlist():
    public = {"model": "test", "reasoning_effort": "extended", "auth_mode": "chatgpt",
              "schema_version": "v1", "timeout_seconds": 20}
    assert planner_summary({**public, "planner_thread_id": "test-id", "queue_root": "/queue",
                            "new_private_field": "unknown", "request_path": "file"}) == public


@pytest.mark.parametrize("line", [
    "Authorization: Bearer canary", "Basic canary", "X-Api-Key: canary",
    "override perception.vlm_agent.api_key=canary", "--api-key canary", "API key: canary",
    "planner_thread_id=canary", "HF_TOKEN=canary", "password='canary with spaces'",
    '{"credentials": "canary with spaces"}', "https://canary.invalid/path?signature=canary",
    "/Users/canary/run.log", "/home/canary/run.log",
])
def test_text_redaction_is_repeatable(line):
    output = redact_text(line)
    assert MASK in output and "canary" not in output
    assert redact_text(output) == output


@pytest.mark.parametrize("formatter", [RedactingFormatter(), ColoredFormatter()])
def test_format_before_filtering_without_changing_the_source_record(formatter):
    record = logging.LogRecord("test", logging.WARNING, __file__, 10, "api_key=%s", ("canary",), None)
    assert "canary" not in formatter.format(record)
    assert record.getMessage() == "api_key=canary"


def test_formatted_logs_cover_arguments_tracebacks_and_split_writes(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "canary-in-environment")
    logger = logging.Logger("test")
    stream = tmp_path / "executor.log"
    with _warm_episode_log(stream):
        print("api_key=", "canary-split", sep="")
        for formatter in (RedactingFormatter(), ColoredFormatter()):
            handler = logging.StreamHandler()
            handler.setFormatter(formatter)
            logger.addHandler(handler)
            try:
                raise RuntimeError("echoed canary-in-environment")
            except RuntimeError:
                logger.exception("Authorization: Bearer %s", "canary-argument")
            logger.removeHandler(handler)
    output = stream.read_text()
    assert "canary" not in output
    assert "RuntimeError" in output and "Authorization" in output


def test_reward_model_precedence_and_no_implicit_provider(monkeypatch):
    monkeypatch.delenv("COPAVE_REWARD_MODEL", raising=False)
    assert reward_model() is None
    with pytest.raises(ValueError, match="COPAVE_REWARD_MODEL"):
        reward_model(required=True)
    monkeypatch.setenv("COPAVE_REWARD_MODEL", "environment-model")
    assert reward_model(required=True) == "environment-model"
    assert reward_model("explicit-model") == "explicit-model"
    with pytest.raises(ValueError):
        reward_model(" ")


def test_shipped_config_inherits_local_settings_and_disables_raw_hydra_dump():
    root = Path(__file__).resolve().parents[1]
    config = yaml.safe_load((root / "configs/config.yaml").read_text())
    assert config["hydra"]["output_subdir"] is None
    assert config["mode_gate"]["planner_model"] is None
    assert config["mode_gate"]["planner_reasoning_effort"] is None
    perception = yaml.safe_load((root / "configs/perception.yaml").read_text())
    assert all(perception["vlm_agent"][key] is None for key in ("model", "api_key", "base_url"))
    for name in ("gemini", "gemini_grounding"):
        assert perception[name]["model"] is None and perception[name]["thinking_level"] is None
    assert json.loads((root / "baseline/configs/vls.json").read_text())["reward_model"] is None
