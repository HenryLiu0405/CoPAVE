"""Verify the released development subset against the historical paired contexts."""
import csv
import hashlib
import json
from pathlib import Path

import pytest

from baseline.cli import main
from baseline.config import load_config
from baseline.experiment import main_contexts, task_order
from baseline.protocol import Protocol
from baseline.scope import selected_tasks


ROOT = Path(__file__).resolve().parents[1]
# Hash of the ordered 40 contexts from the original, unfiltered protocol.
ARCHIVED_CONTEXTS = "a2bab977452e282bc27481106b86e27fbfd599aadc9d1b04bd1b5d7ccdecca28"


@pytest.mark.parametrize("method", ["v44", "clare", "mlr_ifa", "rl2_vla", "continual_vla_rl"])
def test_published_plan_matches_archived_development_contexts(method, monkeypatch):
    monkeypatch.chdir(ROOT)
    config = load_config(f"baseline/configs/{method}.json")
    protocol = Protocol(config["protocol"])
    order = task_order(config, protocol)
    with (ROOT / "results/per_task.csv").open() as stream:
        assert order == ["::".join(row[k] for k in ("suite", "task_id", "perturbation_variant"))
                         for row in csv.DictReader(stream)]
    rows = protocol.contexts("fixed_development_probe", config["seed"], order)
    assert len(rows) == 40
    actual = hashlib.sha256(json.dumps(rows, sort_keys=True, separators=(",", ":")).encode())
    assert actual.hexdigest() == ARCHIVED_CONTEXTS
    for task in protocol.tasks.values():
        assert "policy_final_sealed" not in task["splits"]
        assert all(not name.startswith("verifier_") for name in task["splits"])
    if method != "v44":
        assert len(main_contexts(config, protocol)) == 40


def test_task_selector_checks_protocol_and_experiment(monkeypatch):
    monkeypatch.chdir(ROOT)
    cfg = load_config("baseline/configs/clare.json")
    protocol = Protocol(cfg["protocol"])
    with pytest.raises(ValueError, match="different experiment"):
        selected_tasks({**cfg, "experiment_id": "different"}, protocol)
    protocol.digest = "different"
    with pytest.raises(ValueError, match="parent protocol"):
        selected_tasks(cfg, protocol)


def test_reference_policy_cannot_be_trained_or_replaced(monkeypatch):
    monkeypatch.chdir(ROOT)
    for command in (["train"], ["collect"], ["evaluate", "--artifact", "different"]):
        with pytest.raises(ValueError, match="pi05_v44"):
            main([*command, "--config", "baseline/configs/v44.json", "--run-name", "test"])
