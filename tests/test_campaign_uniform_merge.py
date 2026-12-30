"""Offline checks for the formal campaign settings and data sampling policy."""
import json
from types import SimpleNamespace

import pytest

from mode_gate import campaign
from mode_gate.experience_planner import ExperiencePlanner
from mode_gate.experiment_contract import DEFAULT_RETRY_SCHEDULE_50
from mode_gate.incidents import IncidentMemory
from mode_gate.training import SourceAwareSampler


def test_scope_is_environment_position_twenty_only():
    tasks = [
        {"task_key": f"{variant}-{i}", "perturbation_variant": variant}
        for variant in ("use_environment", "use_swap", "use_language", "use_object")
        for i in range(10)
    ]
    selected = campaign.selected_tasks({"tasks": tasks})
    assert len(selected) == 20
    assert {task["perturbation_variant"] for task in selected} == {"use_environment", "use_swap"}
    with pytest.raises(ValueError, match="10 environment and 10 position"):
        campaign.selected_tasks({"tasks": tasks[1:]})


def test_effective_steering_uses_the_logged_scale_not_the_template(tmp_path, monkeypatch):
    source = tmp_path / "baseline.json"
    source.write_text(json.dumps({
        "method": "v44_vls", "sample_count": 40, "stage_query_limit": 50,
        "max_episode_steps": 720, "inference_steps": 10, "execution_horizon": 10,
        "checkpoint": "v44", "tokenizer": "pali", "num_steps_wait": 5,
        "observation_width": 128, "observation_height": 128,
    }))
    template = tmp_path / "template.json"
    template.write_text(json.dumps({"main": {
        "guide_scale": 40, "guide_scale_max": 80, "diversity_scale": 10,
        "diversity_scale_max": 20, "MCMC_steps": 4, "sigmoid_k": 25, "sigmoid_x0": .75,
        "start_ratio": None, "use_fkd": True, "use_diversity": True,
        "fkd": {"lmbda": 10, "resample_frequency": 5},
    }}))
    monkeypatch.setattr(campaign, "configuration", lambda: {
        "baseline_config": str(source), "baseline_runtime": str(template),
    })
    chunks = tmp_path / "episode_001" / "chunks.jsonl"
    chunks.parent.mkdir()
    with pytest.raises(ValueError, match="sampling records"):
        campaign.baseline_steering_profile()
    chunks.write_text('{"guide_scale": 80}\n')
    profile = campaign.baseline_steering_profile()
    assert profile["configured_guide_scale"] == 40
    assert profile["effective_guide_scale"] == profile["main"]["guide_scale"] == 80
    assert profile["backend"]["task_guide_scales"] == [80] * 10
    assert profile["main"]["sample_batch_size"] == 40
    assert profile["main"]["diversity_scale"] == 10
    assert profile["retry_multiplier"] == [1, 1]
    assert DEFAULT_RETRY_SCHEDULE_50 == ((1, 1),) * 50
    chunks.write_text('{"guide_scale": 80}\n{"guide_scale": 40}\n')
    with pytest.raises(ValueError, match="sampling records"):
        campaign.baseline_steering_profile()


def test_fixed_coefficient_skips_planner_search(tmp_path):
    def forbidden(**kwargs):
        pytest.fail("Fixed coefficient must skip planner search")

    planner = ExperiencePlanner(IncidentMemory(tmp_path), client=SimpleNamespace(request=forbidden))
    selection = planner.choose_merge_coefficients({})
    assert selection["alpha_values"] == [.8]
    assert selection["alpha_map"] == dict(language=.8, vision=.8, action=.8)
    assert selection["search_enabled"] is False


@pytest.mark.parametrize("alpha", [float("nan"), float("inf"), -.1, 1.1, True])
def test_reject_invalid_fixed_merge_setting(alpha, monkeypatch):
    monkeypatch.setattr(campaign, "configuration", lambda: {
        "merge_coefficients": {"mode": "fixed_uniform", "alpha": alpha},
    })
    with pytest.raises(ValueError, match="alpha"):
        campaign.configured_merge_selection()


@pytest.mark.parametrize("has_old", [True, False])
def test_fixed_merge_preserves_sft_source_mixture(has_old):
    sampler = SourceAwareSampler(
        new_indices=[0], old_ticket_indices={"old": [1]} if has_old else {},
        replay_indices=[2], num_samples=1000, seed=7,
    )
    expected = dict(new=.5, old=.25, replay=.25) if has_old else dict(new=.5, old=0., replay=.5)
    assert sampler.source_masses == expected
    draws = list(sampler)
    assert [draws.count(i) for i in (0, 1, 2)] == [
        round(1000 * expected[key]) for key in ("new", "old", "replay")
    ]
