"""Offline checks for the paired VLS evaluator. No model or simulator is loaded."""
from types import SimpleNamespace

import pytest

from baseline.io import append_json, digest, write_json
from baseline.scope import scope_identity
from baseline.reference import verified_reference
from baseline.vls import DEFAULT, build_runtime_config, load_settings, summarize


@pytest.fixture
def paired(tmp_path):
    cfg = load_settings(DEFAULT)
    cfg["task_selection"] = str(tmp_path / "selection.json")
    write_json(cfg["task_selection"], {"selection_sha256": "selection"})
    cfg["reference_run"] = str(tmp_path / "v44")
    cfg["checkpoint"] = cfg["tokenizer"] = str(tmp_path)
    model = tmp_path / "model.safetensors"
    tokenizer = tmp_path / "tokenizer.json"
    model.write_bytes(b"test")
    tokenizer.write_text("{}")
    base = {"checkpoint": cfg["checkpoint"], "files": {model.name: digest(model)},
            "tokenizer_files": {tokenizer.name: digest(tokenizer)}}
    protocol = SimpleNamespace(digest="test-protocol")
    summary = {"seed": cfg["seed"], "episodes": 2, "micro_success": 0.0,
               "method": "pi05_v44", "artifact": None, "split": cfg["split"], "base": base,
               "protocol_sha256": protocol.digest, "experiment_scope": scope_identity(cfg)}
    reference = tmp_path / "v44"
    write_json(reference / "summary.json", summary)
    contexts = [{"task_key": "drawer", "runtime_suite": "libero_goal", "task_index": 4,
                 "init_state_id": i, "seed": i + 123, "split": cfg["split"],
                 "perturbation_variant": "use_environment"} for i in range(2)]
    for context in contexts:
        append_json(reference / "episodes.jsonl", {"context": context, "success": False})
    return cfg, protocol, contexts


def test_only_development_probes(paired, tmp_path):
    cfg, _, _ = paired
    write_json(tmp_path / "bad.json", {**cfg, "split": "policy_final_sealed"})
    with pytest.raises(ValueError, match="development"):
        load_settings(tmp_path / "bad.json")


def test_runtime_is_frozen_and_context_specific(paired, tmp_path):
    cfg, _, contexts = paired
    for context in contexts:
        actual = build_runtime_config(cfg, context, tmp_path)
        assert not actual["mode_gate"]["enabled"]
        assert not actual["mode_gate"]["auto_start_expansion_worker"]
        assert actual["policy"]["pi05"]["pretrained_path"] == cfg["checkpoint"]
        settings = actual["main"]
        assert settings["use_guidance"] and not settings["planner_steering_enabled"]
        assert not settings["use_vlm_stage_recognition"]
        assert settings["sample_batch_size"] == 40
        assert settings["guide_scale"] == 80 and settings["diversity_scale"] == 10
        assert settings["env_seed"] == settings["policy_seed"] == context["seed"]
        assert settings["init_state_id"] == context["init_state_id"]
        env = actual["backend"]["libero"]
        assert not env["auto_apply_perturbations"]
        assert env["task_ids_filter"] == [context["task_index"]]
        assert env["suite_name"] == context["runtime_suite"]
        assert env["task_guide_scales"][context["task_index"]] == 80


def test_cached_guidance_is_bound_to_context(paired, tmp_path):
    cfg, _, contexts = paired
    cfg["cached_guidance_root"] = str(tmp_path / "cached")
    directory = tmp_path / "cached/episode_001"
    write_json(directory / "context.json", contexts[0])
    dest = tmp_path / "run/episode_001"
    assert build_runtime_config(cfg, contexts[0], dest)["main"]["cached_functions_dir"] == str(directory.resolve())
    with pytest.raises(ValueError, match="different episode"):
        build_runtime_config(cfg, contexts[1], dest)


def test_reference_checks_seeds_and_weights(paired, tmp_path):
    cfg, protocol, contexts = paired
    verified_reference(*paired, hash_assets=True)
    with pytest.raises(ValueError, match="paired"):
        verified_reference(cfg, protocol, [contexts[0], {**contexts[1], "seed": 77}])
    (tmp_path / "model.safetensors").write_bytes(b"changed")
    with pytest.raises(ValueError, match="asset changed"):
        verified_reference(*paired, hash_assets=True)


def test_paired_summary_rejects_incomplete_or_duplicate_evidence(paired):
    cfg, protocol, contexts = paired
    reference, raw = verified_reference(*paired)
    row = {"context": contexts[0], "success": True, "valid": True,
           "steps": 15, "interventions": 2, "seconds": 10}
    result = summarize([row], cfg, protocol, reference, raw)
    assert result["paired_outcomes"] == {"v44_0_vls_1": 1}
    assert result["partial_development_check"]
    with pytest.raises(ValueError, match="invalid"):
        summarize([{**row, "valid": False}], cfg, protocol, reference, raw)
    with pytest.raises(ValueError, match="ordered prefix"):
        summarize([row, row], cfg, protocol, reference, raw)
    result = summarize([row, {**row, "context": contexts[1], "success": False}], cfg, protocol, reference, raw)
    assert not result["partial_development_check"]
    assert result["micro_success"] == result["macro_success"] == 0.5


def test_shipped_vls_and_raw_v44_use_same_probes(monkeypatch):
    from baseline.experiment import task_order
    from baseline.io import read_json
    from baseline.protocol import Protocol
    from baseline.vls import PROJECT

    monkeypatch.chdir(PROJECT)
    vls = load_settings(DEFAULT)
    raw = read_json(DEFAULT.with_name("v44.json"))
    for key in ("checkpoint", "tokenizer", "num_steps_wait", "max_episode_steps", "inference_steps",
                "execution_horizon", "observation_width", "observation_height", "task_selection"):
        assert raw[key] == vls[key]

    def probes(cfg):
        protocol = Protocol(cfg["protocol"])
        return protocol.contexts("fixed_development_probe", cfg["seed"], task_order(cfg, protocol))

    contexts = probes(vls)
    assert contexts == probes(raw)
    assert len(contexts) == 40 and len({c["task_key"] for c in contexts}) == 20
    for variant in ("use_environment", "use_swap"):
        assert sum(c["perturbation_variant"] == variant for c in contexts) == 20
