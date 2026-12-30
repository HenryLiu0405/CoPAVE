"""Integrity checks for the observation preprocessing contract."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from baseline.config import load_config
from baseline.demonstration_inputs import CONTRACT, MARKER, PolicyInputDataset, checked_training_batch
from baseline.io import digest, write_json


def fixture_source(tmp_path):
    raw_root = tmp_path / "raw"
    write_json(raw_root / "meta/info.json", {"total_frames": 2})
    states = np.array([[.1, .2, .3, 3., .02, .01, .04, -.04],
                       [.4, .5, .6, 2.9, .03, .02, .01, -.01]], dtype=np.float32)
    path = tmp_path / "state.npy"
    np.save(path, states)
    manifest = tmp_path / "manifest.json"
    write_json(manifest, {"contract": CONTRACT, "task_key": "task", "source_curation_sha256": "curation",
                         "raw_root": str(raw_root.resolve()), "height": 2, "width": 2,
                         "source_info_sha256": digest(raw_root / "meta/info.json"), "validation": {"passed": True},
                         "episodes": [{"episode_index": 9, "frames": 2, "states_path": str(path), "states_sha256": digest(path)}]})
    source = {"root": str(raw_root), "task_key": "task", "source_curation_sha256": "curation", "episodes": [9],
              "policy_input": {"contract": CONTRACT, "manifest": str(manifest), "sha256": digest(manifest)}}
    cfg = load_config(overrides={"demonstration_contract": CONTRACT, "observation_height": 2, "observation_width": 2})
    return source, cfg, states


def test_refuses_old_sources_modified_sidecars_and_unconverted_batches(tmp_path):
    source, cfg, _ = fixture_source(tmp_path)
    with pytest.raises(ValueError, match="lacks a verified"):
        PolicyInputDataset([{}, {}], {k: v for k, v in source.items() if k != "policy_input"}, cfg)
    with pytest.raises(ValueError, match="uncorrected"):
        from baseline.data import latent_batch
        latent_batch([{"input_contract": None}], "cpu", "v44")
    for marker in (None, "old", [CONTRACT, "old"]):
        with pytest.raises(ValueError, match="unconverted"):
            checked_training_batch({MARKER: marker}, cfg)
    assert checked_training_batch({MARKER: [CONTRACT], "task": ["a"]}, cfg) == {"task": ["a"]}
    (tmp_path / "state.npy").write_bytes(b"changed")
    with pytest.raises(ValueError, match="sidecar checksum"):
        PolicyInputDataset([{}, {}], source, cfg)


def test_corrected_run_refuses_checkpoint_trained_on_old_inputs(tmp_path):
    from baseline.artifacts import save_stage, load_stage
    runtime, protocol = SimpleNamespace(identity={"sha256": "v44"}), SimpleNamespace(digest="protocol")
    method = SimpleNamespace(stages=["a"], state=lambda: {"weights": torch.ones(2)}, restore=lambda _: None)
    cfg = load_config()
    old = save_stage(tmp_path, 0, method, runtime, protocol, cfg)
    with pytest.raises(ValueError, match="restart from v44"):
        load_stage(old, runtime, protocol, method, {**cfg, "demonstration_contract": CONTRACT})
