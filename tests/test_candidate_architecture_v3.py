"""Candidate and verifier checks adapted to run only inference on synthetic data."""
from dataclasses import replace

import numpy as np
import pytest
import torch

from mode_gate.config import ModeGateConfig
from mode_gate.experiment_contract import label_contract_payload
from mode_gate.gate import TrajectoryCandidateGate
from mode_gate.types import ActionChunkBatch, ControllerRoute, GateContext, TaskSpaceTrajectoryBatch
from mode_gate.verifier import (
    DeployedVerifierPredictor,
    FeatureStandardizer,
    GroundedCapabilityVerifier,
    PlattCalibrator,
    build_verifier_input,
    load_verifier_input,
    save_verifier_artifact,
    save_verifier_input,
)


def evidence(n=40):
    ctx = GateContext('context', np.zeros((24,32,3),dtype=np.uint8),'拿起杯子','stage_1')
    actions = np.random.default_rng(2).normal(0,.1,(n,10,7)).astype(np.float32)
    batch = ActionChunkBatch(actions, [f'c{i}' for i in range(n)],'context',1,'policy','OSC','world')
    class Projector:
        def project(self, batch, ctx):
            positions = np.pad(batch.actions[:,:,:3], ((0,0),(1,0),(0,0)))
            orientations = np.tile([0.,0.,0.,1.],(n,11,1))
            return TaskSpaceTrajectoryBatch(positions, orientations, np.zeros((n,11)),batch.sample_ids)
    return ctx, TrajectoryCandidateGate(ModeGateConfig(sample_count=n), Projector()).analyze(ctx,batch,None)


def input_item(n=40):
    _, ev = evidence(n)
    return build_verifier_input(scene_feature=np.ones(2048), evidence=ev, remaining_budget=50,retry_budget=50,backbone_id='v44-sha')


def test_full_candidates_preserve_ids_actions_time_points():
    _,ev=evidence(64)
    full=ev.planner_candidates()
    assert len(full)==64
    assert full[-1]['candidate_id']=='c63'
    np.testing.assert_array_equal(full[-1]['actions'], ev.action_batch.actions[-1])
    assert np.array(full[-1]['positions']).shape==(11,3)
    assert not hasattr(ev,'modes') and not hasattr(ev,'responsibilities')


def test_no_future_history_and_legacy_feature_rejected(tmp_path):
    with pytest.raises(ValueError,match='later'):
        replace(input_item(),executed_history=np.zeros((1,15)),decision_step=0)
    old=tmp_path/'old.npz'
    np.savez(old,scene_feature=np.ones(2048),mode_ee_features=np.zeros((4,20)))
    with pytest.raises(ValueError,match='legacy'):
        load_verifier_input(old)
    item=input_item(65)
    new=save_verifier_input(tmp_path/'new.npz',item)
    np.testing.assert_array_equal(load_verifier_input(new).candidate_trajectories,item.candidate_trajectories)


@torch.inference_mode()
def test_internal_encoder_permutation_invariant():
    item = input_item()
    model = GroundedCapabilityVerifier().eval()
    permutation = np.random.default_rng(3).permutation(40)
    other = replace(
        item,
        candidate_trajectories=item.candidate_trajectories[permutation],
        candidate_ids=tuple(item.candidate_ids[i] for i in permutation),
    )
    logits = model(item)
    assert logits.shape == (1, 2)
    torch.testing.assert_close(logits, model(other), atol=2e-6, rtol=2e-6)
    assert not any("backbone" in n or "policy" in n for n, _ in model.named_parameters())


def test_argmax_ignores_calibration(tmp_path):
    item = input_item()
    model = GroundedCapabilityVerifier().eval()
    with torch.inference_mode():
        logits = model(item)[0]
        expand = logits.argmax().item() == 1

    # Force the displayed probability to contradict the unmodified model's decision.
    save_verifier_artifact(
        tmp_path,
        model=model,
        standardizer=FeatureStandardizer(),
        calibrator=PlattCalibrator(0.0, -50.0 if expand else 50.0),
        metadata={"label_config": label_contract_payload(), "backbone_id": item.backbone_id},
    )
    prediction = DeployedVerifierPredictor(tmp_path, device="cpu").predict(item)
    assert prediction.route is (ControllerRoute.EXPAND if expand else ControllerRoute.RESTEER)
    assert (prediction.p_expansion > 0.5) != expand
    np.testing.assert_allclose(prediction.logits, logits.numpy(), atol=2e-6, rtol=2e-6)


def test_fkd_diagnostics_preserve_particle_indices(tmp_path):
    from types import SimpleNamespace

    context, sample = evidence()
    diagnostics = {
        "ess_history": [40.0], "ancestor_ids": list(range(40)),
        "ess_ratio": 1.0, "unique_ratio": 1.0, "resample_timesteps": [],
    }
    batch = replace(sample.action_batch, metadata={"sampling_diagnostics": diagnostics})
    projector = SimpleNamespace(project=lambda batch, context: sample.trajectories)
    gate = TrajectoryCandidateGate(ModeGateConfig(), projector)
    result = gate.analyze(context, batch, tmp_path)
    assert len(result.candidates) == 40
    assert tuple(result.sampling_diagnostics.ancestor_ids) == tuple(range(40))
    assert not result.sampling_diagnostics.resample_timesteps
    np.testing.assert_array_equal(result.action_batch.actions, sample.action_batch.actions)
    incomplete = {**diagnostics, "ancestor_ids": list(range(39))}
    with pytest.raises(ValueError, match="cover every candidate"):
        gate.analyze(context, replace(batch, metadata={"sampling_diagnostics": incomplete}), tmp_path)
