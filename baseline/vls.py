"""Paired frozen-v44 VLS evaluation on the fixed development probes.

This port uses CoPAVE's reward loader and keeps stage 1 active throughout.
Historical measurements used external stage recognition. Keep scores separate.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import time

from mode_gate.redaction import redact_for_log
from vlm_query.settings import reward_model

from .config import cpu_environment
from .experiment import task_order
from .io import append_json, digest, read_json, safe_output, seed_all, write_json
from .protocol import Protocol
from .reference import verified_reference
from .scope import scope_identity

PROJECT = Path(__file__).resolve().parents[1]
DEFAULT = PROJECT / "baseline/configs/vls.json"


def load_settings(path):
    cfg = read_json(path)
    if cfg.keys() != read_json(DEFAULT).keys():
        raise ValueError("VLS configuration keys must match baseline/configs/vls.json")
    if cfg["method"] != "v44_vls" or cfg["variant"] != "copave_fixed_stage_1":
        raise ValueError("expected the independent frozen-v44 fixed-stage VLS baseline")
    if cfg["split"] != "fixed_development_probe":
        raise ValueError("only fixed development probes are supported")
    if not cfg["task_selection"]:
        raise ValueError("a frozen task selection is required")
    if not 1 <= cfg["execution_horizon"] <= 50 or min(cfg["sample_count"], cfg["inference_steps"]) < 1:
        raise ValueError("invalid VLS sampling budget")
    return cfg


def build_runtime_config(cfg, context, output):
    """Read only the public rollout settings. Keep learning and planning disabled."""
    import yaml

    def settings(name):
        return yaml.safe_load((PROJECT / "configs" / name).read_text())

    main = settings("config.yaml")["main"]
    environment = settings("backend/libero.yaml")["libero"]
    perception = settings("perception.yaml")
    main.update(
        episode_num=1, output_dir=str(output), env_seed=context["seed"],
        policy_seed=context.get("policy_seed", context["seed"]), init_state_id=context["init_state_id"],
        max_episode_steps=cfg["max_episode_steps"], use_guidance=True, fail_on_episode_error=True,
        use_vlm_stage_recognition=False, planner_steering_enabled=False, debug_draw_trajectory=False,
        sample_batch_size=cfg["sample_count"], guide_scale=cfg["guide_scale"],
        diversity_scale=cfg["diversity_scale"], cached_functions_dir=None,
    )
    if cfg["cached_guidance_root"]:
        cache = Path(cfg["cached_guidance_root"]) / output.name
        if read_json(cache / "context.json") != context:
            raise ValueError("cached guidance belongs to a different episode")
        main["cached_functions_dir"] = str(cache.resolve())
    environment.update(
        suite_name=context["runtime_suite"], task_id=context["task_index"],
        task_ids_filter=[context["task_index"]], init_states=True, auto_reset=False,
        auto_apply_perturbations=False, task_guide_scales=[cfg["guide_scale"]] * (context["task_index"] + 1),
    )
    for key in ("max_episode_steps", "num_steps_wait", "observation_width",
                "observation_height", "render_gpu_device_id"):
        environment[key] = cfg[key]
    perception["gemini_grounding"] = {"enabled": False}
    perception["gemini"] = {}
    perception["vlm_agent"]["model"] = reward_model(cfg["reward_model"])
    perception["keypoint_detector"].update(device=cfg["device"], seed=context["seed"])
    policy = {"pretrained_path": cfg["checkpoint"], "tokenizer_path": cfg["tokenizer"],
              "num_inference_steps": cfg["inference_steps"], "action_chunk_horizon": cfg["execution_horizon"]}
    return {"device": cfg["device"], "seed": context["seed"], "main": main,
            "backend": {"backend": "libero", "libero": environment},
            "policy": {"type": "pi05", "pi05": policy}, "perception": perception,
            "mode_gate": {"enabled": False, "auto_start_expansion_worker": False}}


def summarize(rows, cfg, protocol, reference, paired_rows):
    if [r["context"] for r in rows] != [r["context"] for r in paired_rows[:len(rows)]]:
        raise ValueError("episode results are not a unique ordered prefix of the reference")
    if any(r.get("valid") is not True or type(r["success"]) is not bool for r in rows):
        raise ValueError("aborted/invalid episodes cannot be scored as failures")
    per_task, per_variant = defaultdict(list), defaultdict(list)
    for row in rows:
        per_task[row["context"]["task_key"]].append(int(row["success"]))
        per_variant[row["context"]["perturbation_variant"]].append(int(row["success"]))
    rates = {k: sum(v) / len(v) for k, v in per_task.items()}
    comparisons = defaultdict(int)
    for row, raw in zip(rows, paired_rows):
        comparisons[f"v44_{int(raw['success'])}_vls_{int(row['success'])}"] += 1
    return {
        "schema_version": "baseline-evaluation-v1", "method": "v44_vls", "artifact": None,
        "variant": cfg["variant"], "reward_model": cfg["reward_model"] if not cfg["cached_guidance_root"] else None,
        "base": reference["base"], "protocol_sha256": protocol.digest, "experiment_scope": scope_identity(cfg),
        "split": cfg["split"], "metric_role": "development_heldout", "seed": cfg["seed"],
        "episodes": len(rows), "episodes_planned": len(paired_rows), "successes": sum(r["success"] for r in rows),
        "micro_success": sum(r["success"] for r in rows) / len(rows) if rows else None,
        "macro_success": sum(rates.values()) / len(rates) if rates else None,
        "per_task_success": rates,
        "per_variant": {k: {"successes": sum(v), "episodes": len(v), "success_rate": sum(v) / len(v)}
                        for k, v in per_variant.items()},
        "environment_steps": sum(r["steps"] for r in rows), "seconds": sum(r["seconds"] for r in rows),
        "interventions": sum(r["interventions"] for r in rows),
        "paired_outcomes": dict(comparisons),
        "partial_development_check": len(rows) != len(paired_rows), "updated_at": datetime.now(timezone.utc).isoformat(),
    }


def execute_episode(cfg, context, output):
    """Use the same policy and simulator as the CoPAVE rollout entry point."""
    from omegaconf import OmegaConf
    from main import Main
    from .environment import reset_environment, simulator_status, use_perturbed_instruction

    runtime = build_runtime_config(cfg, context, output)
    write_json(output / "context.json", context)
    write_json(output / "config.json", redact_for_log(runtime))
    start = time.monotonic()
    progress = {"steps": 0, "chunks": 0, "interventions": 0}
    seed_all(context["seed"])
    app = Main(OmegaConf.create(runtime))
    original_step = app.adapter.step
    original_select = app.policy.select_action
    try:
        if app.mode_aware_runtime is not None or app.mode_gate_controller is not None:
            raise RuntimeError("frozen VLS must not initialize a learning controller")
        if app.gemini_stage_recognizer is not None or app.use_gemini:
            raise RuntimeError("fixed-stage VLS must not initialize online planning")
        app.policy.eval().requires_grad_(False)
        versions = {n: p._version for n, p in app.policy.named_parameters()}
        app.success_count = 0
        app.policy.reset()
        app.video_recorder.clear()
        use_perturbed_instruction(app.adapter, context)
        provenance = reset_environment(app.adapter, context)
        app.perform_task_for_episode(str(output))
        if not app.guidance_fns.get(1):
            raise RuntimeError("missing first-stage guidance")
        write_json(output / "guidance_manifest.json", {
            "files": {p.name: digest(p) for p in Path(app.guidance_functions_dir).glob("stage*_guidance.txt")},
            "selected_stage": 1, "cached": bool(cfg["cached_guidance_root"]),
        })
        final_info = {}

        def step(action):
            nonlocal final_info
            observation, reward, terminated, truncated, info = original_step(action)
            state = simulator_status(app.adapter)
            success = bool(info.get("success", info.get("is_success", False)))
            timeout = bool(state["done"] or truncated) and not success
            final_info = {**info, "success": success, "terminated": bool(terminated), "simulator_timestep": state["timestep"],
                          "simulator_horizon": state["horizon"], "TimeLimit.truncated": timeout}
            progress["steps"] += 1
            append_json(output / "actions.jsonl", {"step": progress["steps"],
                        "action": action.detach().cpu().tolist(), "success": success,
                        "simulator_timestep": state["timestep"]})
            return observation, reward, terminated, bool(truncated or timeout), final_info

        def select(*args, **kwargs):
            kwargs["verbose"] = False
            result = original_select(*args, **kwargs)
            if kwargs.get("generate_new_chunk"):
                progress["chunks"] += 1
                guided = bool(kwargs.get("use_guidance") and kwargs.get("guidance_fns"))
                progress["interventions"] += int(guided)
                append_json(output / "chunks.jsonl", {"chunk": progress["chunks"],
                            "step": progress["steps"], "steering": guided,
                            "stage": kwargs["current_stage"], "guide_scale": kwargs["guide_scale"]})
            return result

        app.adapter.step, app.policy.select_action = step, select
        # Reset the policy RNG after reward preparation to match the raw v44 episode.
        seed_all(context.get("policy_seed", context["seed"]))
        app._run_episode(0, str(output))
        if not final_info or not (final_info["success"] or final_info["terminated"] or final_info["TimeLimit.truncated"]):
            raise RuntimeError("episode stopped before a native terminal outcome or timeout")
        if versions != {n: p._version for n, p in app.policy.named_parameters()}:
            raise RuntimeError("frozen VLS changed policy parameters during evaluation")
        reason = "simulator_horizon" if final_info["TimeLimit.truncated"] else "terminated"
        return {**progress, "context": context, "success": final_info["success"], "valid": True,
                "environment": provenance, "seconds": time.monotonic() - start, "weights_frozen": True,
                "termination_reason": "success" if final_info["success"] else reason,
                "simulator_timestep": final_info["simulator_timestep"],
                "simulator_horizon": final_info["simulator_horizon"]}
    finally:
        app.adapter.step, app.policy.select_action = original_step, original_select
        try:
            app.adapter.close()
        finally:
            if app.vlm_agent.client is not None:
                app.vlm_agent.client.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("plan", "evaluate"))
    parser.add_argument("--config", type=Path, default=DEFAULT)
    parser.add_argument("--run-name", help="New output directory name under output_root")
    args = parser.parse_args(argv)
    if args.command == "evaluate" and not args.run_name:
        parser.error("evaluate requires --run-name")
    cfg = load_settings(args.config)
    protocol = Protocol(cfg["protocol"])
    tasks = task_order(cfg, protocol)
    contexts = protocol.contexts(cfg["split"], cfg["seed"], tasks)
    if args.command == "plan":
        reference = None
        if Path(cfg["reference_run"]).exists():
            reference, _ = verified_reference(cfg, protocol, contexts)
        print(json.dumps({"method": cfg["method"], "variant": cfg["variant"],
                          "tasks": len(tasks), "episodes": len(contexts), "sample_count": cfg["sample_count"],
                          "reference_run": cfg["reference_run"], "reference_checked": reference is not None,
                          "reference_success": reference["micro_success"] if reference else None,
                          "scope": scope_identity(cfg)}, indent=2))
        return

    if not cfg["cached_guidance_root"]:
        try:
            from dotenv import load_dotenv
        except ImportError:
            pass
        else:
            load_dotenv(PROJECT / ".env", override=False)
        cfg["reward_model"] = reward_model(cfg["reward_model"], required=True)
    reference, paired = verified_reference(cfg, protocol, contexts, hash_assets=True)
    cpu_environment()
    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
    os.environ.pop("MUJOCO_EGL_DEVICE_ID", None)
    inputs = [cfg[k] for k in ("reference_run", "checkpoint", "tokenizer", "cached_guidance_root") if cfg[k]]
    output = safe_output(cfg["output_root"], args.run_name, inputs=inputs)
    write_json(output / "config.json", redact_for_log(cfg))
    rows = []
    for index, context in enumerate(contexts, 1):
        row = execute_episode(cfg, context, output / f"episode_{index:03d}")
        rows.append(row)
        summary = summarize(rows, cfg, protocol, reference, paired)
        append_json(output / "episodes.jsonl", row)
        write_json(output / "summary.json", summary)
        print(f"VLS {index}/{len(contexts)} success={row['success']} steps={row['steps']}", flush=True)


if __name__ == "__main__":
    main()
