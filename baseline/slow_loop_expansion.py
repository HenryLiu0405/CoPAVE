"""Always expand with the current main slow loop, then evaluate all seen tasks.

This baseline applies a uniform alpha of 0.8 to every update. It never
queries a planner, collects demonstrations or promotes into a live registry.
"""
import argparse
import csv
from dataclasses import asdict
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

from .config import cpu_environment, load_config
from .io import append_json, digest, read_json, write_json
from .protocol import Protocol
from .reference import verified_reference
from .experiment import task_order
from .slow_loop_metrics import context_identity, summarize_episodes, continual_report

METHOD = "slow_loop_expansion"
REPO = Path(__file__).resolve().parents[1]


def now():
    return datetime.now(timezone.utc).isoformat()


def content_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def source_digest():
    """Pin the active training and composition implementation in each run plan."""
    modules = ("mode_gate/training.py", "mode_gate/checkpoint_math.py", "mode_gate/candidates.py",
               "mode_gate/coft_recovery.py", "baseline/slow_loop_train.py",
               "baseline/slow_loop_expansion.py", "baseline/demonstration_inputs.py")
    return content_hash({name: digest(REPO / name) for name in modules})


def load_settings(path):
    cfg = read_json(path)
    if cfg["schema_version"] != "baseline-slow-loop-expansion-v1" or cfg["method"] != METHOD:
        raise ValueError("wrong slow-loop baseline configuration")
    if cfg["alpha"] != 0.8 or cfg["evaluation_split"] != "fixed_development_probe":
        raise ValueError("this experiment requires alpha=0.8 and fixed development contexts")
    runtime = load_config(overrides=cfg["runtime"])
    if runtime["method"] != METHOD or runtime["batch_size"] != 4 or runtime["gradient_accumulation_steps"] != 8:
        raise ValueError("baseline method or batch contract mismatch")
    if runtime["steps_per_stage"] != 1000 or runtime["execution_horizon"] != 10 or runtime["inference_steps"] != 10:
        raise ValueError("expected 1,000 optimizer steps, 10 executed actions and 10 flow steps")
    root = Path(runtime["output_root"]).resolve()
    if "baseline_runs" not in root.parts or "self_improve" in root.parts or "models" in root.parts:
        raise ValueError("slow-loop baseline output must be independently owned under baseline_runs")
    from .demonstration_inputs import CONTRACT
    if runtime.get("demonstration_contract") != CONTRACT:
        raise ValueError("the corrected demonstration input contract is required")
    if runtime["device"] not in ("cuda:0", "cuda"):
        raise ValueError("set CUDA_VISIBLE_DEVICES to one GPU and use cuda:0")
    if not cfg["replay_sources"]:
        raise ValueError("at least one replay dataset is required")
    runtime["output_root"] = str(root)
    cfg["runtime"] = runtime
    return cfg


def prepare(path):
    from .data import load_task_sources
    from .demonstration_inputs import read_conversion
    from mode_gate.training import CoFTConfig
    cfg = load_settings(path)
    if cfg["training"] != asdict(CoFTConfig()):
        raise ValueError("training recipe differs from the pinned main slow loop")
    runtime = cfg["runtime"]
    protocol = Protocol(runtime["protocol"])
    order = task_order(runtime, protocol)
    variants = [protocol.tasks[k]["perturbation_variant"] for k in order]
    if len(order) != 20 or variants.count("use_environment") != 10 or variants.count("use_swap") != 10:
        raise ValueError("expected ten environment and ten position tasks")
    sources = load_task_sources(cfg["demonstrations"], protocol)
    by_key = {s["task_key"]: s for s in sources}
    if set(by_key) != set(order):
        raise ValueError("demonstrations must cover exactly the selected 20 tasks")
    for source in sources:
        read_conversion(source, runtime)
    root = Path(runtime["output_root"])
    inputs = [runtime["checkpoint"], cfg["v44_reference"], *cfg["replay_sources"].values(),
              *(s["root"] for s in sources)]
    if any(root.is_relative_to(Path(source).resolve()) for source in inputs):
        raise ValueError("output directory overlaps a read-only input")
    contexts = protocol.contexts(cfg["evaluation_split"], runtime["seed"], order)
    if any(sum(c["task_key"] == key for c in contexts) != 2 for key in order):
        raise ValueError("this campaign expects two fixed development contexts per task")
    value = {"schema_version": "baseline-expansion-plan-v1", "method": METHOD,
             "config": cfg, "task_order": order, "protocol_sha256": protocol.digest,
             "sources": [by_key[k] for k in order], "evaluation_contexts": contexts,
             "evaluation_episodes_planned": sum(2 * (i + 1) for i in range(len(order))),
             "source_reference_sha256": source_digest(),
             "demonstrations_sha256": digest(cfg["demonstrations"]),
             "coefficient_selection": "fixed_uniform_0.8_no_selection",
             "stage_advancement": "always_merge_then_evaluate_no_performance_filter"}
    reference = Path(cfg["v44_reference"])
    value["reference_sha256"] = {file: digest(reference / file) for file in ("summary.json", "episodes.jsonl")}
    value["plan_sha256"] = content_hash(value)
    target = root / "plan.json"
    if target.exists() and read_json(target) != value:
        raise ValueError("immutable baseline plan changed; use a new output directory")
    reference_cfg = {**runtime, "split": cfg["evaluation_split"], "reference_run": reference}
    raw_reference, rows = verified_reference(reference_cfg, protocol, contexts, hash_assets=True)
    summary = summarize_episodes(rows, contexts)
    write_json(target, value)
    write_json(root / "v44_reference.json", {**summary, "source": cfg["v44_reference"],
               "base": raw_reference["base"], "protocol_sha256": protocol.digest})
    print(json.dumps({"plan": str(target), "tasks": len(order), "demonstrations": sum(len(s["episodes"]) for s in sources),
                      "evaluation_episodes": value["evaluation_episodes_planned"], "alpha": cfg["alpha"]}), flush=True)
    return cfg, value


def prepare_stage(cfg, plan, index, parent):
    from mode_gate.training import CoFTConfig, prepare_source_catalog, build_lerobot_coft_command
    from mode_gate.checkpoint_math import checkpoint_digest
    root = Path(cfg["runtime"]["output_root"])
    stage = root / f"stage_{index:03d}"
    stage.mkdir(exist_ok=True)
    spec_path = stage / "training_job.json"
    sources = plan["sources"]
    source = sources[index]
    manifest_path = stage / "source_sampler.json"
    if spec_path.exists():
        sampler = read_json(manifest_path)
        if sampler["manifest_sha256"] != content_hash({k: v for k, v in sampler.items() if k != "manifest_sha256"}):
            raise ValueError("the stage sampler changed")
    else:
        sampler = prepare_source_catalog(catalog_root=stage / "catalog", manifest_path=manifest_path,
                  new_datasets={source["repo_id"]: Path(source["root"])},
                  old_ticket_datasets={s["repo_id"]: Path(s["root"]) for s in sources[:index]},
                  replay_datasets={k: Path(v) for k, v in cfg["replay_sources"].items()},
                  seed=cfg["runtime"]["seed"], config=CoFTConfig())
        sampler.update(baseline_task_sources=sources[:index + 1], baseline_runtime=cfg["runtime"],
                       baseline_plan_sha256=plan["plan_sha256"], baseline_stage=index)
        sampler["manifest_sha256"] = content_hash({k: v for k, v in sampler.items() if k != "manifest_sha256"})
        write_json(manifest_path, sampler)
    command = build_lerobot_coft_command(python_executable=Path(sys.executable),
              parent_checkpoint=Path(parent["checkpoint_path"]), dataset_root=stage / "catalog",
              dataset_repo_id=source["repo_id"], dataset_repo_ids=sampler["repo_ids"],
              source_sampler_manifest=manifest_path, output_dir=stage / "training_output",
              seed=cfg["runtime"]["seed"], tokenizer_path=Path(cfg["runtime"]["tokenizer"]), config=CoFTConfig())
    command = ["baseline.slow_loop_train" if x == "lerobot.scripts.lerobot_train" else x for x in command]
    spec = {"schema_version": "baseline-expansion-training-job-v1", "stage": index,
            "task_key": source["task_key"], "parent": parent,
            "parent_checkpoint_digest": checkpoint_digest(Path(parent["checkpoint_path"])),
            "plan_sha256": plan["plan_sha256"], "source_manifest_sha256": sampler["manifest_sha256"],
            "command": command,
            "expected_checkpoint": str(stage / "training_output/checkpoints/001000/pretrained_model")}
    # Rebuild the command from trusted settings even on a resumed stage.
    if spec_path.exists():
        if spec != read_json(spec_path):
            raise ValueError("existing stage differs from the training plan")
    else:
        write_json(spec_path, spec)
    return stage, spec


def merge_stage(cfg, plan, index):
    from mode_gate.checkpoint_math import (
        CheckpointView, parameter_group, checkpoint_digest, extract_full_delta, verify_full_delta_reconstruction)
    from mode_gate.candidates import DeltaLineageEntry, compose_expansion_candidates
    from mode_gate.coft_recovery import checkpoint_complete
    root = Path(cfg["runtime"]["output_root"])
    stage = root / f"stage_{index:03d}"
    spec = read_json(stage / "training_job.json")
    if spec["stage"] != index or spec["plan_sha256"] != plan["plan_sha256"]:
        raise ValueError("training spec belongs to another stage or run")
    output = stage / "merge.json"
    if output.exists():
        merged = read_json(output)
        if merged["plan_sha256"] != plan["plan_sha256"] or checkpoint_digest(Path(merged["checkpoint_path"])) != merged["checkpoint_digest"]:
            raise ValueError("completed merge identity changed")
        return merged
    ft = Path(spec["expected_checkpoint"])
    if not checkpoint_complete(ft.parent, source_manifest=stage / "source_sampler.json", expected_step=1000):
        raise ValueError("full 1000-step committed training checkpoint required before merging")
    parent = Path(spec["parent"]["checkpoint_path"])
    if checkpoint_digest(parent) != spec["parent_checkpoint_digest"]:
        raise ValueError("parent changed during training")
    delta = stage / "delta"
    if not delta.exists():
        extract_full_delta(parent, ft, delta, parent_policy_id=spec["parent"]["policy_id"])
    reconstruction = verify_full_delta_reconstruction(parent, delta, ft)
    import torch
    changes = {group: 0 for group in ("vision", "language", "action")}
    with CheckpointView(delta) as view:
        for key in view.keys:
            tensor = view.tensor(key)
            if not torch.isfinite(tensor).all():
                raise ValueError(f"non-finite trained delta: {key}")
            changes[parameter_group(key)] += int(torch.count_nonzero(tensor))
    if not sum(changes.values()):
        raise ValueError("SFT produced no parameter change")
    lineage = [] if index == 0 else read_json(root / f"stage_{index - 1:03d}/merge.json")["lineage"]
    grid = compose_expansion_candidates(theta0_checkpoint=Path(cfg["runtime"]["checkpoint"]),
           parent_policy_id=spec["parent"]["policy_id"],
           accepted_lineage=[DeltaLineageEntry(**entry) for entry in lineage],
           new_delta_id=f"baseline_delta_{index:03d}", new_delta_path=delta,
           output_root=stage / "merged", alpha_l_values=[cfg["alpha"]])
    if len(grid["candidates"]) != 1:
        raise ValueError("fixed coefficient must produce exactly one candidate")
    candidate = grid["candidates"][0]
    details = read_json(Path(candidate["checkpoint_path"]) / "candidate.json")
    if candidate["alpha_map"] != {k: 0.8 for k in ("vision", "language", "action")}:
        raise ValueError("merge coefficient mismatch")
    # Normalizers/tokenizer settings remain those of the initial v44.
    base = Path(cfg["runtime"]["checkpoint"])
    support = {p.name: digest(p) for p in base.iterdir() if p.name.startswith(("policy_preprocessor", "policy_postprocessor"))}
    for name, value in support.items():
        if digest(Path(candidate["checkpoint_path"]) / name) != value:
            raise ValueError("merged policy changed the v44 normalization processors")
    result = {**candidate, "lineage": details["lineage"], "stage": index,
              "task_key": plan["task_order"][index], "plan_sha256": plan["plan_sha256"],
              "training_steps": 1000, "reconstruction": reconstruction,
              "changed_parameters_by_group": changes,
              "normalization_sha256": support, "merged_at": now()}
    write_json(output, result)
    return result


def evaluate_stage(cfg, plan, index):
    from .pi05 import Pi05Runtime
    from .rollout import episode
    from mode_gate.checkpoint_math import checkpoint_digest
    root = Path(cfg["runtime"]["output_root"])
    stage = root / f"stage_{index:03d}"
    merged = read_json(stage / "merge.json")
    path = Path(merged["checkpoint_path"])
    if merged["plan_sha256"] != plan["plan_sha256"] or checkpoint_digest(path) != merged["checkpoint_digest"]:
        raise ValueError("evaluation checkpoint differs from the merged stage")
    output = stage / "evaluation"
    output.mkdir(exist_ok=True)
    keys = plan["task_order"][:index + 1]
    contexts = [c for c in plan["evaluation_contexts"] if c["task_key"] in keys]
    identity = {"plan_sha256": plan["plan_sha256"], "checkpoint_digest": merged["checkpoint_digest"],
                "stage": index, "contexts": contexts}
    identity_path = output / "identity.json"
    if identity_path.exists() and read_json(identity_path) != identity:
        raise ValueError("evaluation resume has another model or context plan")
    write_json(identity_path, identity)
    records = output / "episodes.jsonl"
    rows = [json.loads(x) for x in records.read_text().splitlines() if x.strip()] if records.exists() else []
    if [context_identity(x["context"]) for x in rows] != [context_identity(c) for c in contexts[:len(rows)]] or len(rows) > len(contexts):
        raise ValueError("evaluation resume is not an exact prefix of fixed contexts")
    if len(rows) < len(contexts):
        runtime = Pi05Runtime({**cfg["runtime"], "checkpoint": str(path)}, hash_weights=False)
        for context in contexts[len(rows):]:
            summary, _ = episode(runtime, cfg["runtime"], context)
            append_json(records, summary)
            rows.append(summary)
            write_json(output / "progress.json", {"stage": index, "episodes_completed": len(rows),
                       "episodes_planned": len(contexts), "successes": sum(x["success"] for x in rows),
                       "current_task": context["task_key"], "updated_at": now()})
            print(f"stage {index + 1}: evaluation {len(rows)}/{len(contexts)} success={summary['success']}", flush=True)
    summary = {**summarize_episodes(rows, contexts), "schema_version": "baseline-evaluation-v1",
               "method": METHOD, "stage": index, "tasks_learned": index + 1,
               "checkpoint_path": str(path), "checkpoint_digest": merged["checkpoint_digest"],
               "plan_sha256": plan["plan_sha256"], "protocol_sha256": plan["protocol_sha256"],
               "split": cfg["evaluation_split"], "metric_role": "development_heldout",
               "evaluation_controls_training": False, "completed_at": now()}
    write_json(output / "summary.json", summary)


def update_matrix(cfg, plan):
    root = Path(cfg["runtime"]["output_root"])
    summaries = []
    for i in range(len(plan["task_order"])):
        p = root / f"stage_{i:03d}/evaluation/summary.json"
        if not p.exists():
            break
        summary = read_json(p)
        if summary["stage"] != i or summary["plan_sha256"] != plan["plan_sha256"]:
            raise ValueError("evaluation belongs to another stage or plan")
        summaries.append(summary)
    report = continual_report(plan["task_order"], summaries, read_json(root / "v44_reference.json"))
    write_json(root / "continual_metrics.json", report)
    temporary = root / "success_matrix.csv.partial"
    with temporary.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["tasks_learned", *plan["task_order"]])
        writer.writerow([0, *report["v44_reference"]])
        for i, row in enumerate(report["matrix"], 1):
            writer.writerow([i, *["" if x is None else x for x in row]])
    os.replace(temporary, root / "success_matrix.csv")
    return report


def run(path):
    """Train and evaluate in separate processes to release GPU memory between stages."""
    from .resources import isolated_device
    from mode_gate.coft_recovery import checkpoint_complete

    cfg, plan = prepare(path)
    root = Path(cfg["runtime"]["output_root"])
    env = dict(os.environ)
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(REPO), env.get("PYTHONPATH"))))

    with (root / "controller.lock").open("a+") as lock, isolated_device(cfg["runtime"]):
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        env["CUDA_VISIBLE_DEVICES"] = os.environ["CUDA_VISIBLE_DEVICES"]
        parent = {"policy_id": "pi05_v44", "checkpoint_path": cfg["runtime"]["checkpoint"]}
        for index, task in enumerate(plan["task_order"]):
            print(f"Stage {index + 1} of {len(plan['task_order'])}: {task}", flush=True)
            stage, spec = prepare_stage(cfg, plan, index, parent)
            if not (stage / "merge.json").exists():
                final = Path(spec["expected_checkpoint"]).parent
                if not checkpoint_complete(final, source_manifest=stage / "source_sampler.json", expected_step=1000):
                    subprocess.run(spec["command"], env=env, check=True)
            merged = merge_stage(cfg, plan, index)
            if not (stage / "evaluation/summary.json").exists():
                subprocess.run([sys.executable, "-m", "baseline.slow_loop_expansion", "evaluate",
                                "--config", str(path), "--stage", str(index)], env=env, check=True)
            parent = {key: merged[key] for key in ("policy_id", "checkpoint_path")}
            update_matrix(cfg, plan)


def main():
    cpu_environment()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "run", "merge", "evaluate"))
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--stage", type=int, help="Zero-based stage for merge or evaluate")
    args = parser.parse_args()
    if args.command in ("prepare", "run"):
        if args.stage is not None:
            parser.error("--stage is only valid with merge or evaluate")
        (prepare if args.command == "prepare" else run)(args.config.resolve())
        return
    cfg = load_settings(args.config)
    plan = read_json(Path(cfg["runtime"]["output_root"]) / "plan.json")
    if (plan["config"] != cfg or plan["source_reference_sha256"] != source_digest()
            or plan["plan_sha256"] != content_hash({k: v for k, v in plan.items() if k != "plan_sha256"})
            or args.stage is None or not 0 <= args.stage < len(plan["task_order"])):
        raise ValueError("worker configuration, source or stage differs from frozen plan")
    if args.command == "merge":
        merge_stage(cfg, plan, args.stage)
    else:
        visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
        if not visible or "," in visible:
            raise ValueError("set CUDA_VISIBLE_DEVICES to one GPU for evaluation")
        evaluate_stage(cfg, plan, args.stage)
        update_matrix(cfg, plan)


if __name__ == "__main__":
    main()
