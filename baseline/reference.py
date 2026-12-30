"""Shared raw v44 reference checks for the paired VLS and fixed slow-loop evaluations."""
import json
from pathlib import Path

from .io import digest, read_json
from .scope import scope_identity


def verified_reference(cfg, protocol, contexts, *, hash_assets=False):
    """Reject partial runs and mismatched checkpoints, tasks, order, seeds or splits."""
    root = Path(cfg["reference_run"])
    summary = read_json(root / "summary.json")
    rows = [json.loads(line) for line in (root / "episodes.jsonl").read_text().splitlines() if line.strip()]
    if (not contexts or summary["method"] != "pi05_v44" or summary["artifact"] is not None
            or summary["split"] != cfg["split"] or summary["protocol_sha256"] != protocol.digest
            or summary["seed"] != cfg["seed"] or summary["episodes"] != len(contexts)
            or summary.get("partial_development_check") or summary["experiment_scope"] != scope_identity(cfg)
            or [row["context"] for row in rows] != contexts
            or any(type(row["success"]) is not bool or row.get("valid", True) is not True for row in rows)):
        raise ValueError("raw v44 reference is not the exact paired development evaluation")
    success_rate = sum(row["success"] for row in rows) / len(rows)
    if summary["micro_success"] != success_rate:
        raise ValueError("reference success rate differs from recorded native outcomes")
    if Path(cfg["checkpoint"]).resolve() != Path(summary["base"]["checkpoint"]).resolve():
        raise ValueError("checkpoint differs from raw v44 reference")
    if hash_assets:
        for key, directory in (("files", "checkpoint"), ("tokenizer_files", "tokenizer")):
            checks = summary["base"][key]
            if not checks or (key == "files" and not any(k.endswith(".safetensors") for k in checks)):
                raise ValueError("missing reference asset hashes")
            for name, expected in checks.items():
                if Path(name).name != name or digest(Path(cfg[directory]) / name) != expected:
                    raise ValueError(f"v44 asset changed: {name}")
    return summary, rows
