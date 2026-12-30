"""Strict JSON planning through one native, account-authenticated Codex task.

The task itself reasons over the original prompts and images. This is a file
queue, not an API client, nested Codex process, credential bridge or scheduler.
"""
from __future__ import annotations

import base64
import hashlib
import json
import math
from pathlib import Path
import time
from types import SimpleNamespace
from typing import Any
from uuid import uuid4

from .codex_account import validate_visual_review
from .config import validate_planner_setting
from .io_utils import atomic_write_json
from .redaction import redact_text


DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs/planner_account.json"


def _validate_profile(value: dict) -> dict:
    if (not isinstance(value, dict)
            or value.get("schema_version") != "codex-top-level-planner-v1"
            or value.get("auth_mode") != "chatgpt"
            or not isinstance(value.get("planner_thread_id"), str)
            or not value["planner_thread_id"].strip()
            or not isinstance(value.get("queue_root"), str)
            or not Path(value["queue_root"]).is_absolute()):
        raise ValueError("invalid Codex account planner configuration; no provider fallback")
    for key in ("model", "reasoning_effort"):
        validate_planner_setting(key, value.get(key))
    try:
        timeout = float(value.get("timeout_seconds"))
    except (ValueError, TypeError):
        raise ValueError("invalid planner timeout_seconds") from None
    if not math.isfinite(timeout) or timeout <= 0 or isinstance(value["timeout_seconds"], bool):
        raise ValueError("invalid planner timeout_seconds")
    return value


def load_planner_account_config(path: Path = DEFAULT_CONFIG) -> dict:
    if not Path(path).is_file():
        raise FileNotFoundError("Private planner configuration is excluded from this source release.")
    return _validate_profile(json.loads(Path(path).read_text()))


def is_designated_reviewer(identity: object) -> bool:
    """Require an explicit local reviewer. An unconfigured archive cannot approve labels."""
    if not isinstance(identity, str) or not identity.strip():
        return False
    try:
        configured = load_planner_account_config()["planner_thread_id"]
    except FileNotFoundError:
        return False
    return identity == configured


def validate_planner_response(request: dict, response: dict) -> None:
    """Identity, image inspection and JSON contract are checked before commit."""
    for key in ("request_id", "request_sha256", "planner_thread_id", "model", "reasoning_effort", "auth_mode"):
        if response.get(key) != request.get(key):
            raise ValueError(f"planner response {key} mismatch")
    if response.get("error"):
        raise ValueError(f"planner reported an error: {redact_text(str(response['error']))}")
    validate_visual_review(request, response)
    from jsonschema import Draft202012Validator
    Draft202012Validator(request["schema"]).validate(response.get("result"))


class CodexPlannerClient:
    """Compatibility at the structured-output boundary, with truthful provenance."""
    auth_mode = "chatgpt"

    def __init__(self, config: dict | None = None, *, ignore_experiment_pause: bool = False):
        self.config = _validate_profile(dict(config)) if config is not None else load_planner_account_config()
        self.model = self.config["model"]
        self.reasoning_effort = self.config["reasoning_effort"]
        self.queue_root = Path(self.config["queue_root"])
        self.timeout_seconds = float(self.config["timeout_seconds"])
        self.ignore_experiment_pause = ignore_experiment_pause
        self.interactions = self.models = self

    def get(self, *, model: str):
        self._check_model(model)
        return SimpleNamespace(name=model, auth_mode=self.auth_mode)

    def _check_model(self, model: str) -> None:
        if model != self.model:
            raise ValueError("planner model does not match the private account profile")

    def _check_effort(self, effort: str) -> None:
        if effort != self.reasoning_effort:
            raise ValueError("planner reasoning effort does not match the private account profile")

    def create(self, *, model, system_instruction, input, response_format,
               generation_config=None, store=False):
        self._check_model(model)
        del store
        self._check_effort((generation_config or {}).get("thinking_level", self.reasoning_effort))
        texts, images = [], []
        for item in input:
            if item["type"] == "text":
                texts.append(item["text"])
            elif item["type"] == "image":
                images.append((base64.b64decode(item["data"], validate=True), item["mime_type"]))
            else:
                raise ValueError("unsupported planner input")
        return self.request(prompt=system_instruction + "\n\n" + "\n\n".join(texts),
                            schema=response_format["schema"], images=images)

    def generate_content(self, *, model, contents, config):
        self._check_model(model)
        if not isinstance(config, dict):
            raise ValueError("account planning requires a plain JSON output contract")
        self._check_effort(config.get("reasoning_effort", self.reasoning_effort))
        return self.request(prompt="\n\n".join(contents), schema=config["response_json_schema"])

    def request(self, *, prompt: str, schema: dict, images=(), purpose="structured_planning"):
        from jsonschema import Draft202012Validator
        Draft202012Validator.check_schema(schema)
        request_id = uuid4().hex
        folder = self.queue_root / request_id
        folder.mkdir(parents=True)
        image_items = []
        for index, (data, mime) in enumerate(images):
            if mime not in {"image/png", "image/jpeg"}:
                raise ValueError("unsupported planning image MIME type")
            from io import BytesIO
            from PIL import Image
            with Image.open(BytesIO(data)) as im:
                im.verify()
            path = folder / f"image_{index:02d}.{'png' if mime == 'image/png' else 'jpg'}"
            with path.open("xb") as stream:
                stream.write(data)
            image_items.append({"image_id": f"{request_id}:{index}", "path": str(path),
                                "sha256": hashlib.sha256(data).hexdigest(), "mime_type": mime})
        visuals = {"schema_version": "planner-visuals-v1", "images": image_items,
                   "source": "original_planner_inputs", "required_review": "all images"}
        visuals["manifest_sha256"] = hashlib.sha256(json.dumps(visuals, sort_keys=True).encode()).hexdigest()
        value = {"schema_version": "codex-planner-request-v1", "request_id": request_id,
                 "created_at": time.time(), "expires_at": time.time() + self.timeout_seconds,
                 "model": self.model, "reasoning_effort": self.reasoning_effort, "auth_mode": self.auth_mode,
                 "planner_thread_id": self.config["planner_thread_id"], "purpose": purpose,
                 "schema": schema, "prompt": prompt, "visual_observations": visuals}
        value["request_sha256"] = hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()
        atomic_write_json(folder / "request.json", value)
        deadline = time.monotonic() + self.timeout_seconds
        try:
            while not (folder / "response.json").exists():
                output = self.config.get("experiment_output")
                if output and not self.ignore_experiment_pause and any(
                    (Path(output) / name).exists() for name in ("park.request", "stop.request", "supervisor.stop.request")
                ):
                    raise InterruptedError("account planner paused at request boundary")
                if time.monotonic() >= deadline:
                    raise TimeoutError("Codex account planner timed out; no Gemini/API fallback")
                time.sleep(0.25)
            response = json.loads((folder / "response.json").read_text())
            validate_planner_response(value, response)
        except BaseException as exc:
            atomic_write_json(folder / "cancelled.json", {"reason": redact_text(f"{type(exc).__name__}: {exc}")})
            raise
        metadata = {key: value[key] for key in ("model", "reasoning_effort", "auth_mode", "planner_thread_id", "request_sha256", "request_id")}
        metadata.update(request_path=str(folder / "request.json"),
                        visual_review=response.get("visual_review"), provider="codex_account")
        text = json.dumps(response["result"], ensure_ascii=False)
        return SimpleNamespace(text=text, output_text=text, usage_metadata=None,
                               planner_metadata=metadata)


def resolve_planner(client: Any, model: str | None, thinking_level: str | None) -> tuple[Any, str, str]:
    """Bind every planner consumer to one local profile, with optional consistency checks."""
    if client is None:
        client = CodexPlannerClient()
    if isinstance(client, CodexPlannerClient):
        if model is not None:
            client._check_model(model)
        if thinking_level is not None:
            client._check_effort(thinking_level)
        return client, client.model, client.reasoning_effort

    # Explicitly injected test/legacy clients never trigger account or provider discovery.
    if model is None:
        model = getattr(client, "model", "injected")
    if thinking_level is None:
        thinking_level = getattr(client, "reasoning_effort", "medium")
    validate_planner_setting("model", model)
    validate_planner_setting("thinking_level", thinking_level)
    return client, model, thinking_level
