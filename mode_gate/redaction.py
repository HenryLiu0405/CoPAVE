"""Sanitize diagnostic copies only. Queue messages and signed evidence need their original values."""
from __future__ import annotations

from collections.abc import Mapping
import logging
import os
import re

MASK = "[REDACTED]"
# Require a complete key or a delimited suffix. In particular, keep tokenizer_path,
# max_completion_tokens, policy hashes and experiment context IDs intact.
_FIELD = (
    r"(?:api[ _-]?key|access[_-]?key(?:[_-]?id)?|private[_-]?key|secret(?:[_-]?key)?|"
    r"(?:access|auth|refresh)?token|password|passwd|authorization|cookie|credentials?|base[_-]?url|endpoint|"
    r"thread[_-]?id|queue[_-]?root|request[_-]?path|experiment[_-]?output|"
    r"host(?:name)?|repo[_-]?root)"
)
_SENSITIVE = re.compile(rf"(?:^|[_-]){_FIELD}$", re.I)
# Exceptions often contain a header, a Hydra override or a fragment of a dict.
_ASSIGNMENT = re.compile(
    rf"""(?P<label>(?<![\w-])(?:--)?(?:[\w-]+[_-])?{_FIELD}["']?[ \t]*[:=][ \t]*"""
    rf"""|--(?:[\w-]+[_-])?{_FIELD}[ \t]+)"""
    r"""(?:(?:Bearer|Basic)[ \t]+)?"""
    r"""(?:\[REDACTED\]|"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|[^\s,;}\]]+)""", re.I,
)
_AUTH = re.compile(r"""\b(Bearer|Basic)[ \t]+(?:\[REDACTED\]|[^\s,;"'}\]]+)""", re.I)
_URL = re.compile(r"""(?:https?|wss?|s3|gs)://[^\s"'<>]+""", re.I)
_TOKEN = re.compile(r"(?<!\w)(?:sk-|hf_|gh[pousr]_|github_pat_|AIza)[\w-]{12,}")
_HOME = re.compile(r"/(Users|home)/[^/\\\s\"']+")
_SECRET_ENV = ("OPENAI_API_KEY", "AZURE_OPENAI_API_KEY", "AZURE_OPENAI_BASE_URL",
               "OPENAI_BASE_URL", "GOOGLE_API_KEY", "GEMINI_API_KEY", "HF_TOKEN")


def redact_text(text: str) -> str:
    """Scrub rendered log messages, including unlabelled provider secrets."""
    text = _URL.sub(MASK, text)
    for name in _SECRET_ENV:
        value = os.environ.get(name)
        if value and len(value) >= 6:
            text = text.replace(value, MASK)
    text = _ASSIGNMENT.sub(lambda m: m["label"] + MASK, text)
    text = _AUTH.sub(r"\1 " + MASK, text)
    text = _TOKEN.sub(MASK, text)
    return _HOME.sub(r"/\1/" + MASK, text)


def redact_for_log(value):
    """Return a separate JSON-compatible snapshot without modifying the live config."""
    if isinstance(value, Mapping):
        return {
            key: MASK if item is not None and _SENSITIVE.search(str(key)) else redact_for_log(item)
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [redact_for_log(item) for item in value]
    if isinstance(value, (str, os.PathLike)):
        return redact_text(str(value))
    return value


def planner_summary(profile: Mapping) -> dict:
    """Only publish known configuration fields, even if a private profile grows."""
    fields = ("schema_version", "auth_mode", "model", "reasoning_effort", "timeout_seconds")
    return redact_for_log({key: profile[key] for key in fields if key in profile})


class RedactingFormatter(logging.Formatter):
    def format(self, record):
        # Format first so arguments and tracebacks pass through the same filter.
        return redact_text(super().format(record))


class RedactingStream:
    """Collect split print() writes before filtering the line for an executor log."""

    def __init__(self, stream):
        self.stream = stream
        self.pending = ""

    def __getattr__(self, name):
        return getattr(self.stream, name)

    def write(self, text):
        self.pending += text
        if "\n" in self.pending:
            lines, self.pending = self.pending.rsplit("\n", 1)
            self.stream.write(redact_text(lines) + "\n")
        return len(text)

    def flush(self):
        if self.pending:
            self.stream.write(redact_text(self.pending))
            self.pending = ""
        self.stream.flush()
