"""Resolve the guidance generator independently of the account planner."""
import os


def reward_model(configured=None, *, required=False):
    value = configured if configured is not None else os.environ.get("COPAVE_REWARD_MODEL")
    if value is None and not required:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Set COPAVE_REWARD_MODEL or an explicit reward model for online guidance")
    return value.strip()
