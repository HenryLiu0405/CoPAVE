"""Check that missing local configuration cannot authorize label review."""
from mode_gate import planner_account


def test_no_review_when_planner_config_is_missing(monkeypatch, tmp_path):
    loader = planner_account.load_planner_account_config
    monkeypatch.setattr(planner_account, "load_planner_account_config",
                        lambda: loader(tmp_path / "missing.json"))
    assert not planner_account.is_designated_reviewer("reviewer")


def test_only_the_configured_reviewer_can_approve(monkeypatch):
    monkeypatch.setattr(planner_account, "load_planner_account_config",
                        lambda: {"planner_thread_id": "reviewer"})
    assert planner_account.is_designated_reviewer("reviewer")
    for invalid in (None, "", " ", "other", "reviewer "):
        assert not planner_account.is_designated_reviewer(invalid)
