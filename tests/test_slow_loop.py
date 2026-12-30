"""Job ledger checks extracted from the controller suite without starting workers."""

import pytest

from mode_gate.slow_loop import SlowLoopState, SlowLoopStore


def test_slow_loop_rejects_invalid_transitions_and_resumes(tmp_path):
    store = SlowLoopStore(tmp_path)
    job = store.create(active_policy_id="p0", input_hash="h")
    job = store.advance(
        job.job_id, expected_state=SlowLoopState.EXPANSION_TRIGGERED,
        next_state=SlowLoopState.LOOKUP_PENDING, input_hash="h", output_hash="o",
    )
    assert store.current(job.job_id).state is SlowLoopState.LOOKUP_PENDING
    assert store.resumable_jobs()[0].job_id == job.job_id
    annotated = store.annotate(
        job.job_id,
        expected_state=SlowLoopState.LOOKUP_PENDING,
        metadata={"external_artifact": "digest"},
        output_hash="annotated",
    )
    assert annotated.metadata["external_artifact"] == "digest"
    assert store.annotate(
        job.job_id,
        expected_state=SlowLoopState.LOOKUP_PENDING,
        metadata={"external_artifact": "digest"},
    ) == annotated
    with pytest.raises(ValueError, match="immutable"):
        store.annotate(
            job.job_id,
            expected_state=SlowLoopState.LOOKUP_PENDING,
            metadata={"external_artifact": "changed"},
        )
    with pytest.raises(ValueError):
        store.advance(
            job.job_id, expected_state=SlowLoopState.LOOKUP_PENDING,
            next_state=SlowLoopState.DEPLOYED, input_hash="h", output_hash="x",
        )


def test_slow_loop_ticket_reissue_is_append_only_and_requires_zero_demos(tmp_path):
    store = SlowLoopStore(tmp_path / "slow")
    job = store.create(active_policy_id="p0", input_hash="input")
    for state in (
        SlowLoopState.LOOKUP_PENDING,
        SlowLoopState.TICKET_READY,
        SlowLoopState.AWAITING_DEMOS,
    ):
        current = store.current(job.job_id)
        job = store.advance(
            job.job_id,
            expected_state=current.state,
            next_state=state,
            input_hash=current.input_hash,
            output_hash=state.value,
            ticket_id="ticket-old" if state is SlowLoopState.AWAITING_DEMOS else None,
        )

    with pytest.raises(ValueError, match="proof that zero demos were collected"):
        store.advance(
            job.job_id,
            expected_state=SlowLoopState.AWAITING_DEMOS,
            next_state=SlowLoopState.TICKET_READY,
            input_hash=job.input_hash,
            output_hash="invalid-correction",
            metadata={
                "superseded_ticket_id": "ticket-old",
                "ticket_reissue_reason": "invalid coverage",
                "collected_demo_count": 1,
            },
        )

    corrected = store.advance(
        job.job_id,
        expected_state=SlowLoopState.AWAITING_DEMOS,
        next_state=SlowLoopState.TICKET_READY,
        input_hash=job.input_hash,
        output_hash="valid-correction",
        metadata={
            "superseded_ticket_id": "ticket-old",
            "ticket_reissue_reason": "invalid coverage",
            "collected_demo_count": 0,
        },
    )
    reissued = store.advance(
        job.job_id,
        expected_state=SlowLoopState.TICKET_READY,
        next_state=SlowLoopState.AWAITING_DEMOS,
        input_hash=job.input_hash,
        output_hash="new-ticket",
        ticket_id="ticket-new",
    )

    assert corrected.ticket_id == "ticket-old"
    assert reissued.ticket_id == "ticket-new"
    assert reissued.metadata["ticket_reissued_from"] == "ticket-old"
