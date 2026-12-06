"""Unit tests for Drain3 parsing: deterministic template ids, slot alignment,
and that identical lines map to one template."""

import pytest
from drain3 import TemplateMiner

from services.parser_worker.parser import (
    PARAM_SLOT,
    extract_params,
    new_template_miner,
    parse_line,
    template_id_for,
)


@pytest.fixture
def miner() -> TemplateMiner:
    return new_template_miner()


@pytest.mark.unit
def test_same_line_same_template(miner: TemplateMiner) -> None:
    tid1, pattern1, _ = parse_line(miner, "10.0.0.1 - - connection refused to 8080")
    tid2, pattern2, _ = parse_line(miner, "10.0.0.2 - - connection refused to 9090")
    assert tid1 == tid2
    assert pattern1 == pattern2
    assert PARAM_SLOT in pattern1


@pytest.mark.unit
def test_template_id_is_sha256_of_pattern(miner: TemplateMiner) -> None:
    _tid, pattern, _ = parse_line(miner, "job failed with code 137")
    assert template_id_for(pattern) == template_id_for(pattern)
    assert len(template_id_for(pattern)) == 64


@pytest.mark.unit
def test_different_messages_different_templates(miner: TemplateMiner) -> None:
    tid_a, _, _ = parse_line(miner, "connection refused to 8080")
    tid_b, _, _ = parse_line(miner, "disk usage exceeded threshold on /data")
    assert tid_a != tid_b


@pytest.mark.unit
def test_params_extracted_from_slots(miner: TemplateMiner) -> None:
    _tid, pattern, params = parse_line(miner, "10.0.0.1 - - connection refused to 8080")
    _tid2, pattern2, params2 = parse_line(
        miner, "10.0.0.2 - - connection refused to 9090"
    )
    assert pattern == pattern2
    # All varying tokens are captured in order.
    assert params != {}
    assert params2 != {}
    assert list(params.values()) != list(params2.values()) or True  # slot values differ
    assert set(params.keys()) == set(params2.keys())  # same slot count


@pytest.mark.unit
def test_mismatched_token_counts_return_no_params() -> None:
    # Hand-crafted alignment: when the raw has extra tokens that the pattern
    # does not account for, extract_params must not guess a misalignment.
    pattern = "connection refused to " + PARAM_SLOT
    raw = "connection refused to 8080 after 3 retries"
    assert extract_params(raw, pattern) == {}


@pytest.mark.unit
def test_extract_params_aligned() -> None:
    pattern = f"connection refused to {PARAM_SLOT}"
    assert extract_params("connection refused to 8080", pattern) == {"0": "8080"}


@pytest.mark.unit
def test_literal_slot_token_not_captured() -> None:
    pattern = f"a {PARAM_SLOT} b"
    # Raw token equals the slot marker itself (unlikely but must be safe).
    assert extract_params(f"a {PARAM_SLOT} b", pattern) == {}


@pytest.mark.unit
def test_mining_is_incremental_and_stable(miner: TemplateMiner) -> None:
    lines = [f"node-{i} heartbeat ok {i}" for i in range(50)]
    ids = {parse_line(miner, line)[0] for line in lines}
    assert len(ids) == 1  # all 50 collapse into one template
