"""Unit tests for the ingest API.

Redis and the publisher are fakes: no network, no real stream. These tests
cover auth, batch limits, per-line validation, counts consistency, duplicate
line enqueueing, backpressure 429, and Redis-outage 503.
"""

from collections.abc import AsyncIterator
from datetime import UTC, datetime
from typing import Any

import pytest
from fastapi import HTTPException, Request
from httpx import ASGITransport, AsyncClient

from logtriage_common.schemas import StreamEvent
from logtriage_common.settings import get_settings
from services.ingest_api.app import create_app, verify_api_key
from services.ingest_api.stream import RawStreamPublisher


class FakeRedis:
    """Minimal async Redis double: XLEN + pipelined XADD."""

    def __init__(self) -> None:
        self.entries: list[dict[str, Any]] = []

    async def xlen(self, key: str) -> int:
        return len(self.entries)

    def pipeline(self, transaction: bool = False) -> "FakePipeline":
        return FakePipeline(self)

    async def aclose(self) -> None:
        return None


class FakePipeline:
    def __init__(self, client: FakeRedis) -> None:
        self._client = client

    def xadd(self, stream: str, fields: dict[str, Any]) -> "FakePipeline":
        self._client.entries.append(fields)
        return self

    async def execute(self) -> list[Any]:
        return []


class UnavailableRedis(FakeRedis):
    async def xlen(self, key: str) -> int:
        raise ConnectionError("redis down")


def make_event(ts: datetime) -> StreamEvent:
    return StreamEvent(event_id="a" * 64, device_id="node-1", ts=ts, raw="kernel panic")


def make_client(redis_state: FakeRedis) -> AsyncClient:
    app = create_app()
    app.state.redis = redis_state
    app.state.publisher = RawStreamPublisher(redis_state)
    transport = ASGITransport(app=app)
    return AsyncClient(transport=transport, base_url="http://test")


@pytest.fixture()
async def client() -> AsyncIterator[tuple[AsyncClient, FakeRedis]]:
    redis_state = FakeRedis()
    async with make_client(redis_state) as ac:
        yield ac, redis_state


HEADERS = {"X-API-Key": "dev-key"}


def line(i: int) -> dict[str, str]:
    return {
        "device_id": f"node-{i}",
        "timestamp": "2026-12-04T10:00:00Z",
        "raw": "kernel: cpu temperature above threshold",
    }


@pytest.mark.unit
async def test_healthz(client: tuple[AsyncClient, FakeRedis]) -> None:
    ac, _ = client
    resp = await ac.get("/healthz")
    assert resp.status_code == 200


@pytest.mark.unit
async def test_requires_api_key(client: tuple[AsyncClient, FakeRedis]) -> None:
    ac, _ = client
    resp = await ac.post("/v1/logs", json={"lines": [line(0)]})
    assert resp.status_code == 401
    resp = await ac.post(
        "/v1/logs", json={"lines": [line(0)]}, headers={"X-API-Key": "wrong"}
    )
    assert resp.status_code == 401


@pytest.mark.unit
async def test_accepts_batch_with_counts(client: tuple[AsyncClient, FakeRedis]) -> None:
    ac, _ = client
    resp = await ac.post(
        "/v1/logs", json={"lines": [line(0), line(1)]}, headers=HEADERS
    )
    assert resp.status_code == 202
    body = resp.json()
    assert body["accepted"] == 2
    assert body["rejected"] == 0
    assert len(body["event_ids"]) == 2
    assert len({*body["event_ids"]}) == 2


@pytest.mark.unit
async def test_rejects_batch_over_500(client: tuple[AsyncClient, FakeRedis]) -> None:
    ac, _ = client
    resp = await ac.post(
        "/v1/logs", json={"lines": [line(i) for i in range(501)]}, headers=HEADERS
    )
    assert resp.status_code == 422


@pytest.mark.unit
async def test_rejects_empty_batch(client: tuple[AsyncClient, FakeRedis]) -> None:
    ac, _ = client
    resp = await ac.post("/v1/logs", json={"lines": []}, headers=HEADERS)
    assert resp.status_code == 422


@pytest.mark.unit
async def test_malformed_line_rejected_individually(
    client: tuple[AsyncClient, FakeRedis],
) -> None:
    ac, _ = client
    good = line(0)
    bad = {"device_id": "node-1", "timestamp": "2026-12-04T10:00:00Z", "raw": "   "}
    resp = await ac.post("/v1/logs", json={"lines": [good, bad, good]}, headers=HEADERS)
    assert resp.status_code == 202
    body = resp.json()
    assert body["accepted"] == 2
    assert body["rejected"] == 1
    assert body["rejected_lines"] == [{"index": 1, "error": "raw line is required"}]


@pytest.mark.unit
async def test_unknown_field_rejects_payload(
    client: tuple[AsyncClient, FakeRedis],
) -> None:
    ac, _ = client
    bad = {**line(0), "extra": "x"}
    resp = await ac.post("/v1/logs", json={"lines": [bad]}, headers=HEADERS)
    assert resp.status_code == 422  # whole payload rejected: schema mismatch


@pytest.mark.unit
async def test_duplicate_lines_are_enqueued(
    client: tuple[AsyncClient, FakeRedis],
) -> None:
    """Duplicate lines keep the same event_id; dedup is the DB's job, not ingest's."""
    ac, redis_state = client
    resp = await ac.post(
        "/v1/logs", json={"lines": [line(0), line(0)]}, headers=HEADERS
    )
    body = resp.json()
    assert body["accepted"] == 2
    assert body["event_ids"][0] == body["event_ids"][1]
    assert len(redis_state.entries) == 2
    assert redis_state.entries[0]["event_id"] == redis_state.entries[1]["event_id"]
    assert all(e["device_id"] == "node-0" for e in redis_state.entries)


@pytest.mark.unit
async def test_backpressure_returns_429_with_retry_after() -> None:
    redis_state = FakeRedis()
    redis_state.entries = [{"x": 1}] * 100_001
    async with make_client(redis_state) as ac:
        resp = await ac.post("/v1/logs", json={"lines": [line(0)]}, headers=HEADERS)
    assert resp.status_code == 429
    assert resp.headers["Retry-After"] == "5"
    assert len(redis_state.entries) == 100_001  # nothing new written


@pytest.mark.unit
async def test_redis_outage_returns_503() -> None:
    async with make_client(UnavailableRedis()) as ac:
        resp = await ac.post("/v1/logs", json={"lines": [line(0)]}, headers=HEADERS)
    assert resp.status_code == 503


@pytest.mark.unit
async def test_verify_api_key_rejects_missing_header() -> None:
    settings = get_settings()
    request = Request(
        scope={"type": "http", "method": "POST", "headers": [], "path": "/v1/logs"}
    )
    with pytest.raises(HTTPException) as exc:
        verify_api_key(request, settings)
    assert exc.value.status_code == 401


@pytest.mark.unit
async def test_publisher_returns_count() -> None:
    fake = FakeRedis()
    pub = RawStreamPublisher(fake)
    assert await pub.publish([]) == 0
    assert await pub.publish([make_event(datetime.now(UTC))]) == 1
    assert len(fake.entries) == 1
