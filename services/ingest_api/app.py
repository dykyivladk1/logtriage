"""FastAPI app for ingest-api.

One job: validate batches of log lines at the edge, compute canonical event
ids, enqueue to the `logs.raw` Redis stream, and report exactly which lines
were rejected and why. Backpressure returns 429 with Retry-After when the
stream is above the configured limit; Redis being down is a 503 so producers
retry instead of assuming success.
"""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import redis.asyncio as redis
from fastapi import Depends, FastAPI, HTTPException, Request, status

from logtriage_common.schemas import (
    LogBatchInput,
    LogBatchResponse,
    split_batch,
)
from logtriage_common.settings import CommonSettings, get_settings

from .stream import RAW_STREAM, RawStreamPublisher


def verify_api_key(
    request: Request,
    settings: CommonSettings = Depends(get_settings),
) -> None:
    """Static API key via the X-API-Key header on every ingest request."""
    header = request.headers.get("x-api-key")
    if header != settings.api_key:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="invalid or missing API key",
        )


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings = get_settings()
    app.state.redis = redis.from_url(settings.redis_url)
    app.state.publisher = RawStreamPublisher(app.state.redis)
    try:
        yield
    finally:
        await app.state.redis.aclose()


def create_app() -> FastAPI:
    app = FastAPI(title="ingest-api", version="0.1.0", lifespan=lifespan)

    def get_publisher(request: Request) -> RawStreamPublisher:
        publisher: RawStreamPublisher = request.app.state.publisher
        return publisher

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        """Liveness: the process is up; no external calls."""
        return {"status": "ok"}

    @app.post(
        "/v1/logs",
        response_model=LogBatchResponse,
        status_code=status.HTTP_202_ACCEPTED,
        dependencies=[Depends(verify_api_key)],
    )
    async def post_logs(
        batch: LogBatchInput,
        settings: CommonSettings = Depends(get_settings),
        publisher: RawStreamPublisher = Depends(get_publisher),
    ) -> LogBatchResponse:
        events, rejected = split_batch(batch)

        # Backpressure check before writing; duplicate events in the batch are
        # still enqueued because stream consumers dedupe on event_id.
        try:
            length = await publisher.stream_length()
        except Exception as exc:  # noqa: BLE001 - redis raises its own errors
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="queue unavailable, retry later",
            ) from exc

        if length > settings.max_stream_length:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail=f"queue full: {RAW_STREAM} length {length} above limit",
                headers={"Retry-After": str(settings.backpressure_retry_after_seconds)},
            )

        try:
            written = await publisher.publish(events)
        except Exception as exc:  # noqa: BLE001 - redis raises its own errors
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="queue unavailable, retry later",
            ) from exc

        if written != len(events):
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="enqueue wrote fewer entries than events",
            )
        return LogBatchResponse(
            accepted=len(events),
            rejected=len(rejected),
            event_ids=[e.event_id for e in events],
            rejected_lines=rejected,
        )

    return app


app = create_app()
