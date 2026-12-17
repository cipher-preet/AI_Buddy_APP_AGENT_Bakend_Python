from __future__ import annotations

import asyncio
import re
import tempfile
from pathlib import Path
from uuid import uuid4

from apps.api_gateway.config.setting import settings
from services.llm.router import get_llm_router
from services.mobile_call.pipeline import (
    MobileCallJob,
    consolidate_call,
    extract_call,
    rollup_summary,
    run_mobile_call,
)
from services.mobile_call.repository import MongoCallRepository, ensure_call_indexes
from services.mobile_call.transcribe import transcribe_segment
from services.queue.streams import EventEnvelope, NonRetryableQueueError, RedisStreamConsumer
from services.storage.s3_audio_storage import get_s3_audio_storage

EVENT_TYPE = "mobile.call.recording.ready"
_indexes_ready = False
_SESSION_ID = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$", re.I)


def _job_from_event(event: EventEnvelope) -> MobileCallJob:
    payload = event.payload or {}
    session_id = str(payload.get("sessionId") or event.conversationId or "").strip()
    return MobileCallJob(
        session_id=session_id,
        user_id=str(payload.get("userId") or event.userId or "").strip(),
        phone_key=str(payload.get("phoneKey") or "").strip(),
        direction=str(payload.get("direction") or "unknown").strip(),
        started_at=str(payload.get("startedAt") or ""),
        ended_at=str(payload.get("endedAt") or ""),
        duration_ms=int(payload.get("durationMs") or 0),
        s3_key=str(payload.get("s3Key") or "").strip(),
        s3_bucket=str(payload.get("s3Bucket") or "").strip(),
    )


async def _ensure_indexes() -> None:
    global _indexes_ready
    if _indexes_ready:
        return
    await ensure_call_indexes()
    _indexes_ready = True


async def handle_mobile_call_event(event: EventEnvelope) -> None:
    if event.eventType != EVENT_TYPE:
        raise NonRetryableQueueError("unexpected mobile call event")
    job = _job_from_event(event)
    if not _SESSION_ID.fullmatch(job.session_id):
        raise NonRetryableQueueError("mobile call event has an invalid sessionId")
    if not job.s3_bucket or not job.s3_key:
        raise NonRetryableQueueError("mobile call event is missing the recording location")
    await _ensure_indexes()
    repository = MongoCallRepository(expected_user=job.user_id)
    try:
        with tempfile.TemporaryDirectory(prefix="mobile-call-") as temp:
            path = Path(temp) / f"{job.session_id}.wav"
            await get_s3_audio_storage().download_file(job.s3_bucket, job.s3_key, path)
            router = get_llm_router()
            await run_mobile_call(
                job,
                path,
                repository,
                transcribe=transcribe_segment,
                extract=lambda text: extract_call(router, text, job=job),
                consolidate=lambda partials: consolidate_call(router, partials),
                rollup=lambda previous, summary: rollup_summary(router, previous, summary),
            )
    except NonRetryableQueueError:
        raise
    except Exception as error:
        if event.attempt >= settings.MOBILE_CALL_MAX_RETRIES:
            try:
                await repository.abandon(job.session_id, str(error)[:300])
            except Exception:
                pass
        raise


def build_mobile_call_consumer() -> RedisStreamConsumer | None:
    if not settings.MOBILE_CALL_WORKER_ENABLED:
        return None
    return RedisStreamConsumer(
        stream=settings.REDIS_MOBILE_CALL_STREAM,
        group=settings.REDIS_MOBILE_CALL_GROUP,
        consumer_name=f"mobile-call-{uuid4().hex[:8]}",
        handler=handle_mobile_call_event,
        concurrency=settings.MOBILE_CALL_CONCURRENCY,
        max_retries=settings.MOBILE_CALL_MAX_RETRIES,
    )


async def _main() -> None:
    consumer = build_mobile_call_consumer()
    if consumer is None:
        print("Mobile call worker is disabled (MOBILE_CALL_WORKER_ENABLED=false).")
        return
    await consumer.ensure_group()
    await consumer.run_forever()


if __name__ == "__main__":
    asyncio.run(_main())
