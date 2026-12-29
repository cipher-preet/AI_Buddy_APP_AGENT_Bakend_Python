from __future__ import annotations

import json
import time
from typing import Any

from apps.api_gateway.config.setting import settings
from services.observability.diagnostics import diag_log


STUCK_IDLE_MS = 15 * 60 * 1000
STUCK_DELIVERIES = 8
DEFAULT_STREAM_MAXLEN = 200


def should_reap_pending(*, idle_ms: int, deliveries: int, idle_limit_ms: int = STUCK_IDLE_MS, max_deliveries: int = STUCK_DELIVERIES) -> bool:
    """Drop jobs that loop forever instead of retrying them forever."""
    return int(idle_ms) >= idle_limit_ms or int(deliveries) >= max_deliveries


def _as_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


async def reap_stuck_stream(
    redis,
    stream: str,
    group: str,
    *,
    maxlen: int | None = DEFAULT_STREAM_MAXLEN,
    idle_limit_ms: int = STUCK_IDLE_MS,
) -> dict[str, int]:
    """Dead-letter a stuck pending id, then ack that id only.

    ``maxlen`` is ignored. Trimming the stream to a length deletes entries that
    are still pending or that another group has not read.
    """
    del maxlen
    reaped = 0
    trimmed = 0
    try:
        pending = await redis.xpending_range(stream, group, min="-", max="+", count=50)
    except Exception:
        pending = []
    for item in pending or []:
        if isinstance(item, dict):
            message_id = str(item.get("message_id") or item.get("name") or "")
            idle_ms = _as_int(item.get("time_since_delivered") or item.get("idle"))
            deliveries = _as_int(item.get("times_delivered") or item.get("times"))
        else:
            message_id = str(item[0] if item else "")
            idle_ms = _as_int(item[2] if len(item) > 2 else 0)
            deliveries = _as_int(item[3] if len(item) > 3 else 0)
        if not message_id or not should_reap_pending(idle_ms=idle_ms, deliveries=deliveries, idle_limit_ms=idle_limit_ms):
            continue
        try:
            # Dead-letter before ack. A failed write leaves the pending entry recoverable.
            await _dead_letter_pending(
                redis,
                stream=stream,
                message_id=message_id,
                idle_ms=idle_ms,
                deliveries=deliveries,
            )
            await redis.xack(stream, group, message_id)
            await redis.xdel(stream, message_id)
            reaped += 1
        except Exception:
            continue
    if reaped or trimmed:
        print(
            "Redis reaped stuck jobs:",
            {"stream": stream, "group": group, "reaped": reaped, "trimmed": trimmed},
            flush=True,
        )
    return {"reaped": reaped, "trimmed": trimmed}


async def _dead_letter_pending(
    redis,
    *,
    stream: str,
    message_id: str,
    idle_ms: int,
    deliveries: int,
) -> None:
    raw_event = ""
    try:
        rows = await redis.xrange(stream, min=message_id, max=message_id, count=1)
    except Exception:
        rows = []
    for row in rows or []:
        fields = row[1] if isinstance(row, (list, tuple)) and len(row) > 1 else {}
        if isinstance(fields, dict):
            raw_event = fields.get("event") or fields.get(b"event") or ""
            if isinstance(raw_event, bytes):
                raw_event = raw_event.decode("utf-8", errors="replace")
    if not raw_event:
        raw_event = json.dumps({"messageId": message_id, "stream": stream})
    reason = f"reaped_stuck_pending idle_ms={int(idle_ms)} deliveries={int(deliveries)}"
    await redis.xadd(
        settings.REDIS_DEAD_LETTER_STREAM,
        {"event": raw_event, "error": reason, "sourceStream": stream},
    )
    diag_log(
        "job_dead_lettered",
        stream=stream,
        message_id=message_id,
        retry_count=int(deliveries),
        reason="reaped_stuck_pending",
        idle_ms=int(idle_ms),
    )


def _conversation_targets() -> list[tuple[str, str, int]]:
    maxlen = DEFAULT_STREAM_MAXLEN
    return [
        (settings.REDIS_AUDIO_STREAM, settings.REDIS_AUDIO_GROUP, maxlen),
        (settings.REDIS_STT_STREAM, settings.REDIS_STT_GROUP, maxlen),
        (settings.REDIS_TRANSCRIPT_READY_STREAM, settings.REDIS_TRANSCRIPT_GROUP, maxlen),
        (settings.REDIS_WINDOW_EXTRACTION_STREAM, settings.REDIS_WINDOW_EXTRACTION_GROUP, maxlen),
        (settings.REDIS_FINALIZATION_STREAM, settings.REDIS_FINALIZATION_GROUP, maxlen),
        (settings.REDIS_PROCESSING_STREAM, settings.REDIS_PROCESSING_GROUP, maxlen),
        (settings.REDIS_DAILY_BRIEFING_STREAM, settings.REDIS_DAILY_BRIEFING_GROUP, maxlen),
        (settings.REDIS_MEETING_MERGE_STREAM, settings.REDIS_MEETING_MERGE_GROUP, maxlen),
        (settings.REDIS_SCHEDULE_EXTRACTION_STREAM, settings.REDIS_SCHEDULE_EXTRACTION_GROUP, maxlen),
        (settings.REDIS_MINDMAP_STREAM, settings.REDIS_MINDMAP_GROUP, settings.REDIS_MINDMAP_STREAM_MAXLEN),
        (settings.REDIS_DOCUMENT_STREAM, settings.REDIS_DOCUMENT_GROUP, settings.REDIS_DOCUMENT_STREAM_MAXLEN),
        (settings.REDIS_RETRY_STREAM, "", maxlen),
        (settings.REDIS_DEAD_LETTER_STREAM, "", settings.REDIS_CLOUD_DEAD_LETTER_MAXLEN),
    ]


async def maintain_conversation_redis(redis) -> dict[str, int]:
    totals = {"reaped": 0, "trimmed": 0}
    for stream, group, maxlen in _conversation_targets():
        if group:
            result = await reap_stuck_stream(redis, stream, group, maxlen=maxlen)
        else:
            # Retry and dead-letter streams have no group here. Do not trim them.
            result = {"reaped": 0, "trimmed": 0}
        totals["reaped"] += result["reaped"]
        totals["trimmed"] += result["trimmed"]
    return totals


async def maintain_goal_redis(redis) -> dict[str, int]:
    totals = {"reaped": 0, "trimmed": 0}
    for stream, group in (
        (settings.REDIS_GOAL_INTERACTIVE_STREAM, settings.REDIS_GOAL_INTERACTIVE_GROUP),
        (settings.REDIS_GOAL_JOBS_STREAM, settings.REDIS_GOAL_JOBS_GROUP),
    ):
        result = await reap_stuck_stream(
            redis,
            stream,
            group,
            maxlen=settings.REDIS_GOAL_STREAM_MAXLEN,
        )
        totals["reaped"] += result["reaped"]
        totals["trimmed"] += result["trimmed"]
    return totals


STALE_SPEECH_IDLE_SECONDS = 7200
DEAD_LETTER_RETENTION_MS = 7 * 24 * 60 * 60 * 1000
TERMINAL_SPEECH_STATUSES = {"completed", "failed"}
PROTECTED_KEY_PREFIXES = (
    "buddy:",
    "speech_job:",
    "speech_vector_done:",
    "queue_api:",
    "phase2",
)
PROTECTED_EXACT_KEYS = {
    "speech_transcribe_queue",
    "completed_speech_queue",
    "speech_transcribe_queue:migrating",
    "speech_transcribe_queue:migration_failed",
    "completed_speech_queue:migrating",
    "completed_speech_queue:migration_failed",
}


def is_protected_redis_key(key: str) -> bool:
    name = str(key or "")
    if name in PROTECTED_EXACT_KEYS:
        return True
    return name.startswith(PROTECTED_KEY_PREFIXES)


def _job_id_from_queue_payload(raw: Any) -> str:
    text = raw.decode("utf-8", errors="replace") if isinstance(raw, bytes) else str(raw or "")
    text = text.strip()
    if not text:
        return ""
    if text[0] != "{":
        return text
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        return ""
    if not isinstance(payload, dict):
        return ""
    nested = payload.get("payload") if isinstance(payload.get("payload"), dict) else {}
    return str(
        payload.get("job_id")
        or payload.get("jobId")
        or nested.get("job_id")
        or nested.get("jobId")
        or ""
    ).strip()


async def _active_speech_job_ids(redis) -> set[str]:
    from services.queue.redis_queue import COMPLETED_SPEECH_QUEUE, SPEECH_QUEUE

    active: set[str] = set()
    for queue in (SPEECH_QUEUE, COMPLETED_SPEECH_QUEUE):
        try:
            rows = await redis.lrange(queue, 0, -1)
        except Exception:
            rows = []
        for row in rows or []:
            job_id = _job_id_from_queue_payload(row)
            if job_id:
                active.add(job_id)
    for stream in (settings.REDIS_SPEECH_STREAM, settings.REDIS_VECTOR_STREAM):
        try:
            rows = await redis.xrange(stream, min="-", max="+", count=500)
        except Exception:
            rows = []
        for row in rows or []:
            fields = row[1] if isinstance(row, (list, tuple)) and len(row) > 1 else {}
            if not isinstance(fields, dict):
                continue
            raw_event = fields.get("event") or fields.get(b"event") or ""
            job_id = _job_id_from_queue_payload(raw_event)
            if job_id:
                active.add(job_id)
    return active


async def cleanup_stale_speech_jobs(redis) -> dict[str, int]:
    """Expire or drop finished speech hashes. Leave queued and in-flight jobs alone."""
    expired = 0
    deleted = 0
    active_ids = await _active_speech_job_ids(redis)
    async for key in redis.scan_iter(match="speech_job:*", count=100):
        name = key.decode("utf-8", errors="replace") if isinstance(key, bytes) else str(key)
        job_id = name.split(":", 1)[1] if ":" in name else ""
        if not job_id or job_id in active_ids:
            continue
        try:
            status = await redis.hget(name, "status")
        except Exception:
            continue
        if isinstance(status, bytes):
            status = status.decode("utf-8", errors="replace")
        status = str(status or "").strip().lower()
        if status not in TERMINAL_SPEECH_STATUSES:
            continue
        try:
            ttl = int(await redis.ttl(name))
        except Exception:
            continue
        idle = 0
        try:
            idle = int(await redis.object("IDLETIME", name) or 0)
        except Exception:
            idle = 0
        try:
            if idle >= STALE_SPEECH_IDLE_SECONDS:
                await redis.delete(name)
                deleted += 1
            elif ttl < 0:
                await redis.expire(name, STALE_SPEECH_IDLE_SECONDS)
                expired += 1
        except Exception:
            continue
    return {"speech_expired": expired, "speech_deleted": deleted}


async def restore_missing_ttls(redis) -> dict[str, int]:
    """Put the intended expiry back on dedupe and vector-done keys that lost it."""
    from services.queue.atomic_publish import dedupe_ttl_seconds
    from services.queue.redis_queue import SPEECH_JOB_TTL_SECONDS, VECTOR_DONE_PREFIX

    restored = 0
    targets = (
        ("queue_api:event:*", dedupe_ttl_seconds()),
        (f"{VECTOR_DONE_PREFIX}*", SPEECH_JOB_TTL_SECONDS),
    )
    for pattern, ttl_seconds in targets:
        async for key in redis.scan_iter(match=pattern, count=100):
            name = key.decode("utf-8", errors="replace") if isinstance(key, bytes) else str(key)
            try:
                ttl = int(await redis.ttl(name))
            except Exception:
                continue
            if ttl >= 0:
                continue
            try:
                await redis.expire(name, int(ttl_seconds))
                restored += 1
            except Exception:
                continue
    return {"ttl_restored": restored}


async def cleanup_empty_dead_queues(redis) -> dict[str, int]:
    """Delete empty leftover lists/streams. Never touch live buddy, meeting, or job keys."""
    deleted = 0
    async for key in redis.scan_iter(count=100):
        name = key.decode("utf-8", errors="replace") if isinstance(key, bytes) else str(key)
        if is_protected_redis_key(name):
            continue
        lowered = name.lower()
        if "meeting" in lowered or "calendar" in lowered or "reminder" in lowered:
            continue
        try:
            kind = await redis.type(name)
        except Exception:
            continue
        if isinstance(kind, bytes):
            kind = kind.decode("utf-8", errors="replace")
        kind = str(kind or "")
        length = None
        try:
            if kind == "list":
                length = int(await redis.llen(name))
            elif kind == "stream":
                length = int(await redis.xlen(name))
        except Exception:
            continue
        if length == 0:
            try:
                await redis.delete(name)
                deleted += 1
            except Exception:
                continue
    return {"empty_queues_deleted": deleted}


async def trim_dead_letter_stream(redis) -> dict[str, int]:
    """Drop dead-letter entries older than 7 days. Keep the stream and recent failures."""
    stream = settings.REDIS_DEAD_LETTER_STREAM
    try:
        before = int(await redis.xlen(stream))
    except Exception:
        return {"dead_letter_trimmed": 0}
    if before <= 0:
        return {"dead_letter_trimmed": 0}
    cutoff_ms = int(time.time() * 1000) - DEAD_LETTER_RETENTION_MS
    try:
        await redis.xtrim(stream, minid=f"{cutoff_ms}-0", approximate=False)
        after = int(await redis.xlen(stream))
    except Exception:
        return {"dead_letter_trimmed": 0}
    return {"dead_letter_trimmed": max(0, before - after)}


async def run_stale_redis_cleanup(redis) -> dict[str, int]:
    totals = {
        "speech_expired": 0,
        "speech_deleted": 0,
        "ttl_restored": 0,
        "empty_queues_deleted": 0,
        "dead_letter_trimmed": 0,
    }
    for result in (
        await cleanup_stale_speech_jobs(redis),
        await restore_missing_ttls(redis),
        await cleanup_empty_dead_queues(redis),
        await trim_dead_letter_stream(redis),
    ):
        totals.update(result)
    return totals


async def run_redis_maintenance_once() -> None:
    from services.queue.redis_queue import get_conversation_redis_client

    client = get_conversation_redis_client()
    conversation = await maintain_conversation_redis(client)
    cleanup = await run_stale_redis_cleanup(client)
    goals = {"reaped": 0, "trimmed": 0}
    if (settings.GOAL_REDIS_URL or "").strip():
        from services.goals.redis_client import get_goal_redis_client

        goals = await maintain_goal_redis(get_goal_redis_client())
    if (
        conversation["reaped"]
        or conversation["trimmed"]
        or goals["reaped"]
        or goals["trimmed"]
        or any(cleanup.values())
    ):
        print(
            "Redis maintenance:",
            {"conversation": conversation, "goals": goals, "cleanup": cleanup},
            flush=True,
        )


async def run_redis_maintenance(interval_seconds: float = 600.0) -> None:
    import asyncio

    await run_redis_maintenance_once()
    while True:
        await asyncio.sleep(interval_seconds)
        try:
            await run_redis_maintenance_once()
        except asyncio.CancelledError:
            raise
        except Exception as error:
            print("Redis maintenance failed:", type(error).__name__, flush=True)
