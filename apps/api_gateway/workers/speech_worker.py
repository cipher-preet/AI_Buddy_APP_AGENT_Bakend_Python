import asyncio
import os
import shutil
import socket
from datetime import datetime, timezone
from pathlib import Path

from apps.api_gateway.config.setting import settings
from services.observability.diagnostics import diag_log
from services.queue.job_lease import LeavePending, logical_job_key, mark_current_job_completed
from services.queue.redis_queue import (
    SpeechVectorCutoverLocked,
    get_job_result,
    mark_job_failed,
    mark_job_processing,
    pop_speech_job,
    push_completed_speech_job,
    save_job_result,
    speech_vector_transport,
    vector_stage_settled,
)
from services.queue.streams import EventEnvelope, NonRetryableQueueError, RedisStreamConsumer

from services.speech.transcription_router import transcribe_from_path_with_fallback
from services.storage.s3_audio_storage import (
    PermanentS3StorageError,
    TemporaryS3StorageError,
    get_s3_audio_storage,
    safe_temp_audio_path,
    temp_audio_root,
    use_s3_storage,
)


async def process_speech_job(job: dict) -> None:
    job = _normalize_speech_job(job)
    job_id = job["job_id"]
    existing = await get_job_result(job_id)
    if existing:
        # mark_job_processing stores only status. A crash after that write must
        # still recover the job id and audio reference from the stream payload.
        existing_job = dict(existing)
        existing_job.setdefault("job_id", job_id)
        job = {**_normalize_speech_job(existing_job), **job}
    if existing and existing.get("status") == "completed":
        # The transcript is already durable. Publish the vector stage unless that
        # stage has itself been stored. List rollback re-reads this same hash.
        if speech_vector_transport() == "stream" or not await vector_stage_settled(job_id):
            if speech_vector_transport() == "stream":
                diag_log(
                    "queue_duplicate_suppressed",
                    job_type="speech.transcribe.requested",
                    logical_job_id=job_id,
                    queue_name=settings.REDIS_SPEECH_STREAM,
                    reason="speech_result_completed",
                )
            try:
                await push_completed_speech_job(job_id)
            except SpeechVectorCutoverLocked as error:
                raise LeavePending("speech vector publish paused for rollback") from error
        else:
            print("Speech job already completed:", job_id)
        return

    if _job_uses_s3(job):
        await _process_s3_speech_job(job)
        return

    await _process_local_speech_job(job)


async def _process_local_speech_job(job: dict) -> None:
    job_id = job["job_id"]
    try:
        print("Processing speech job:", job_id)
        _validate_local_job(job)

        await mark_job_processing(job_id)

        print(
            "Speech job STT routing:",
            {
                "job_id": job_id,
                "user_id": job.get("user_id"),
                "space_id": job.get("space_id"),
                "conversation_id": job.get("conversation_id"),
                "filename": job.get("filename"),
            },
        )
        stt_kwargs = {
            "file_path": job["file_path"],
            "filename": job["filename"],
            "content_type": job["content_type"],
        }
        keyterms = _job_keyterms(job)
        if keyterms:
            stt_kwargs["keyterms"] = keyterms
        stt_kwargs["job_id"] = job_id
        result = await transcribe_from_path_with_fallback(**stt_kwargs)
        print(
            "Speech job STT provider selected:",
            {
                "job_id": job_id,
                "provider": result.get("provider"),
                "model": result.get("model"),
                "language_code": result.get("language_code"),
                "is_empty_transcript": result.get("is_empty_transcript"),
                "is_uncertain_transcript": result.get("is_uncertain_transcript"),
            },
        )

        await save_job_result(job_id, result)

        try:
            await push_completed_speech_job(job_id)
        except SpeechVectorCutoverLocked as error:
            raise LeavePending("speech vector publish paused for rollback") from error

        print("Speech job completed:", job_id)
    except LeavePending:
        raise
    except Exception as error:
        await mark_job_failed(job_id, str(error))
        raise


async def _process_s3_speech_job(job: dict) -> None:
    job_id = job["job_id"]
    try:
        _validate_s3_job(job)
    except ValueError as error:
        await mark_job_failed(job_id, str(error))
        raise
    local_path = safe_temp_audio_path(job)
    job_dir = local_path.parent
    s3_bucket = str(job["s3_bucket"])
    s3_object_key = str(job["s3_object_key"])
    succeeded = False

    try:
        _cleanup_job_dir(job_dir)
        print(
            "S3 audio download started:",
            {
                "job_id": job_id,
                "user_id": job.get("user_id"),
                "space_id": job.get("space_id"),
                "s3_bucket": s3_bucket,
                "s3_object_key": s3_object_key,
                "stage": "s3_download_started",
            },
        )
        downloaded = await get_s3_audio_storage().download_file(
            bucket=s3_bucket,
            object_key=s3_object_key,
            destination=local_path,
        )
        print(
            "S3 audio download completed:",
            {
                "job_id": job_id,
                "user_id": job.get("user_id"),
                "space_id": job.get("space_id"),
                "s3_bucket": s3_bucket,
                "s3_object_key": s3_object_key,
                "stage": "s3_download_completed",
            },
        )

        job_copy = dict(job)
        job_copy["file_path"] = str(downloaded)
        await _process_local_speech_job(job_copy)
        succeeded = True
    except PermanentS3StorageError as error:
        await mark_job_failed(job_id, str(error))
        raise ValueError(str(error)) from error
    except TemporaryS3StorageError as error:
        await mark_job_failed(job_id, str(error))
        raise RuntimeError(str(error)) from error
    finally:
        try:
            _cleanup_job_dir(job_dir)
            print(
                "Worker temporary audio cleanup completed:",
                {"job_id": job_id, "stage": "temporary_file_cleanup"},
            )
        except Exception as cleanup_error:
            print("Worker temporary audio cleanup failed:", str(cleanup_error))

    if succeeded and settings_delete_after_processing():
        try:
            await get_s3_audio_storage().delete_file(s3_bucket, s3_object_key)
            print(
                "S3 audio delete completed:",
                {
                    "job_id": job_id,
                    "s3_bucket": s3_bucket,
                    "s3_object_key": s3_object_key,
                    "stage": "s3_delete_completed",
                },
            )
        except TemporaryS3StorageError as error:
            raise RuntimeError(str(error)) from error
        except PermanentS3StorageError as error:
            print("S3 delete skipped after permanent cleanup error:", str(error))


def _job_uses_s3(job: dict) -> bool:
    provider = str(job.get("storage_provider") or "").strip().lower()
    has_s3_reference = bool(job.get("s3_bucket") or job.get("s3_object_key"))
    return provider == "s3" or has_s3_reference or (use_s3_storage() and not job.get("file_path"))


def _normalize_speech_job(job: dict) -> dict:
    normalized = dict(job)
    aliases = {
        "job_id": ("jobId",),
        "user_id": ("userId",),
        "space_id": ("spaceId",),
        "request_id": ("requestId",),
        "file_path": ("filePath",),
        "content_type": ("contentType",),
        "storage_provider": ("storageProvider",),
        "s3_bucket": ("s3Bucket",),
        "s3_object_key": ("s3ObjectKey", "s3_key", "s3Key", "object_key", "objectKey"),
    }
    for canonical, alternate_names in aliases.items():
        if normalized.get(canonical):
            continue
        for alternate in alternate_names:
            value = normalized.get(alternate)
            if value:
                normalized[canonical] = value
                break
    if not str(normalized.get("job_id") or "").strip():
        raise ValueError("Speech job payload is missing job_id")
    for field in ("job_id", "user_id", "space_id", "request_id", "file_path", "content_type", "storage_provider", "s3_bucket", "s3_object_key", "filename"):
        if normalized.get(field) is not None:
            normalized[field] = str(normalized[field]).strip()
    return normalized


def _job_keyterms(job: dict) -> list[str] | None:
    values: list[str] = []
    for field in ("keyterms", "keyterm", "space_keyterms", "terminology", "terms"):
        values.extend(_coerce_keyterm_values(job.get(field)))
    return values or None


def _coerce_keyterm_values(value) -> list[str]:
    if value is None or isinstance(value, (bool, dict)):
        return []
    if isinstance(value, str):
        stripped = value.strip()
        return [stripped] if stripped else []
    if isinstance(value, (list, tuple, set)):
        return [
            str(item).strip()
            for item in value
            if item is not None and not isinstance(item, (bool, dict)) and str(item).strip()
        ]
    stripped = str(value).strip()
    return [stripped] if stripped else []


def _validate_local_job(job: dict) -> None:
    for field in ("file_path", "filename", "content_type"):
        if not str(job.get(field) or "").strip():
            raise ValueError(f"Speech local job is missing {field}")


def _validate_s3_job(job: dict) -> None:
    if str(job.get("storage_provider") or "s3").lower() != "s3":
        raise ValueError("Unsupported storage_provider for speech job")
    for field in ("s3_bucket", "s3_object_key", "filename"):
        if not str(job.get(field) or "").strip():
            raise ValueError(f"Speech S3 job is missing {field}")


def _cleanup_job_dir(job_dir: Path) -> None:
    root = temp_audio_root()
    resolved = job_dir.resolve()
    if resolved == root:
        raise ValueError(f"Refusing to clean temporary audio root: {root}")
    if root not in resolved.parents:
        raise ValueError(f"Refusing to clean path outside temporary audio root: {root}")
    if resolved.exists():
        shutil.rmtree(resolved)


def settings_delete_after_processing() -> bool:
    from apps.api_gateway.config.setting import settings

    return settings.S3_DELETE_AFTER_PROCESSING


def _speech_consumer_name() -> str:
    host = (socket.gethostname() or "worker").split(".")[0][:24]
    return f"speech-{host}-{os.getpid()}"


def _wait_ms(event: EventEnvelope) -> int:
    created = event.createdAt
    if created.tzinfo is None:
        created = created.replace(tzinfo=timezone.utc)
    return max(0, int((datetime.now(timezone.utc) - created).total_seconds() * 1000))


async def handle_speech_stream_event(event: EventEnvelope) -> None:
    """Run the existing speech handler. Acknowledge only after it returns."""
    logical_id = logical_job_key(event)
    diag_log(
        "speech_job_claimed",
        job_type=event.eventType,
        logical_job_id=logical_id,
        queue_name=settings.REDIS_SPEECH_STREAM,
        attempt=event.attempt,
        wait_ms=_wait_ms(event),
    )
    if event.attempt:
        diag_log(
            "speech_job_recovered",
            job_type=event.eventType,
            logical_job_id=logical_id,
            queue_name=settings.REDIS_SPEECH_STREAM,
            attempt=event.attempt,
        )
    try:
        await process_speech_job(dict(event.payload or {}))
    except ValueError as error:
        raise NonRetryableQueueError(str(error)[:300]) from error
    mark_current_job_completed()
    diag_log(
        "speech_job_completed",
        job_type=event.eventType,
        logical_job_id=logical_id,
        queue_name=settings.REDIS_SPEECH_STREAM,
        attempt=event.attempt,
    )


def build_speech_stream_consumer(redis=None) -> RedisStreamConsumer:
    # One job at a time, matching the previous BRPOP loop. Do not use WORKER_CONCURRENCY.
    return RedisStreamConsumer(
        stream=settings.REDIS_SPEECH_STREAM,
        group=settings.REDIS_SPEECH_GROUP,
        consumer_name=_speech_consumer_name(),
        handler=handle_speech_stream_event,
        concurrency=1,
        max_retries=settings.WORKER_MAX_RETRIES,
        redis=redis,
    )


async def start_speech_consumer():
    if speech_vector_transport() == "stream":
        await build_speech_stream_consumer().run_forever()
        return
    print("Speech worker started...")

    while True:
        try:
            from services.observability.diagnostics import wait_for_memory_headroom

            if await wait_for_memory_headroom():
                continue
            job = await pop_speech_job()

            if not job:
                continue

            await process_speech_job(job)

        except Exception as error:
            print("Speech worker error:", str(error))

            await asyncio.sleep(2)
