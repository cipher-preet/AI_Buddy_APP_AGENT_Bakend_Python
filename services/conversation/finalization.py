from __future__ import annotations

from datetime import timedelta
from urllib.parse import urlparse

from apps.api_gateway.config.setting import settings
from services.conversation.incremental import IncrementalMeetingProcessor
from services.conversation.models import ConversationStatus, STTStatus, WindowProcessingStatus, as_utc, utc_now
from services.conversation.repository import ConversationRepository, to_mongo_id
from services.conversation.stt_failure import is_permanent_stt_failure, is_terminal_failed_chunk
from services.conversation.transcript import detect_missing_sequences, first_sequence_for_conversation
from services.conversation.windowing import is_useful_chunk
from services.queue.streams import EventEnvelope, RedisStreamProducer
from services.observability.diagnostics import note_stt_requeued
from services.storage.s3_audio_storage import build_audio_object_key, use_s3_storage


_TERMINAL_CONVERSATION_STATUSES = {
    ConversationStatus.READY_FOR_PROCESSING,
    ConversationStatus.VALIDATING,
    ConversationStatus.COMPLETED,
    ConversationStatus.PROCESSING,
}


class ConversationFinalizationCoordinator:
    def __init__(
        self,
        repository: ConversationRepository,
        producer: RedisStreamProducer | None = None,
    ):
        self.repository = repository
        self.producer = producer or RedisStreamProducer()

    async def finalize(self, conversation_id: str) -> None:
        conversation = await self.repository.get_conversation(conversation_id)
        if not conversation or conversation.expectedLastSequence is None:
            raise ValueError("Conversation is not ready for finalization")
        if conversation.status in _TERMINAL_CONVERSATION_STATUSES:
            print(
                "Finalization already finished:",
                {"conversationId": conversation_id, "status": conversation.status.value},
            )
            return
        if conversation.status == ConversationStatus.PARTIAL:
            run = (
                await self.repository.get_extraction_run(conversation.activeExtractionRunId)
                if conversation.activeExtractionRunId is not None
                else None
            )
            if run and run.status.value == "PUBLISHED":
                return

        chunks = await self.repository.list_transcript_chunks(conversation_id)
        if await self._complete_if_empty_session(conversation_id, conversation, chunks):
            return
        windows = await self.repository.list_conversation_windows(conversation_id)
        skippable, unresolved, accounting = _session_readiness(conversation, chunks, windows)

        await self._persist_accounting(conversation_id, accounting)

        if unresolved:
            retryable_count = await self._requeue_lost_stt(conversation_id, chunks)
            if conversation.status != ConversationStatus.WAITING_FOR_TRANSCRIPTS:
                await self._safe_transition(
                    conversation_id,
                    ConversationStatus.WAITING_FOR_TRANSCRIPTS,
                    {
                        "missingSequences": accounting["missingSequences"],
                        "lastAccounting": accounting,
                    },
                )
            print(
                "Finalization waiting for transcripts:",
                {
                    "conversationId": conversation_id,
                    "unresolvedExpected": accounting["unresolvedExpected"],
                    "pending": accounting["pendingTranscripts"],
                    "retryableCount": retryable_count,
                    **_public_accounting(accounting),
                },
            )
            return

        if settings.ENABLE_INCREMENTAL_MEETING_PROCESSING:
            processor = IncrementalMeetingProcessor(self.repository, self.producer)
            await processor.close_ready_windows(
                conversation_id,
                force_final=True,
                through_sequence=conversation.expectedLastSequence,
                skippable_sequences=skippable,
            )
            unwindowed = await self.repository.count_unwindowed_non_empty_transcripts(
                conversation_id,
                through_sequence=conversation.expectedLastSequence,
            )
            windows = await self.repository.list_conversation_windows(conversation_id)
            stale_before = utc_now() - timedelta(seconds=settings.WINDOW_PROCESSING_STALE_TIMEOUT_SECONDS)
            reclaimed = await self.repository.reclaim_stale_processing_windows(conversation_id, stale_before)
            if reclaimed:
                accounting["windowStaleRecoveredCount"] = len(reclaimed)
                print(
                    "Stale processing windows reclaimed:",
                    {"conversationId": conversation_id, "count": len(reclaimed)},
                )
            windows = await self.repository.list_conversation_windows(conversation_id)
            # Extraction-skipped / final-partial windows are completed by design for
            # meeting-pipeline / meeting_extension finalization — never block READY on them.
            incomplete = [
                window
                for window in windows
                if window.status != WindowProcessingStatus.COMPLETED
                and not getattr(window, "extractionSkipped", False)
                and not getattr(window, "isFinalPartial", False)
            ]
            queued_stale_before = utc_now() - timedelta(seconds=settings.WINDOW_PROCESSING_STALE_TIMEOUT_SECONDS)
            for window in incomplete:
                if not _should_publish_window_job(window, queued_stale_before):
                    continue
                await self.repository.mark_window_queued(window.id)
                await self.producer.publish(
                    settings.REDIS_WINDOW_EXTRACTION_STREAM,
                    EventEnvelope(
                        eventType="conversation.window.extraction.requested",
                        correlationId=conversation_id,
                        userId=str(window.userId),
                        spaceId=_envelope_space_id(window.spaceId),
                        conversationId=conversation_id,
                        payload={"windowId": str(window.id), "windowIndex": window.windowIndex},
                    ),
                )
            chunks = await self.repository.list_transcript_chunks(conversation_id)
            _, _, accounting = _session_readiness(conversation, chunks, windows)
            accounting["validUnwindowed"] = unwindowed
            await self._persist_accounting(conversation_id, accounting)
            if unwindowed > 0 or incomplete:
                if conversation.status != ConversationStatus.FINALIZING:
                    await self._safe_transition(
                        conversation_id,
                        ConversationStatus.FINALIZING,
                        {
                            "missingSequences": accounting["missingSequences"],
                            "lastAccounting": accounting,
                        },
                    )
                print(
                    "Finalization waiting for windows:",
                    {
                        "conversationId": conversation_id,
                        "unwindowedNonEmpty": unwindowed,
                        "incompleteWindows": len(incomplete),
                        **_public_accounting(accounting),
                    },
                )
                return
            persistence_gaps = [
                window
                for window in windows
                if window.status == WindowProcessingStatus.COMPLETED
                and window.artifactPersistenceOk is False
            ]
            if persistence_gaps:
                for window in persistence_gaps:
                    await self.repository.fail_window(window.id, "artifact persistence incomplete")
                    await self.repository.mark_window_queued(window.id)
                    await self.producer.publish(
                        settings.REDIS_WINDOW_EXTRACTION_STREAM,
                        EventEnvelope(
                            eventType="conversation.window.extraction.requested",
                            correlationId=conversation_id,
                            userId=str(window.userId),
                            spaceId=_envelope_space_id(window.spaceId),
                            conversationId=conversation_id,
                            payload={"windowId": str(window.id), "windowIndex": window.windowIndex, "recovery": True},
                        ),
                    )
                await self._safe_transition(
                    conversation_id,
                    ConversationStatus.FINALIZING,
                    {"lastAccounting": accounting},
                )
                return

        if accounting["validUnwindowed"] > 0:
            await self._safe_transition(
                conversation_id,
                ConversationStatus.FINALIZING,
                {"lastAccounting": accounting},
            )
            return

        print("Finalization accounting ready:", {"conversationId": conversation_id, **_public_accounting(accounting)})
        await self.repository.append_meeting_debug_trace(
            conversation_id,
            conversation.userId,
            conversation.spaceId,
            "pre_finalization_accounting",
            accounting,
        )
        transitioned = await self._safe_transition(
            conversation_id,
            ConversationStatus.READY_FOR_PROCESSING,
            {
                "missingSequences": accounting["missingSequences"] if accounting["permanentFailures"] else [],
                "lastAccounting": accounting,
            },
        )
        if not transitioned:
            return
        await self.producer.publish(
            settings.REDIS_PROCESSING_STREAM,
            EventEnvelope(
                eventType="conversation.processing.requested",
                correlationId=conversation_id,
                userId=str(conversation.userId),
                spaceId=_envelope_space_id(conversation.spaceId),
                conversationId=conversation_id,
                payload={
                    "processingVersion": conversation.processingVersion,
                    "partial": bool(accounting["permanentFailures"]),
                    "missingSequences": accounting["missingSequences"],
                },
            ),
        )

    async def _requeue_lost_stt(self, conversation_id: str, chunks) -> int:
        stale_before = utc_now() - timedelta(seconds=settings.STT_PROCESSING_STALE_TIMEOUT_SECONDS)
        reclaimed = await self.repository.reclaim_stale_stt_chunks(conversation_id, stale_before)
        retry_ids = {chunk.sequenceNumber for chunk in reclaimed}
        for chunk in chunks:
            if chunk.sequenceNumber in retry_ids:
                continue
            if not _is_lost_stt_job(chunk, stale_before):
                continue
            retry_ids.add(chunk.sequenceNumber)
            reclaimed.append(chunk)
        retryable_count = 0
        for chunk in reclaimed:
            if chunk.sttStatus == STTStatus.FAILED and is_terminal_failed_chunk(chunk):
                continue
            audio_chunk = await self.repository.get_audio_chunk(str(chunk.conversationId), chunk.sequenceNumber)
            if chunk.sttStatus == STTStatus.FAILED and chunk.sttAttempts >= settings.WORKER_MAX_RETRIES:
                audio_fields = _stt_payload_audio_fields(chunk, audio_chunk)
                if not _is_recoverable_s3_retry(chunk, audio_fields):
                    continue
            if not chunk.audioFilePath and not audio_chunk:
                continue
            audio_fields = _stt_payload_audio_fields(chunk, audio_chunk)
            retryable_count += 1
            await self.producer.publish(
                settings.REDIS_STT_STREAM,
                EventEnvelope(
                    eventType="stt.requested",
                    correlationId=conversation_id,
                    userId=str(chunk.userId),
                    spaceId=_envelope_space_id(chunk.spaceId),
                    conversationId=conversation_id,
                    payload={
                        "conversationId": str(chunk.conversationId),
                        "userId": str(chunk.userId),
                        "spaceId": _envelope_space_id(chunk.spaceId),
                        "chunkId": chunk.chunkId,
                        "sequenceNumber": chunk.sequenceNumber,
                        **audio_fields,
                    },
                ),
            )
            note_stt_requeued(1)
        return retryable_count

    async def _persist_accounting(self, conversation_id: str, accounting: dict) -> None:
        await self.repository.db.conversations.update_one(
            {"_id": to_mongo_id(conversation_id)},
            {"$set": {"lastAccounting": accounting, "updatedAt": utc_now()}},
        )

    async def _complete_if_empty_session(self, conversation_id: str, conversation, chunks) -> bool:
        if getattr(conversation, "sourceType", None) == "meeting_extension":
            return False
        if chunks or int(getattr(conversation, "receivedAudioChunkCount", 0) or 0) > 0:
            return False
        expected_last = conversation.expectedLastSequence
        if expected_last is not None and int(expected_last) > 0:
            return False
        count_audio = getattr(self.repository, "count_audio_chunks", None)
        if count_audio is not None and await count_audio(conversation_id) > 0:
            return False
        if conversation.status == ConversationStatus.RECORDING:
            return False

        print(
            "Finalization closing empty conversation:",
            {"conversationId": conversation_id, "status": conversation.status.value},
        )
        if conversation.status != ConversationStatus.FINALIZING:
            transitioned = await self._safe_transition(
                conversation_id,
                ConversationStatus.FINALIZING,
                {"missingSequences": [], "expectedLastSequence": conversation.expectedLastSequence},
            )
            if not transitioned:
                current = await self.repository.get_conversation(conversation_id)
                if not current or current.status != ConversationStatus.FINALIZING:
                    return False
        await self._safe_transition(
            conversation_id,
            ConversationStatus.COMPLETED,
            {"missingSequences": [], "lastError": None},
        )
        return True

    async def _safe_transition(self, conversation_id: str, target: ConversationStatus, updates: dict | None = None) -> bool:
        current = await self.repository.get_conversation(conversation_id)
        if not current or current.status in _TERMINAL_CONVERSATION_STATUSES:
            return False
        if current.status == target:
            if updates:
                await self.repository.db.conversations.update_one(
                    {"_id": current.id, "status": current.status.value},
                    {"$set": {**updates, "updatedAt": utc_now()}},
                )
            return False
        try:
            await self.repository.transition(conversation_id, target, updates)
            return True
        except ValueError as error:
            print("Finalization transition skipped:", {"conversationId": conversation_id, "target": target.value, "error": str(error)})
            return False


def _first_sequence_for_conversation(conversation) -> int:
    return first_sequence_for_conversation(conversation)


def _session_readiness(conversation, chunks, windows) -> tuple[set[int], bool, dict]:
    expected_last = int(conversation.expectedLastSequence)
    first_sequence = first_sequence_for_conversation(conversation)
    present = {chunk.sequenceNumber for chunk in chunks}
    missing = detect_missing_sequences(
        list(present),
        expected_last,
        first_sequence=first_sequence,
    )
    pending = [chunk for chunk in chunks if chunk.sttStatus in {STTStatus.PENDING, STTStatus.PROCESSING}]
    failed = [chunk for chunk in chunks if chunk.sttStatus == STTStatus.FAILED]
    missing_timeout = _missing_sequences_are_terminal(conversation)
    terminal_failed = [chunk.sequenceNumber for chunk in failed if is_terminal_failed_chunk(chunk)]
    retryable_failed = [chunk.sequenceNumber for chunk in failed if chunk.sequenceNumber not in terminal_failed]
    skippable = {
        chunk.sequenceNumber
        for chunk in chunks
        if (chunk.sttStatus == STTStatus.COMPLETED and not is_useful_chunk(chunk))
        or chunk.exclusionReason
        or chunk.sequenceNumber in terminal_failed
    }
    if missing_timeout:
        skippable.update(missing)
    unresolved = bool(pending or retryable_failed or (missing and not missing_timeout))
    empty = [chunk for chunk in chunks if chunk.sttStatus == STTStatus.COMPLETED and not is_useful_chunk(chunk)]
    useful = [chunk for chunk in chunks if chunk.sttStatus == STTStatus.COMPLETED and is_useful_chunk(chunk)]
    useful_windowed = [chunk for chunk in useful if chunk.processingWindowId is not None]
    useful_excluded = [chunk for chunk in useful if chunk.exclusionReason]
    useful_unwindowed = [
        chunk for chunk in useful if chunk.processingWindowId is None and not chunk.exclusionReason
    ]
    incomplete_windows = [window for window in windows if window.status != WindowProcessingStatus.COMPLETED]
    permanently_failed = len(terminal_failed) + (len(missing) if missing_timeout else 0)
    successful = len(useful)
    empty_count = len(empty)
    pending_only = sum(1 for chunk in chunks if chunk.sttStatus == STTStatus.PENDING)
    processing = sum(1 for chunk in chunks if chunk.sttStatus == STTStatus.PROCESSING)
    terminal_sequences = successful + empty_count + permanently_failed
    accounting = {
        "expectedSequences": max(0, expected_last - first_sequence + 1),
        "accountedSequences": len(present) + (len(missing) if missing_timeout else 0),
        "missingSequences": missing,
        "emptyTranscripts": empty_count,
        "failedTranscripts": permanently_failed,
        "pendingTranscripts": len(pending),
        "validTranscripts": successful,
        "validWindowed": len(useful_windowed),
        "validExcluded": len(useful_excluded),
        "validUnwindowed": len(useful_unwindowed),
        "windowsCreated": len(windows),
        "windowsCompleted": sum(1 for window in windows if window.status == WindowProcessingStatus.COMPLETED),
        "windowsPending": sum(1 for window in windows if window.status == WindowProcessingStatus.PENDING),
        "windowsProcessing": sum(1 for window in windows if window.status == WindowProcessingStatus.PROCESSING),
        "windowsFailed": sum(1 for window in windows if window.status == WindowProcessingStatus.FAILED),
        "windowStaleRecoveredCount": 0,
        "unresolvedExpected": len(pending) + len(retryable_failed) + (0 if missing_timeout else len(missing)),
        "permanentFailures": permanently_failed,
        "terminalSequences": terminal_sequences,
        "successfulSequences": successful,
        "emptySequences": empty_count,
        "permanentlyFailedSequences": permanently_failed,
        "pendingSequences": pending_only + processing,
        "retryingSequences": len(retryable_failed),
        "artifactPersistenceGaps": sum(
            1 for window in windows if window.status == WindowProcessingStatus.COMPLETED and window.artifactPersistenceOk is False
        ),
        "incompleteWindows": len(incomplete_windows),
    }
    return skippable, unresolved, accounting


def _public_accounting(accounting: dict) -> dict:
    return {
        "expectedSequences": accounting["expectedSequences"],
        "accountedSequences": accounting["accountedSequences"],
        "emptyTranscripts": accounting["emptyTranscripts"],
        "failedTranscripts": accounting["failedTranscripts"],
        "validTranscripts": accounting["validTranscripts"],
        "validWindowed": accounting["validWindowed"],
        "validUnwindowed": accounting["validUnwindowed"],
        "windowsCreated": accounting["windowsCreated"],
        "windowsCompleted": accounting["windowsCompleted"],
        "windowsPending": accounting["windowsPending"],
        "windowsProcessing": accounting["windowsProcessing"],
        "windowsFailed": accounting["windowsFailed"],
        "unresolvedExpected": accounting["unresolvedExpected"],
        "terminalSequences": accounting["terminalSequences"],
        "successfulSequences": accounting["successfulSequences"],
        "emptySequences": accounting["emptySequences"],
        "permanentlyFailedSequences": accounting["permanentlyFailedSequences"],
        "pendingSequences": accounting["pendingSequences"],
        "retryingSequences": accounting["retryingSequences"],
    }


def _missing_sequences_are_terminal(conversation) -> bool:
    stopped_at = as_utc(conversation.stoppedAt)
    if stopped_at is None and getattr(conversation, "sourceType", None) == "meeting_extension":
        # Node stop always sets expectedLastSequence. If stoppedAt was omitted,
        # still allow a short wait from last conversation update.
        if conversation.expectedLastSequence is not None:
            stopped_at = as_utc(getattr(conversation, "updatedAt", None))
    if stopped_at is None:
        return False
    elapsed = utc_now() - stopped_at
    timeout = settings.FINALIZATION_MISSING_SEQUENCE_TIMEOUT_SECONDS
    if getattr(conversation, "sourceType", None) == "meeting_extension":
        timeout = settings.MEETING_EXTENSION_MISSING_SEQUENCE_TIMEOUT_SECONDS
    return elapsed.total_seconds() >= timeout


def _should_publish_window_job(window, stale_before) -> bool:
    if getattr(window, "extractionSkipped", False) or window.isFinalPartial:
        return False
    if window.status == WindowProcessingStatus.FAILED:
        return True
    if window.status != WindowProcessingStatus.PENDING:
        return False
    if window.queuedAt is None:
        return True
    updated_at = as_utc(window.updatedAt)
    if updated_at is None:
        return True
    return updated_at <= as_utc(stale_before)


def _is_lost_stt_job(chunk, stale_before) -> bool:
    if chunk.sttStatus == STTStatus.PROCESSING:
        return False
    if chunk.sttStatus == STTStatus.COMPLETED:
        return False
    if chunk.sttStatus == STTStatus.FAILED and is_terminal_failed_chunk(chunk):
        return False
    if chunk.sttStatus == STTStatus.FAILED and chunk.sttAttempts >= settings.WORKER_MAX_RETRIES:
        return False
    updated_at = as_utc(getattr(chunk, "updatedAt", None))
    if updated_at is None:
        return True
    return updated_at <= as_utc(stale_before)


def _is_terminal_failed_chunk(chunk) -> bool:
    return is_terminal_failed_chunk(chunk)


def _stt_payload_audio_fields(chunk, audio_chunk: dict | None) -> dict:
    if audio_chunk:
        payload = {
            "filename": audio_chunk.get("filename") or f"{chunk.chunkId}.audio",
            "contentType": audio_chunk.get("contentType") or "audio/wav",
        }
        storage_provider = str(audio_chunk.get("storageProvider") or "").lower()
        s3_bucket = audio_chunk.get("s3Bucket")
        s3_object_key = audio_chunk.get("s3ObjectKey")
        if storage_provider == "s3" or s3_bucket or s3_object_key:
            payload.update(
                {
                    "storageProvider": "s3",
                    "bucket": s3_bucket,
                    "objectKey": s3_object_key,
                }
            )
            return payload
        if use_s3_storage():
            payload.update(_legacy_s3_reference_payload(chunk, audio_chunk))
            return payload
        payload.update(_audio_reference_payload(audio_chunk.get("filePath") or chunk.audioFilePath))
        return payload

    if use_s3_storage():
        return {
            "filename": f"{chunk.chunkId}.audio",
            "contentType": "audio/wav",
            **_legacy_s3_reference_payload(chunk, None),
        }
    return {
        "filename": f"{chunk.chunkId}.audio",
        "contentType": "audio/wav",
        **_audio_reference_payload(chunk.audioFilePath),
    }


def _audio_reference_payload(audio_file_path: str | None) -> dict:
    value = str(audio_file_path or "").strip()
    if value.startswith("s3://"):
        parsed = urlparse(value)
        bucket = parsed.netloc
        object_key = parsed.path.lstrip("/")
        return {
            "storageProvider": "s3",
            "bucket": bucket,
            "objectKey": object_key,
        }
    return {"filePath": value}


def _legacy_s3_reference_payload(chunk, audio_chunk: dict | None) -> dict:
    filename = str((audio_chunk or {}).get("filename") or f"{chunk.chunkId}.audio")
    object_key = build_audio_object_key(
        user_id=str(chunk.userId),
        space_id=str(chunk.spaceId),
        session_id=str(chunk.conversationId),
        job_id=str(chunk.chunkId),
        filename=filename,
    )
    return {
        "storageProvider": "s3",
        "bucket": settings.S3_AUDIO_BUCKET or settings.S3_BUCKET,
        "objectKey": object_key,
    }


def _is_recoverable_s3_retry(chunk, audio_fields: dict) -> bool:
    if str(audio_fields.get("storageProvider") or "").lower() != "s3":
        return False
    error = str(chunk.lastError or "").lower()
    return "missing or empty" in error or "no such file" in error or "resources/audio_jobs" in error


def _is_permanent_audio_failure(chunk) -> bool:
    if getattr(chunk, "failureType", None) and is_terminal_failed_chunk(chunk):
        return True
    return is_permanent_stt_failure(chunk.lastError)


def _envelope_space_id(space_id) -> str:
    """Redis envelopes require a string; extension meetings use empty when unscoped."""
    if space_id is None:
        return ""
    value = str(space_id).strip()
    if not value or value.lower() in {"none", "null", "undefined"}:
        return ""
    return value
