from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Awaitable, Callable, Protocol

from apps.api_gateway.config.setting import settings
from services.conversation.meeting_pipeline.llm import generate_structured
from services.daily_briefing.timezones import to_local
from services.llm.router import LLMCapability, LLMRouter
from services.mobile_call.chunker import TranscribedSegment, chunk_text, inspect_wav, join_segments, plan_segments
from services.mobile_call.prompts import CONSOLIDATE_BACKGROUND, EXTRACT_BACKGROUND, ROLLUP_BACKGROUND
from services.mobile_call.schemas import CallExtraction, RunningSummary
from services.queue.streams import NonRetryableQueueError
from services.speech.errors import STTPermanentAudioError


class MobileCallFailed(Exception):
    """Speech or both text providers failed in a way a retry will not fix."""


@dataclass
class MobileCallJob:
    session_id: str
    user_id: str
    phone_key: str = ""
    direction: str = "unknown"
    started_at: str = ""
    ended_at: str = ""
    duration_ms: int = 0
    s3_key: str = ""
    s3_bucket: str = ""


class CallRepository(Protocol):
    async def get_turn(self, session_id: str) -> dict | None: ...

    async def finish(
        self,
        session_id: str,
        *,
        status: str,
        transcript: str,
        summary: str,
        follow_ups: list[dict],
        reminders: list[dict],
        running_summary: str | None,
        error: str,
        token: str = "",
        rollup: Rollup | None = None,
        based_on: str | None = None,
    ) -> str: ...

    async def save_reminders(self, user_id: str, session_id: str, reminders: list[dict]) -> None: ...


Extract = Callable[[str], Awaitable[CallExtraction]]
Consolidate = Callable[[list[CallExtraction]], Awaitable[CallExtraction]]
Rollup = Callable[[str, str], Awaitable[str]]
Transcribe = Callable[[Path], Awaitable[str | TranscribedSegment]]
Split = Callable[[Path, list[tuple[float, float]], Path], Awaitable[list[Path]]]


def _items(values: list[Any]) -> list[dict]:
    dumped: list[dict] = []
    for value in values:
        item = value.model_dump() if hasattr(value, "model_dump") else value
        if not isinstance(item, dict):
            continue
        title = str(item.get("title") or "").strip()
        detail = str(item.get("detail") or "").strip()
        if not title and not detail:
            continue
        dumped.append(item)
    return dumped


async def extract_with_fallback(primary: Extract, fallback: Extract, transcript: str) -> CallExtraction:
    try:
        return await primary(transcript)
    except Exception:
        try:
            return await fallback(transcript)
        except Exception as error:
            raise MobileCallFailed(str(error)[:300]) from error


def _call_calendar(job: MobileCallJob) -> dict[str, str]:
    # Use the same zone as the mobile-call reminder scheduler.
    reminder_time_zone = "Asia/Kolkata"
    calendar = {"reminderTimeZone": reminder_time_zone}
    for key, timestamp in (("localStartDate", job.started_at), ("localEndDate", job.ended_at)):
        try:
            recorded = datetime.fromisoformat(timestamp)
        except ValueError:
            continue
        if recorded.tzinfo is not None:
            calendar[key] = to_local(recorded, reminder_time_zone).date().isoformat()
    return calendar


async def _extract_result(
    router: LLMRouter, prompt: str, payload: dict[str, Any], background: str,
) -> CallExtraction:
    try:
        for instruction in (background, f"{background} The previous response omitted the summary. Return a supported, non-empty summary."):
            response, _, _ = await generate_structured(
                router,
                LLMCapability.SEMANTIC_EXTRACTION,
                prompt,
                CallExtraction,
                payload,
                background=instruction,
                stage="mobile_call",
            )
            result = response if isinstance(response, CallExtraction) else CallExtraction.model_validate(response)
            if result.summary:
                return result
    except Exception as error:
        raise MobileCallFailed(str(error)[:300]) from error
    raise MobileCallFailed("The model returned no call summary.")


async def extract_call(router: LLMRouter, transcript: str, *, job: MobileCallJob | None = None) -> CallExtraction:
    payload: dict[str, Any] = {"transcript": transcript}
    if job is not None:
        payload["callCalendar"] = _call_calendar(job)
    return await _extract_result(router, "mobile_call_extract", payload, EXTRACT_BACKGROUND)


async def consolidate_call(router: LLMRouter, partials: list[CallExtraction]) -> CallExtraction:
    return await _extract_result(
        router,
        "mobile_call_consolidate",
        {"partials": [item.model_dump() for item in partials]},
        CONSOLIDATE_BACKGROUND,
    )


async def rollup_summary(router: LLMRouter, previous: str, summary: str) -> str:
    if not previous.strip() and len(summary) <= 3500:
        return summary.strip()
    response, _, _ = await generate_structured(
        router,
        LLMCapability.SEMANTIC_EXTRACTION,
        "mobile_call_rollup",
        RunningSummary,
        {"previousSummary": previous, "latestSummary": summary},
        background=ROLLUP_BACKGROUND,
        stage="mobile_call",
    )
    text = response.runningSummary if isinstance(response, RunningSummary) else RunningSummary.model_validate(response).runningSummary
    return text.strip() or summary.strip()


async def run_mobile_call(
    job: MobileCallJob,
    audio_path: Path,
    repository: CallRepository,
    *,
    transcribe: Transcribe,
    extract: Extract,
    consolidate: Consolidate,
    rollup: Rollup,
    split: Split | None = None,
    inspect=inspect_wav,
    chunk=chunk_text,
) -> str:
    turn = await repository.get_turn(job.session_id)
    if turn is None:
        raise NonRetryableQueueError("mobile call turn was not created")
    if str(turn.get("userId") or "") not in {"", job.user_id}:
        raise NonRetryableQueueError("mobile call turn belongs to another user")
    if turn.get("held") or turn.get("status") in {"ready", "empty"}:
        return "noop"
    token = str(turn.get("workerToken") or "")

    duration, size = inspect(audio_path)
    if duration < settings.MOBILE_CALL_MIN_AUDIO_SECONDS:
        await repository.finish(
            job.session_id,
            status="empty",
            transcript="",
            summary="",
            follow_ups=[],
            reminders=[],
            running_summary=None,
            error="",
            token=token,
        )
        return "empty"

    spans = plan_segments(
        duration,
        size,
        max_seconds=settings.MOBILE_CALL_MAX_WHOLE_SECONDS,
        max_bytes=settings.MOBILE_CALL_MAX_WHOLE_BYTES,
        segment_seconds=settings.MOBILE_CALL_SEGMENT_SECONDS,
        overlap_seconds=settings.MOBILE_CALL_SEGMENT_OVERLAP_SECONDS,
    )
    splitter = split or _split_beside(audio_path)
    try:
        parts = await splitter(audio_path, spans, audio_path.parent)
        if len(parts) != len(spans):
            raise RuntimeError("The call recording is missing one or more audio segments.")
        pieces: list[tuple[float, str | TranscribedSegment]] = []
        for span, part in zip(spans, parts):
            pieces.append((span[0], await transcribe(part)))
    except STTPermanentAudioError as error:
        await repository.finish(
            job.session_id,
            status="failed",
            transcript="",
            summary="",
            follow_ups=[],
            reminders=[],
            running_summary=None,
            error=str(error)[:300],
            token=token,
        )
        raise NonRetryableQueueError("call audio could not be transcribed") from error

    transcript = join_segments(pieces)
    if not transcript.strip():
        await repository.finish(
            job.session_id,
            status="empty",
            transcript="",
            summary="",
            follow_ups=[],
            reminders=[],
            running_summary=None,
            error="",
            token=token,
        )
        return "empty"

    try:
        pieces_of_text = chunk(transcript, settings.MOBILE_CALL_TEXT_TOKEN_BUDGET)
        if len(pieces_of_text) <= 1:
            extracted = await extract(pieces_of_text[0] if pieces_of_text else transcript)
        else:
            partials = [await extract(piece) for piece in pieces_of_text]
            extracted = await consolidate(partials)
        previous = str(turn.get("runningSummary") or "")
        try:
            running = await rollup(previous, extracted.summary)
        except Exception:
            running = "\n\n".join(part for part in (previous.strip(), extracted.summary.strip()) if part)
    except MobileCallFailed as error:
        await repository.finish(
            job.session_id,
            status="failed",
            transcript=transcript[:200000],
            summary="",
            follow_ups=[],
            reminders=[],
            running_summary=None,
            error=str(error)[:300],
            token=token,
        )
        raise NonRetryableQueueError("call summary failed") from error

    outcome = await repository.finish(
        job.session_id,
        status="ready",
        transcript=transcript[:200000],
        summary=extracted.summary,
        follow_ups=_items(extracted.followUps),
        reminders=_items(extracted.reminders),
        running_summary=running,
        error="",
        token=token,
        rollup=rollup,
        based_on=previous,
    )
    if outcome != "noop":
        await repository.save_reminders(job.user_id, job.session_id, _items(extracted.reminders))
    return outcome


def _split_beside(source: Path) -> Split:
    from services.mobile_call.transcribe import split_wav

    async def _split(path: Path, spans: list[tuple[float, float]], directory: Path) -> list[Path]:
        return await split_wav(path, spans, directory if directory else source.parent)

    return _split
