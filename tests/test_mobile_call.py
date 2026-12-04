from __future__ import annotations

from pathlib import Path

import pytest

from apps.api_gateway.config.setting import settings
from apps.api_gateway.queue_api import ALLOWED_EVENT_TYPES, _stream_for_event
from services.llm.router import LLMCapability
from services.llm.routing_policy import conversation_route_spec
from services.mobile_call.chunker import chunk_text, plan_segments
from services.mobile_call.pipeline import MobileCallFailed, MobileCallJob, extract_with_fallback, run_mobile_call
from services.mobile_call.repository import normalize_time_label
from services.mobile_call.schemas import CallExtraction
from services.prompts.loader import load_prompt
from services.queue.streams import EventEnvelope


class MemoryRepo:
    def __init__(self):
        self.turns = {}
        self.threads = {}
        self.reminders = []

    async def get_turn(self, session_id: str):
        turn = self.turns.get(session_id)
        if turn is None:
            return None
        if turn["status"] in {"ready", "empty"} or turn.get("held"):
            return {**turn, "held": turn["status"] == "processing" or turn.get("held")}
        turn["held"] = True
        turn["workerToken"] = "claim"
        thread = self.threads[turn["threadId"]]
        return {
            **turn,
            "runningSummary": thread["runningSummary"],
            "phoneKey": thread["phoneKey"],
            "held": False,
        }

    async def finish(self, session_id, *, status, transcript, summary, follow_ups, reminders, running_summary, error, token="", **_extra):
        turn = self.turns[session_id]
        if turn["status"] in {"ready", "empty"} or (token and turn.get("workerToken") not in {token, None, ""}):
            return "noop"
        turn.update(
            status=status,
            transcript=transcript,
            summary=summary,
            followUps=follow_ups,
            reminders=reminders,
            error=error,
        )
        thread = self.threads[turn["threadId"]]
        thread["latestStatus"] = status
        if running_summary is not None:
            thread["runningSummary"] = running_summary
        return status

    async def save_reminders(self, user_id, session_id, reminders):
        self.reminders.append((user_id, session_id, reminders))


def _async_text(value: str):
    async def _transcribe(_path: Path) -> str:
        return value

    return _transcribe


def _job() -> MobileCallJob:
    return MobileCallJob(session_id="session-1", user_id="user-1", phone_key="9876543210")


def _repo() -> MemoryRepo:
    repo = MemoryRepo()
    repo.threads["thread-1"] = {"phoneKey": "9876543210", "runningSummary": "Talked about the invoice.", "latestStatus": "processing"}
    repo.turns["session-1"] = {
        "sessionId": "session-1",
        "userId": "user-1",
        "threadId": "thread-1",
        "status": "processing",
        "workerToken": "",
    }
    return repo


async def _noop_split(path, spans, directory):
    return [path for _ in spans]


@pytest.mark.asyncio
async def test_short_audio_is_one_request_and_long_audio_overlaps():
    whole = plan_segments(600, 20 * 1024 * 1024)
    assert whole == [(0.0, 600.0)]
    too_long = plan_segments(600.1, 1024)
    assert len(too_long) > 1
    assert too_long[1][0] == pytest.approx(too_long[0][1] - 2, abs=0.01)
    too_big = plan_segments(30, 20 * 1024 * 1024 + 1)
    assert len(too_big) > 1


def test_text_is_split_only_after_the_token_budget():
    assert chunk_text("A short call.", token_budget=8000) == ["A short call."]
    long_text = "\n".join(f"Sentence {index} about the delivery window." for index in range(400))
    parts = chunk_text(long_text, token_budget=200)
    assert len(parts) > 1
    assert "Sentence 0" in parts[0]
    assert "Sentence 399" in parts[-1]


def test_reminder_times_match_the_notifier():
    assert normalize_time_label("5:00 PM") == "5:00 PM"
    assert normalize_time_label("17:05") == "5:05 PM"
    assert normalize_time_label("9am") == "9:00 AM"
    assert normalize_time_label("sometime") == ""


def test_schema_drops_unknown_shape_and_keeps_the_three_results():
    parsed = CallExtraction.model_validate(
        {
            "summary": "Asked for the bill.",
            "followUps": [{"title": "Send the bill", "detail": "Email it"}],
            "reminders": [{"title": "Pay", "dateKey": "2026-12-10", "timeLabel": "5:00 PM", "repeat": "once"}],
        }
    )
    assert parsed.summary == "Asked for the bill."
    assert parsed.followUps[0].title == "Send the bill"
    assert parsed.reminders[0].dateKey == "2026-12-10"


def test_text_route_matches_the_meeting_extractor():
    route = conversation_route_spec(LLMCapability.SEMANTIC_EXTRACTION)
    assert route[0] == (settings.CONVERSATION_SEMANTIC_PROVIDER, settings.CONVERSATION_SEMANTIC_MODEL)
    assert route[0][0] == "mistral"
    assert any(provider == "krutrim" for provider, _model in route)


@pytest.mark.asyncio
async def test_provider_fallback_tries_the_second_model():
    async def primary(_text):
        raise RuntimeError("mistral down")

    async def fallback(_text):
        return CallExtraction(summary="from fallback")

    parsed = await extract_with_fallback(primary, fallback, "hello")
    assert parsed.summary == "from fallback"

    async def also_down(_text):
        raise RuntimeError("krutrim down")

    with pytest.raises(MobileCallFailed):
        await extract_with_fallback(primary, also_down, "hello")


@pytest.mark.asyncio
async def test_empty_transcript_skips_the_model(tmp_path: Path):
    audio = tmp_path / "call.wav"
    audio.write_bytes(b"RIFF")
    repo = _repo()
    calls = {"extract": 0}

    async def transcribe(_path):
        return "   "

    async def extract(_text):
        calls["extract"] += 1
        return CallExtraction(summary="should not run")

    outcome = await run_mobile_call(
        _job(),
        audio,
        repo,
        transcribe=transcribe,
        extract=extract,
        consolidate=extract,
        rollup=lambda previous, summary: f"{previous}\n{summary}",
        split=_noop_split,
        inspect=lambda _path: (30.0, 1024),
    )
    assert outcome == "empty"
    assert calls["extract"] == 0
    assert repo.turns["session-1"]["summary"] == ""
    assert repo.threads["thread-1"]["phoneKey"] == "9876543210"


@pytest.mark.asyncio
async def test_rollup_keeps_the_number_and_appends_the_new_call(tmp_path: Path):
    audio = tmp_path / "call.wav"
    audio.write_bytes(b"RIFF")
    repo = _repo()
    transcribed = []

    async def transcribe(path):
        transcribed.append(path.name)
        return "Please send the invoice tomorrow at 4 PM."

    async def extract(text):
        return CallExtraction(
            summary="Send the invoice.",
            followUps=[{"title": "Send invoice", "detail": ""}],
            reminders=[{"title": "Invoice", "dateKey": "2026-12-05", "timeLabel": "4:00 PM", "repeat": "once"}],
        )

    async def rollup(previous, summary):
        return f"{previous} {summary}".strip()

    outcome = await run_mobile_call(
        _job(),
        audio,
        repo,
        transcribe=transcribe,
        extract=extract,
        consolidate=extract,
        rollup=rollup,
        split=_noop_split,
        inspect=lambda _path: (30.0, 1024),
    )
    assert outcome == "ready"
    assert transcribed == ["call.wav"]
    thread = repo.threads["thread-1"]
    assert thread["phoneKey"] == "9876543210"
    assert "Talked about the invoice." in thread["runningSummary"]
    assert "Send the invoice." in thread["runningSummary"]
    assert repo.reminders[0][2][0]["timeLabel"] == "4:00 PM"


@pytest.mark.asyncio
async def test_duplicate_ready_session_does_not_run_again(tmp_path: Path):
    audio = tmp_path / "call.wav"
    audio.write_bytes(b"RIFF")
    repo = _repo()
    repo.turns["session-1"]["status"] = "ready"
    calls = {"extract": 0}

    async def extract(_text):
        calls["extract"] += 1
        return CallExtraction(summary="again")

    outcome = await run_mobile_call(
        _job(),
        audio,
        repo,
        transcribe=lambda _path: "hello",
        extract=extract,
        consolidate=extract,
        rollup=lambda _previous, summary: summary,
        split=_noop_split,
        inspect=lambda _path: (30.0, 1024),
    )
    assert outcome == "noop"
    assert calls["extract"] == 0


@pytest.mark.asyncio
async def test_long_transcript_consolidates_text_without_more_audio(tmp_path: Path):
    audio = tmp_path / "call.wav"
    audio.write_bytes(b"RIFF")
    repo = _repo()
    seen = []

    async def extract(text):
        seen.append(text)
        return CallExtraction(summary=text)

    async def consolidate(partials):
        seen.append("consolidate")
        return CallExtraction(summary=" + ".join(item.summary for item in partials))

    await run_mobile_call(
        _job(),
        audio,
        repo,
        transcribe=_async_text("one long transcript"),
        extract=extract,
        consolidate=consolidate,
        rollup=lambda _previous, summary: summary,
        split=_noop_split,
        inspect=lambda _path: (30.0, 1024),
        chunk=lambda _text, _budget: ["part-a", "part-b"],
    )
    assert seen == ["part-a", "part-b", "consolidate"]
    assert repo.turns["session-1"]["summary"] == "part-a + part-b"


def test_call_summary_prompts_are_loadable():
    for name in ("mobile_call_extract", "mobile_call_consolidate", "mobile_call_rollup"):
        text = load_prompt(name)
        assert "summary" in text.lower()
        assert len(text) > 40


def test_queue_accepts_the_mobile_call_event_and_rejects_an_unknown_stream():
    assert "mobile.call.recording.ready" in ALLOWED_EVENT_TYPES
    event = EventEnvelope(
        eventType="mobile.call.recording.ready",
        correlationId="session-1",
        userId="user-1",
        spaceId="",
        conversationId="session-1",
        payload={"sessionId": "session-1"},
    )
    assert _stream_for_event({}, event) == settings.REDIS_MOBILE_CALL_STREAM
    assert _stream_for_event({"targetStream": settings.REDIS_MOBILE_CALL_STREAM}, event) == settings.REDIS_MOBILE_CALL_STREAM
    with pytest.raises(ValueError, match="not allowed"):
        _stream_for_event({"targetStream": "buddy:not-a-real-stream"}, event)
    with pytest.raises(ValueError, match="unsupported"):
        _stream_for_event({}, event.model_copy(update={"eventType": "mobile.call.unknown"}))
