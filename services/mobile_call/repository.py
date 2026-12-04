from __future__ import annotations

import hashlib
import re
from datetime import datetime, timezone
from typing import Any
from uuid import uuid4

from pymongo import ReturnDocument

from apps.api_gateway.config.setting import settings
from services.db.mongo import get_database
from services.schedule_extraction.reminder_schedule import ReminderScheduler
from services.schedule_extraction.schemas import PipelineOutcome, ScheduledReminder
from services.schedule_extraction.writer import ScheduleWriter

THREADS = "call_threads"
TURNS = "call_turns"
_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_REPEATS = {"once", "daily", "weekly", "weekdays", "monthly"}


def _now() -> datetime:
    return datetime.now(timezone.utc)


async def ensure_call_indexes() -> None:
    database = get_database()
    await database[THREADS].create_index([("userId", 1), ("phoneKey", 1)], unique=True)
    await database[THREADS].create_index([("userId", 1), ("lastCallAt", -1), ("_id", -1)])
    await database[TURNS].create_index("sessionId", unique=True)
    await database[TURNS].create_index([("userId", 1), ("threadId", 1), ("endedAt", -1), ("_id", -1)])


class MongoCallRepository:
    def __init__(self, database=None, reminder_saver=None, expected_user: str = ""):
        self.database = database if database is not None else get_database()
        self.reminder_saver = reminder_saver
        self.expected_user = expected_user

    async def get_turn(self, session_id: str) -> dict | None:
        existing = await self.database[TURNS].find_one({"sessionId": session_id})
        if existing is None:
            return None
        if self.expected_user and str(existing.get("userId") or "") not in {"", self.expected_user}:
            return await self._view(existing, held=False)
        if existing.get("status") in {"ready", "empty"}:
            return await self._view(existing, held=False)
        token = uuid4().hex
        claimed = await self.database[TURNS].find_one_and_update(
            {"sessionId": session_id, "status": {"$in": ["processing", "failed"]}},
            {"$set": {"workerToken": token, "claimedAt": _now(), "status": "processing"}},
            return_document=ReturnDocument.AFTER,
        )
        if claimed is None:
            current = await self.database[TURNS].find_one({"sessionId": session_id})
            # Another worker owns this turn. held=True tells the pipeline to stop.
            return await self._view(current, held=True) if current is not None else None
        return await self._view(claimed, held=False)

    async def _view(self, turn: dict, *, held: bool) -> dict:
        thread = await self.database[THREADS].find_one({"_id": turn.get("threadId")})
        return {
            "sessionId": turn.get("sessionId"),
            "userId": str(turn.get("userId") or ""),
            "status": turn.get("status"),
            "workerToken": turn.get("workerToken") or "",
            "held": held,
            "runningSummary": (thread or {}).get("runningSummary") or "",
            "phoneKey": (thread or {}).get("phoneKey") or "",
        }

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
        rollup=None,
        based_on: str | None = None,
    ) -> str:
        query: dict[str, Any] = {"sessionId": session_id, "status": "processing"}
        if token:
            query["workerToken"] = token
        updated = await self.database[TURNS].find_one_and_update(
            query,
            {
                "$set": {
                    "status": status,
                    "transcript": transcript,
                    "summary": summary,
                    "followUps": follow_ups,
                    "reminders": reminders,
                    "error": error,
                    "updatedAt": _now(),
                },
                "$unset": {"workerToken": ""},
            },
        )
        if updated is None:
            return "noop"
        await self._sync_thread(
            thread_id=updated.get("threadId"),
            session_id=session_id,
            status=status,
            ended_at=updated.get("endedAt"),
            call_summary=summary if status == "ready" else "",
            fallback_summary=running_summary,
            based_on=based_on,
            rollup=rollup,
        )
        return status

    async def abandon(self, session_id: str, error: str) -> None:
        updated = await self.database[TURNS].find_one_and_update(
            {"sessionId": session_id, "status": "processing"},
            {
                "$set": {"status": "failed", "error": error[:300], "updatedAt": _now()},
                "$unset": {"workerToken": ""},
            },
        )
        if updated is None:
            return
        await self._sync_thread(
            thread_id=updated.get("threadId"),
            session_id=session_id,
            status="failed",
            ended_at=updated.get("endedAt"),
            call_summary="",
            fallback_summary=None,
            based_on=None,
            rollup=None,
        )

    async def _sync_thread(
        self,
        *,
        thread_id,
        session_id: str,
        status: str,
        ended_at,
        call_summary: str,
        fallback_summary: str | None,
        based_on: str | None,
        rollup,
    ) -> None:
        """Keep an older call from replacing a newer call's summary or status."""
        if thread_id is None:
            return
        for _ in range(4):
            thread = await self.database[THREADS].find_one({"_id": thread_id})
            if thread is None:
                return
            previous = str(thread.get("runningSummary") or "")
            running = previous
            if status == "ready" and (call_summary.strip() or fallback_summary):
                if fallback_summary is not None and previous == (based_on or ""):
                    running = fallback_summary
                elif rollup is not None and call_summary.strip():
                    try:
                        running = await rollup(previous, call_summary)
                    except Exception:
                        running = _join_summaries(previous, call_summary)
                else:
                    running = _join_summaries(previous, call_summary)
            newer = None
            if ended_at is not None:
                newer = await self.database[TURNS].find_one(
                    {
                        "threadId": thread_id,
                        "sessionId": {"$ne": session_id},
                        "endedAt": {"$gt": ended_at},
                    }
                )
            thread_set: dict[str, Any] = {"updatedAt": _now()}
            if status == "ready":
                thread_set["runningSummary"] = running
            if newer is None:
                thread_set["latestStatus"] = status
                if ended_at is not None:
                    thread_set["lastCallAt"] = ended_at
            summary_match: dict[str, Any] = {"_id": thread_id}
            if previous:
                summary_match["runningSummary"] = previous
            else:
                summary_match["$or"] = [
                    {"runningSummary": ""},
                    {"runningSummary": None},
                    {"runningSummary": {"$exists": False}},
                ]
            result = await self.database[THREADS].update_one(summary_match, {"$set": thread_set})
            if getattr(result, "modified_count", 0) or getattr(result, "matched_count", 0):
                return

    async def save_reminders(self, user_id: str, session_id: str, reminders: list[dict]) -> None:
        dated = [item for item in reminders if _dated(item)]
        if not dated:
            return
        saver = self.reminder_saver or save_dated_reminders
        try:
            await saver(self.database, user_id, session_id, dated)
        except Exception:
            return


def _join_summaries(previous: str, summary: str) -> str:
    return "\n\n".join(part for part in (previous.strip(), summary.strip()) if part)


def normalize_time_label(value: str) -> str:
    """Reminders only fire for a clock time like 5:00 PM."""
    text = (value or "").strip()
    clock = re.fullmatch(r"(1[0-2]|[1-9]):([0-5]\d)\s?([AP]M)", text, re.I)
    if clock:
        return f"{int(clock.group(1))}:{clock.group(2)} {clock.group(3).upper()}"
    hour_only = re.fullmatch(r"(1[0-2]|[1-9])\s?([AP]M)", text, re.I)
    if hour_only:
        return f"{int(hour_only.group(1))}:00 {hour_only.group(2).upper()}"
    twenty_four = re.fullmatch(r"([01]?\d|2[0-3]):([0-5]\d)", text)
    if twenty_four:
        hour = int(twenty_four.group(1))
        period = "AM" if hour < 12 else "PM"
        hour12 = hour % 12 or 12
        return f"{hour12}:{twenty_four.group(2)} {period}"
    return ""


def _real_date(value: str) -> bool:
    if not _DATE.fullmatch(value):
        return False
    try:
        datetime.strptime(value, "%Y-%m-%d")
    except ValueError:
        return False
    return True


def _dated(item: dict) -> bool:
    date_key = str(item.get("dateKey") or "").strip()
    time_label = normalize_time_label(str(item.get("timeLabel") or ""))
    return bool(_real_date(date_key) and time_label)


async def save_dated_reminders(database, user_id: str, session_id: str, reminders: list[dict]) -> None:
    writer = ScheduleWriter(
        database,
        ReminderScheduler(),
        ai_calling=settings.SCHEDULE_EXTRACTION_AI_CALLING,
        meeting_remind_before=15,
        deadline_remind_before=60,
        now=_now(),
    )
    scheduled: list[ScheduledReminder] = []
    for item in reminders:
        if not _dated(item):
            continue
        title = str(item.get("title") or "Call reminder").strip()[:80]
        repeat = str(item.get("repeat") or "once").strip().lower()
        if repeat not in _REPEATS:
            repeat = "once"
        time_label = normalize_time_label(str(item.get("timeLabel") or ""))
        fingerprint = hashlib.sha256(
            f"{user_id}|{session_id}|{title}|{item.get('dateKey')}|{time_label}".encode()
        ).hexdigest()[:32]
        scheduled.append(
            ScheduledReminder(
                title=title,
                description=str(item.get("detail") or "")[:500],
                dateKey=str(item["dateKey"]),
                timeLabel=time_label,
                repeat=repeat,
                timeInferred=False,
                evidence=title,
                confidence=0.7,
                fingerprint=fingerprint,
            )
        )
    if scheduled:
        await writer.write_reminders(
            user_id,
            session_id,
            "Asia/Kolkata",
            scheduled,
            PipelineOutcome(name="mobile_call"),
        )
