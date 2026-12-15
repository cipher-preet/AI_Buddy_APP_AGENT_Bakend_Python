"""Validate the calendar date returned with a verified deadline."""

from datetime import date, datetime

from services.conversation.meeting_pipeline.llm import generate_structured
from services.conversation.meeting_pipeline.schemas import MeetingDeadlineResponse, VerifiedArtifact
from services.llm.async_runtime import reraise_if_hard_runtime
from services.llm.router import LLMCapability, LLMRouter


def normalize_supported_due_date(spoken: str | None, resolved: str | None) -> str | None:
    if not spoken:
        return None
    for value in (spoken.strip(), (resolved or "").strip()):
        try:
            parsed = date.fromisoformat(value)
        except ValueError:
            continue
        if parsed.isoformat() == value:
            return value
    return None


async def resolve_verified_deadlines(
    artifacts: list[VerifiedArtifact], sequence_text: dict[int, str], meeting_at: datetime | None, router: LLMRouter,
) -> list[VerifiedArtifact]:
    pending = {
        index: item for index, item in enumerate(artifacts)
        if item.kind == "task" and item.dueDate and item.fieldSupport.dueDate is True
        and not normalize_supported_due_date(item.dueDate, item.dueDateResolved)
    }
    updated = list(artifacts)
    indexes = list(pending)
    batch_size = 12
    for offset in range(0, len(indexes), batch_size):
        batch = indexes[offset:offset + batch_size]
        payload = {
            "referenceTimestamp": meeting_at.isoformat() if meeting_at else None,
            "referenceDate": meeting_at.date().isoformat() if meeting_at else None,
            "tasks": [
                {
                    "taskId": index,
                    "deadlineWording": pending[index].dueDate,
                    "evidence": [sequence_text[sequence] for sequence in pending[index].evidenceSequences if sequence in sequence_text],
                }
                for index in batch
            ],
        }
        try:
            response, _, _ = await generate_structured(
                router, LLMCapability.VALIDATION, "meeting-deadline-resolution-v1", MeetingDeadlineResponse,
                payload, stage="deadline_resolution",
            )
        except Exception as error:
            reraise_if_hard_runtime(error)
            continue
        returned: dict[int, list[str | None]] = {}
        for row in response.items:
            returned.setdefault(row.taskId, []).append(row.calendarDate)
        for index in batch:
            values = returned.get(index, [])
            if len(values) == 1 and (resolved := normalize_supported_due_date(pending[index].dueDate, values[0])):
                updated[index] = pending[index].model_copy(update={"dueDateResolved": resolved})
    return updated
