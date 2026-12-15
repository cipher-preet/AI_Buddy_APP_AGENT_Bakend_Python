"""Meeting-wide outline pass over composed artifacts.

Partitioned consolidation sees one slice of the meeting at a time, so it tends to
publish one note per sub-point and to rate priority locally. This pass sees every
draft artifact at once (titles, short bodies, and the transcript lines they cite) and returns structural
decisions: which notes form one topic section, which tasks are the same unit of
work, which artifacts are side conversation, and meeting-relative priorities.

The LLM never rewrites content here. Merges are applied deterministically from
existing bodies, sources, and evidence; the evidence verifier runs afterwards.
Any failure leaves the artifacts unchanged.
"""

from __future__ import annotations

import math

from services.conversation.meeting_pipeline.composer import _already_covered, _merge_note_group
from services.conversation.meeting_pipeline.harness import (
    clean_inline,
    clean_multiline,
    compatible_assignments,
    normalize_priority,
    normalize_topic,
    strip_internal_references,
    text_key,
)
from services.conversation.meeting_pipeline.llm import generate_structured
from services.conversation.meeting_pipeline.observability import log_pipeline
from services.conversation.meeting_pipeline.schemas import (
    ArtifactClaim,
    MeetingLogisticsResponse,
    MeetingOutlineResponse,
)
from services.llm.async_runtime import reraise_if_hard_runtime
from services.llm.router import LLMCapability, LLMRouter

_MIN_ARTIFACTS = 3
_BODY_PREVIEW = 320
_EVIDENCE_LINES = 3
_EVIDENCE_CHARS = 240
_MAX_OFF_TOPIC_SHARE = 0.25
# Merging more tasks than this produces an umbrella task that is no longer assignable.
_MAX_TASK_MERGE = 3
# Priority is a rank, not a label the model can apply to everything.
_MIN_BANDS = 4
_HIGH_SHARE = 0.25
_PRIORITY_ORDER = {"High": 0, "Medium": 1, "Low": 2}


class MeetingOutlineOrganizer:
    def __init__(self, router: LLMRouter):
        self.router = router
        self.calls = 0
        self.last_provider = "none"
        self.last_model = "none"

    async def organize(
        self,
        artifacts: list[ArtifactClaim],
        sequence_text: dict[int, str] | None = None,
    ) -> tuple[list[ArtifactClaim], dict[str, int]]:
        stats = _empty_stats()
        if len(artifacts) < _MIN_ARTIFACTS:
            return artifacts, stats
        notes = [item for item in artifacts if item.kind == "note"]
        tasks = [item for item in artifacts if item.kind == "task"]
        note_ids = {f"N{index}": item for index, item in enumerate(notes, start=1)}
        task_ids = {f"T{index}": item for index, item in enumerate(tasks, start=1)}
        payload = {
            "notes": [_preview(key, item, sequence_text) for key, item in note_ids.items()],
            "tasks": [_preview(key, item, sequence_text) for key, item in task_ids.items()],
        }
        self.calls += 1
        try:
            response, provider, model = await generate_structured(
                self.router,
                LLMCapability.FINAL_SYNTHESIS,
                "meeting-outline-organizer-v1",
                MeetingOutlineResponse,
                payload,
                stage="outline_organizer",
            )
        except Exception as error:
            reraise_if_hard_runtime(error)
            stats["failed"] = 1
            log_pipeline({"event": "outline_organizer_failed", "error": str(error)[:400]})
            return artifacts, stats
        self.last_provider = str(getattr(provider, "name", None) or provider or "unknown")
        self.last_model = str(model or "unknown")
        organized, stats = apply_outline(response, note_ids, task_ids, stats)
        return await self._drop_logistics(organized, sequence_text, stats)

    async def _drop_logistics(
        self,
        artifacts: list[ArtifactClaim],
        sequence_text: dict[int, str] | None,
        stats: dict[str, int],
    ) -> tuple[list[ArtifactClaim], dict[str, int]]:
        """Review low-priority work that has no explicit owner-and-deadline assignment."""
        review = [
            item for item in artifacts
            if item.kind == "task" and item.priority != "High" and not _has_explicit_assignment(item)
        ]
        if len(review) < 2 or not sequence_text:
            return artifacts, stats
        notes = [item for item in artifacts if item.kind == "note"]
        ids = {f"L{index}": item for index, item in enumerate(review, start=1)}
        payload = {
            "meetingSubject": [item.title for item in notes if item.title][:24],
            "candidates": [_preview(key, item, sequence_text) for key, item in ids.items()],
        }
        self.calls += 1
        try:
            response, provider, model = await generate_structured(
                self.router,
                LLMCapability.FINAL_SYNTHESIS,
                "meeting-logistics-review-v1",
                MeetingLogisticsResponse,
                payload,
                stage="logistics_review",
            )
        except Exception as error:
            reraise_if_hard_runtime(error)
            stats["logisticsFailed"] = 1
            log_pipeline({"event": "logistics_review_failed", "error": str(error)[:400]})
            return artifacts, stats
        self.last_provider = str(getattr(provider, "name", None) or provider or "unknown")
        self.last_model = str(model or "unknown")
        limit = max(1, int(len(review) * _MAX_OFF_TOPIC_SHARE))
        drop = []
        for value in response.offTopicIds:
            key = _ref(value)
            if key in ids and key not in drop:
                drop.append(key)
        if len(drop) > limit:
            log_pipeline({"event": "logistics_review_capped", "dropped": len(drop), "limit": limit})
            drop = drop[:limit]
        stats["logisticsDropped"] = len(drop)
        removed = {id(ids[key]) for key in drop}
        return [item for item in artifacts if id(item) not in removed], stats


def apply_outline(
    response: MeetingOutlineResponse,
    note_ids: dict[str, ArtifactClaim],
    task_ids: dict[str, ArtifactClaim],
    stats: dict[str, int] | None = None,
) -> tuple[list[ArtifactClaim], dict[str, int]]:
    stats = {**_empty_stats(), **(stats or {})}
    total = len(note_ids) + len(task_ids)
    off_topic = {key for key in (_ref(value) for value in response.offTopicIds) if key in note_ids or key in task_ids}
    off_topic.difference_update(key for key, item in task_ids.items() if _has_explicit_assignment(item))
    if len(off_topic) > max(1, int(total * _MAX_OFF_TOPIC_SHARE)):
        off_topic = set()
    stats["offTopicDropped"] = len(off_topic)

    priorities = {_ref(item.taskId): normalize_priority(item.priority) for item in response.priorities}
    tasks: dict[str, ArtifactClaim] = {}
    for key, task in task_ids.items():
        if key in off_topic:
            continue
        priority = priorities.get(key)
        if priority:
            stats["prioritiesSet"] += 1
            task = task.model_copy(update={"priority": priority})
        tasks[key] = task

    groups: list[tuple[ArtifactClaim, list[str]]] = []
    used: set[str] = set()
    for merge in response.taskMerges:
        keys = _unique(merge.taskIds, tasks, used)
        claims = [tasks[key] for key in keys]
        if len(keys) < 2 or len(keys) > _MAX_TASK_MERGE:
            stats["umbrellaMergesRejected"] += int(len(keys) > _MAX_TASK_MERGE)
            continue
        if not compatible_assignments(claims):
            continue
        used.update(keys)
        merged = _merge_tasks(claims, merge.title)
        explicit = next((priorities[key] for key in keys if priorities.get(key)), None)
        groups.append((merged.model_copy(update={"priority": explicit}) if explicit else merged, keys))
        stats["tasksMerged"] += len(keys) - 1
    groups.extend((task, [key]) for key, task in tasks.items() if key not in used)
    groups = _collapse_near_duplicates(groups, stats)
    groups = _apply_priority_bands(groups, response.rankedTaskIds, priorities, stats)
    out_tasks = [task for task, _keys in groups]

    notes = {key: note for key, note in note_ids.items() if key not in off_topic}
    out_notes: list[ArtifactClaim] = []
    used = set()
    for section in response.sections:
        keys = _unique(section.noteIds, notes, used)
        if not keys:
            continue
        used.update(keys)
        title = clean_inline(strip_internal_references(section.title))
        group = [notes[key] for key in keys]
        if title:
            group = [note.model_copy(update={"topic": normalize_topic(title) or note.topic}) for note in group]
        if len(group) == 1:
            note = group[0]
            out_notes.append(note.model_copy(update={"title": title}) if title and len(title) <= 80 else note)
            continue
        out_notes.append(_merge_note_group(group))
        stats["sectionsMerged"] += len(group) - 1
    out_notes.extend(note for key, note in notes.items() if key not in used)
    return [*out_tasks, *out_notes], stats


def _empty_stats() -> dict[str, int]:
    return {
        "sectionsMerged": 0,
        "tasksMerged": 0,
        "nearDuplicatesMerged": 0,
        "umbrellaMergesRejected": 0,
        "offTopicDropped": 0,
        "prioritiesSet": 0,
        "prioritiesBanded": 0,
        "logisticsDropped": 0,
        "logisticsFailed": 0,
        "failed": 0,
    }


def _preview(key: str, item: ArtifactClaim, sequence_text: dict[int, str] | None = None) -> dict:
    body = clean_inline(item.body)
    row = {"id": key, "title": item.title, "topic": item.topic, "body": body[:_BODY_PREVIEW]}
    if item.kind == "task":
        row.update(priority=item.priority, owner=item.owner, dueDate=item.dueDate)
    evidence = _evidence_lines(item, sequence_text)
    if evidence:
        row["evidence"] = evidence
    return row


def _has_explicit_assignment(item: ArtifactClaim) -> bool:
    return bool(item.owner and item.dueDate)


def _evidence_lines(item: ArtifactClaim, sequence_text: dict[int, str] | None) -> list[str]:
    """Cited transcript lines, so off-topic judgment uses what was said, not the title."""
    if not sequence_text:
        return []
    lines: list[str] = []
    if item.evidenceSequences:
        preceding = clean_inline(sequence_text.get(min(item.evidenceSequences) - 1))
        if preceding:
            lines.append(preceding[:_EVIDENCE_CHARS])
    for sequence in item.evidenceSequences:
        text = clean_inline(sequence_text.get(sequence))
        if not text:
            continue
        lines.append(text[:_EVIDENCE_CHARS])
        if len(lines) >= _EVIDENCE_LINES + 1:
            break
    return lines


def _apply_priority_bands(
    groups: list[tuple[ArtifactClaim, list[str]]],
    ranked_ids: list[str],
    categorical: dict[str, str | None],
    stats: dict[str, int],
) -> list[tuple[ArtifactClaim, list[str]]]:
    """Keep High for the top slice of the meeting's own ranking. Explicit Low stays Low."""
    if len(groups) < _MIN_BANDS:
        return groups
    high_cap = max(1, math.ceil(len(groups) * _HIGH_SHARE))
    rank = {_ref(value): index for index, value in enumerate(ranked_ids)}

    def importance(keys: list[str], claim: ArtifactClaim) -> tuple[int, int]:
        positions = [rank[key] for key in keys if key in rank]
        if positions:
            return (0, min(positions))
        label = categorical.get(keys[0]) or claim.priority or ""
        return (1, _PRIORITY_ORDER.get(label, len(_PRIORITY_ORDER)))

    updated = list(groups)
    high_given = 0
    changed = 0
    for index in sorted(range(len(groups)), key=lambda item: importance(groups[item][1], groups[item][0])):
        claim, keys = groups[index]
        labels = [categorical[key] for key in keys if categorical.get(key)]
        priority = "Low" if labels and all(label == "Low" for label in labels) else None
        if priority is None:
            if high_given < high_cap:
                priority = "High"
                high_given += 1
            else:
                priority = "Medium"
        if priority != claim.priority:
            changed += 1
            claim = claim.model_copy(update={"priority": priority})
        updated[index] = (claim, keys)
    stats["prioritiesBanded"] = changed
    return updated


def _collapse_near_duplicates(
    groups: list[tuple[ArtifactClaim, list[str]]],
    stats: dict[str, int],
) -> list[tuple[ArtifactClaim, list[str]]]:
    """Only the outline model decides whether differently worded tasks are the same work."""
    by_text: dict[tuple[str, ...], list[tuple[ArtifactClaim, list[str]]]] = {}
    for claim, keys in groups:
        identity = tuple(text_key(value) for value in (
            claim.title, claim.body, claim.acceptanceCriteria, claim.owner, claim.dueDate, claim.topic,
        ))
        by_text.setdefault(identity, []).append((claim, keys))
    collapsed: list[tuple[ArtifactClaim, list[str]]] = []
    for identical in by_text.values():
        if len(identical) == 1:
            collapsed.extend(identical)
            continue
        merged = _merge_tasks([item for item, _ in identical], identical[0][0].title)
        collapsed.append((merged, [key for _, keys in identical for key in keys]))
        stats["nearDuplicatesMerged"] += len(identical) - 1
    collapsed.sort(key=lambda item: min(item[0].evidenceSequences or [10**9]))
    return collapsed


def _ref(value: object) -> str:
    return str(value or "").strip().upper()


def _unique(values: list[str], pool: dict[str, ArtifactClaim], used: set[str]) -> list[str]:
    keys: list[str] = []
    for value in values:
        key = _ref(value)
        if key in pool and key not in used and key not in keys:
            keys.append(key)
    return keys


def _merge_tasks(group: list[ArtifactClaim], title: str) -> ArtifactClaim:
    ordered = sorted(group, key=lambda item: min(item.evidenceSequences or [10**9]))
    lead = ordered[0]
    parts: list[str] = []
    criteria: list[str] = []
    source_ids: list[str] = []
    evidence: list[int] = []
    for item in ordered:
        text = clean_multiline(item.body) or clean_inline(item.title)
        if text and not any(_already_covered(text, prev) for prev in parts):
            parts.append(text)
        accept = clean_inline(item.acceptanceCriteria)
        if accept and not any(_already_covered(accept, prev) for prev in criteria):
            criteria.append(accept)
        source_ids.extend(value for value in item.sourceCandidateIds if value not in source_ids)
        evidence.extend(value for value in item.evidenceSequences if value not in evidence)
    ranked = [item.priority for item in ordered if item.priority in _PRIORITY_ORDER]
    clean_title = clean_inline(strip_internal_references(title))
    return lead.model_copy(
        update={
            "title": clean_title if clean_title and len(clean_title) <= 120 else lead.title,
            "body": "\n\n".join(parts),
            "acceptanceCriteria": "\n".join(criteria),
            "sourceCandidateIds": source_ids,
            "evidenceSequences": evidence,
            "owner": next((item.owner for item in ordered if item.owner), None),
            "dueDate": next((item.dueDate for item in ordered if item.dueDate), None),
            "priority": min(ranked, key=_PRIORITY_ORDER.__getitem__) if ranked else lead.priority,
        }
    )
