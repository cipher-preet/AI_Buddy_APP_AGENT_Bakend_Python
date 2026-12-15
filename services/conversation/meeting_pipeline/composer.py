"""General-purpose composition of user-facing Tasks and Notes.

Atomic candidates are useful for recall. Users need composed artifacts:
- a Task title names one action; the body explains grounded context
- a Note groups related memory into a later-readable explanation

This layer does not invent facts, owners, dates, or sequence IDs. It only
rearranges candidate meanings that already exist on the ledger.
It has no domain keywords, product rules, or meeting-specific templates.

Relatedness comes from the model's topic assignments and source references.
The composer removes exact repetitions and preserves the wording of each point.
"""

from __future__ import annotations

from services.conversation.meeting_pipeline.consolidator import _is_note_kind, _title_from_meaning
from services.conversation.meeting_pipeline.harness import clean_inline, clean_multiline, same_topic, text_key, topic_key
from services.conversation.meeting_pipeline.ledger import CandidateLedger
from services.conversation.meeting_pipeline.schemas import ArtifactClaim, CandidateKind, MeetingCandidate

_MAX_EXTRA = 4
_MAX_CLUSTER = 12
_CONTEXT_KINDS = frozenset(
    {
        CandidateKind.REQUIREMENT,
        CandidateKind.DECISION,
        CandidateKind.FACT,
        CandidateKind.RATIONALE,
        CandidateKind.ISSUE,
    }
)


def compose_artifacts(
    artifacts: list[ArtifactClaim],
    ledger: CandidateLedger,
    meeting_sequences: set[int],
) -> tuple[list[ArtifactClaim], dict[str, int]]:
    tasks = [item for item in artifacts if item.kind == "task"]
    notes = [item for item in artifacts if item.kind == "note"]
    enriched = 0
    composed_tasks: list[ArtifactClaim] = []
    for task in tasks:
        updated, changed = _enrich_task(task, ledger, meeting_sequences)
        composed_tasks.append(updated)
        enriched += int(changed)
    distinct_notes = [note for note in notes if not _restates_task(note, composed_tasks)]
    clustered, merged = _cluster_notes(distinct_notes)
    return [*composed_tasks, *clustered], {
        "tasksEnriched": enriched,
        "notesClustered": merged,
        "redundantNotesDropped": len(notes) - len(distinct_notes),
        "composedTaskCount": len(composed_tasks),
        "composedNoteCount": len(clustered),
    }


def _restates_task(note: ArtifactClaim, tasks: list[ArtifactClaim]) -> bool:
    """Recognize identical notes that repeat a task's claims and sources."""
    sources = set(note.sourceCandidateIds)
    if not sources:
        return False
    return any(
        sources <= set(task.sourceCandidateIds)
        and text_key(note.title) == text_key(task.title)
        and text_key(note.body) == text_key(task.body)
        for task in tasks
    )


def _enrich_task(
    task: ArtifactClaim,
    ledger: CandidateLedger,
    meeting_sequences: set[int],
) -> tuple[ArtifactClaim, bool]:
    if not _is_shallow(task.title, task.body):
        return task, False
    related = _related_context(task, ledger)
    if not related:
        return task, False
    extras: list[str] = []
    source_ids = list(task.sourceCandidateIds)
    evidence = list(task.evidenceSequences)
    seen_ids = set(source_ids)
    seen_seq = set(evidence)
    for candidate in related:
        meaning = clean_inline(candidate.meaning)
        if not meaning or _restated(meaning, [task.title, task.body, *extras]):
            continue
        extras.append(meaning)
        if candidate.candidateId not in seen_ids:
            seen_ids.add(candidate.candidateId)
            source_ids.append(candidate.candidateId)
        for sequence in candidate.evidenceSequences:
            if sequence not in meeting_sequences or sequence in seen_seq:
                continue
            seen_seq.add(sequence)
            evidence.append(sequence)
        if len(extras) >= _MAX_EXTRA:
            break
    body = _compose_body(task.title, task.body, extras)
    changed = body != task.body or source_ids != list(task.sourceCandidateIds)
    if not changed:
        return task, False
    return task.model_copy(update={"body": body, "sourceCandidateIds": source_ids, "evidenceSequences": evidence}), True


def _related_context(
    task: ArtifactClaim,
    ledger: CandidateLedger,
) -> list[MeetingCandidate]:
    """Context for a shallow task: its own cited context first, then same-topic memory."""
    index = ledger.by_id()
    found: list[MeetingCandidate] = []
    seen: set[str] = set()

    def take(candidate: MeetingCandidate) -> None:
        if candidate.candidateId in seen or not clean_inline(candidate.meaning):
            return
        seen.add(candidate.candidateId)
        found.append(candidate)

    for candidate_id in task.sourceCandidateIds:
        candidate = index.get(str(candidate_id))
        if candidate is not None and _is_context_kind(candidate):
            take(candidate)

    for candidate in ledger.candidates:
        if candidate.candidateId in seen or not _is_context_kind(candidate):
            continue
        if same_topic(task.topic, candidate.topic):
            take(candidate)
    return found


def _cluster_notes(notes: list[ArtifactClaim]) -> tuple[list[ArtifactClaim], int]:
    groups: dict[str, list[ArtifactClaim]] = {}
    for note in notes:
        key = topic_key(note.topic)
        groups.setdefault(key or note.artifactKey, []).append(note)
    clustered: list[ArtifactClaim] = []
    for group in groups.values():
        for offset in range(0, len(group), _MAX_CLUSTER):
            batch = group[offset:offset + _MAX_CLUSTER]
            clustered.append(_merge_note_group(batch) if len(batch) > 1 else batch[0])
    return clustered, len(notes) - len(clustered)


def _merge_note_group(group: list[ArtifactClaim]) -> ArtifactClaim:
    ordered = sorted(group, key=lambda item: min(item.evidenceSequences or [10**9]))
    first = _note_lines(ordered[0])
    lead = first[0] if first else clean_inline(ordered[0].title)
    lines: list[str] = []
    for line in first[1:]:
        if not _restated(line, [lead, *lines]):
            lines.append(line)
    source_ids: list[str] = []
    evidence: list[int] = []
    seen_ids: set[str] = set()
    seen_seq: set[int] = set()
    for position, item in enumerate(ordered):
        if position:
            for line in _note_lines(item):
                if not _restated(line, [lead, *lines]):
                    lines.append(line)
        for candidate_id in item.sourceCandidateIds:
            if candidate_id not in seen_ids:
                seen_ids.add(candidate_id)
                source_ids.append(candidate_id)
        for sequence in item.evidenceSequences:
            if sequence not in seen_seq:
                seen_seq.add(sequence)
                evidence.append(sequence)
    topic = next((item.topic for item in ordered if topic_key(item.topic)), None)
    title = _cluster_title(ordered, topic)
    body = "\n".join([lead, *(f"- {line}" for line in lines)]) if lines else lead
    return ArtifactClaim(
        artifactKey=ordered[0].artifactKey,
        kind="note",
        title=title,
        body=body,
        topic=topic,
        sourceCandidateIds=source_ids,
        evidenceSequences=evidence,
    )


def _note_lines(item: ArtifactClaim) -> list[str]:
    return [line.removeprefix("- ") for line in clean_multiline(item.body or item.title).splitlines() if line]


def _restated(line: str, previous: list[str]) -> bool:
    key = text_key(line)
    return any(key == text_key(other) for other in previous)


def _cluster_title(group: list[ArtifactClaim], topic: str | None) -> str:
    if topic and len(topic) <= 80:
        return topic
    title = clean_inline(group[0].title)
    if title and len(title) <= 80:
        return title
    return _title_from_meaning(group[0].body or group[0].title)


def _is_shallow(title: str, body: str) -> bool:
    return not body.strip() or text_key(body) == text_key(title)


def _already_covered(meaning: str, blob: str) -> bool:
    return not meaning.strip() or text_key(meaning) == text_key(blob)


def _compose_body(title: str, lead: str, extras: list[str]) -> str:
    parts: list[str] = []
    for raw in [lead, *extras]:
        text = clean_inline(raw)
        if not text:
            continue
        if any(_already_covered(text, prev) for prev in parts):
            continue
        parts.append(text)
    if extras:
        detailed = [part for part in parts if not _is_shallow(title, part)]
        if detailed:
            parts = detailed
    if not parts:
        return clean_inline(lead) or clean_inline(title)
    return "\n\n".join(parts)


def _is_context_kind(candidate: MeetingCandidate) -> bool:
    kind = candidate.kind
    if isinstance(kind, CandidateKind):
        return kind in _CONTEXT_KINDS
    try:
        return CandidateKind(str(kind)) in _CONTEXT_KINDS
    except ValueError:
        return _is_note_kind(candidate)
