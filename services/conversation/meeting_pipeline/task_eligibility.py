"""LLM-decided recovery of unpublished intended work as Tasks.

Language-agnostic: no keyword lists. The extractor LLM assigns candidate kinds;
this reviewer LLM decides which unpublished candidates are independently usable
Tasks, and merges paraphrases so the same work is not published twice.

Notes recovery is unchanged and runs after this stage.
"""

from __future__ import annotations

from services.conversation.meeting_pipeline.consolidator import _clip_evidence, _dominant_topic, _optional_text
from services.conversation.meeting_pipeline.harness import (
    CandidateAliases,
    clean_inline,
    clean_multiline,
    compatible_assignments,
    normalize_priority,
    normalize_topic,
    text_key,
)
from services.conversation.meeting_pipeline.ledger import CandidateLedger
from services.conversation.meeting_pipeline.llm import generate_structured
from services.conversation.meeting_pipeline.observability import log_pipeline
from services.conversation.meeting_pipeline.schemas import (
    ArtifactClaim,
    CandidateKind,
    MeetingCandidate,
    MeetingTaskEligibilityResponse,
)
from services.llm.async_runtime import reraise_if_hard_runtime
from services.llm.router import LLMCapability, LLMRouter

# Kinds the extractor LLM may use for executable work. Not a language word list.
_REVIEW_KINDS = frozenset(
    {
        CandidateKind.ACTION,
        CandidateKind.REQUIREMENT,
        CandidateKind.ISSUE,
    }
)
_BATCH_SIZE = 16


class TaskEligibilityReviewer:
    def __init__(self, router: LLMRouter):
        self.router = router
        self.calls = 0
        self.last_provider = "none"
        self.last_model = "none"

    async def review(
        self,
        pending: list[MeetingCandidate],
        existing_tasks: list[ArtifactClaim],
        ledger: CandidateLedger,
        sequence_text: dict[int, str],
    ) -> list[ArtifactClaim]:
        if not pending:
            return []
        approved: list[ArtifactClaim] = []
        existing = [item for item in existing_tasks if item.kind == "task"]
        for offset in range(0, len(pending), _BATCH_SIZE):
            batch = pending[offset : offset + _BATCH_SIZE]
            try:
                batch_approved = await self._review_batch(batch, existing + approved, ledger, sequence_text)
            except Exception as error:
                reraise_if_hard_runtime(error)
                log_pipeline(
                    {
                        "event": "task_eligibility_batch_failed",
                        "batchStart": offset,
                        "batchSize": len(batch),
                        "error": str(error)[:400],
                    }
                )
                continue
            for claim in batch_approved:
                if _task_already_published(claim, existing + approved):
                    continue
                approved.append(claim)
        return approved

    async def _review_batch(
        self,
        pending: list[MeetingCandidate],
        existing_tasks: list[ArtifactClaim],
        ledger: CandidateLedger,
        sequence_text: dict[int, str],
    ) -> list[ArtifactClaim]:
        self.calls += 1
        known_ids = {candidate.candidateId for candidate in pending}
        meeting_sequences = set(sequence_text)
        lookup = {
            str(sequence): sequence_text[sequence]
            for candidate in pending
            for sequence in candidate.evidenceSequences
            if sequence in sequence_text
        }
        aliases = CandidateAliases(pending)
        payload = {
            "existingTasks": [
                {
                    "title": item.title,
                    "description": item.body,
                    "topic": item.topic,
                    "owner": item.owner,
                    "dueDate": item.dueDate,
                }
                for item in existing_tasks
            ],
            "unpublishedCandidates": [
                {
                    "candidateId": aliases.alias(candidate.candidateId),
                    "kind": candidate.kind.value if hasattr(candidate.kind, "value") else str(candidate.kind),
                    "topic": candidate.topic,
                    "meaning": candidate.meaning,
                    "owner": candidate.owner,
                    "dueDate": candidate.dueDate,
                    "evidenceSequences": list(candidate.evidenceSequences),
                }
                for candidate in pending
            ],
            "citedTranscript": lookup,
            "writingContract": {
                "taskTitle": "Imperative verb + specific object. Never 'Speaker will...'.",
                "taskDescription": "2-4 grounded sentences. Never copy the title.",
                "acceptanceCriteria": "One sentence: the observable result that proves completion.",
                "priority": "High | Medium | Low relative to this meeting's main objective; Low when explicitly deferred.",
                "dedupe": "Do not emit a task that repeats an existing task or another approved task.",
            },
        }
        response, provider, model = await generate_structured(
            self.router,
            LLMCapability.HIGH_ACCURACY_REASONING,
            "meeting-task-eligibility-v1",
            MeetingTaskEligibilityResponse,
            payload,
            stage="task_eligibility",
        )
        self.last_provider = str(getattr(provider, "name", None) or provider or "unknown")
        self.last_model = str(model or "unknown")
        approved: list[ArtifactClaim] = []
        for index, item in enumerate(response.tasks or []):
            item.title = aliases.clean_text(item.title)
            item.description = aliases.clean_text(item.description)
            item.acceptanceCriteria = aliases.clean_text(item.acceptanceCriteria)
            item.sourceCandidateIds = aliases.resolve_many(item.sourceCandidateIds, item.evidenceSequences)
            claim = _eligibility_task_claim(item, index, known_ids, ledger, meeting_sequences)
            if claim is None:
                continue
            if _task_already_published(claim, existing_tasks + approved):
                continue
            approved.append(claim)
        return approved


def unpublished_review_candidates(
    artifacts: list[ArtifactClaim],
    ledger: CandidateLedger,
    discarded: set[str] | None = None,
) -> list[MeetingCandidate]:
    cited_by_tasks = {
        str(candidate_id)
        for item in artifacts
        if item.kind == "task"
        for candidate_id in item.sourceCandidateIds
    }
    skip = set(discarded or ())
    pending: list[MeetingCandidate] = []
    for candidate in ledger.candidates:
        if candidate.candidateId in cited_by_tasks or candidate.candidateId in skip:
            continue
        if not _is_review_kind(candidate):
            continue
        if _meaning_already_a_task(candidate, artifacts):
            continue
        pending.append(candidate)
    return pending


def unique_task_claims(artifacts: list[ArtifactClaim]) -> list[ArtifactClaim]:
    """Drop repeated Tasks only. Notes keep their original order and contents."""
    kept: list[ArtifactClaim] = []
    seen_tasks: list[ArtifactClaim] = []
    ranked = sorted(artifacts, key=lambda item: (bool(item.owner) + bool(item.dueDate), len(item.body)), reverse=True)
    for item in ranked:
        if item.kind == "task":
            if _task_already_published(item, seen_tasks):
                continue
            seen_tasks.append(item)
        kept.append(item)
    retained = {id(item) for item in kept}
    return [item for item in artifacts if id(item) in retained]


async def recover_unpublished_actions(
    artifacts: list[ArtifactClaim],
    ledger: CandidateLedger,
    sequence_text: dict[int, str],
    *,
    reviewer: TaskEligibilityReviewer | None = None,
    discarded: set[str] | None = None,
) -> tuple[list[ArtifactClaim], dict[str, int]]:
    """Recover intended work the consolidator under-published.

    The reviewer LLM is the only publisher of recovered tasks. No keyword
    fallback and no blind ACTIONâ†’Task conversion. Does not modify notes.
    Candidates the consolidator discarded as noise are not re-reviewed.
    """
    pending = unpublished_review_candidates(artifacts, ledger, discarded)
    stats = {
        "pendingActionCandidates": len(pending),
        "recoveredTaskCount": 0,
        "eligibilityReviewed": 0,
        "eligibilityApproved": 0,
        "deterministicFallback": 0,
        "eligibilityFailed": 0,
    }
    if not pending or reviewer is None:
        return list(artifacts), stats

    recovered = list(artifacts)
    approved: list[ArtifactClaim] = []
    stats["eligibilityReviewed"] = 1
    try:
        approved = await reviewer.review(pending, recovered, ledger, sequence_text)
        stats["eligibilityApproved"] = len(approved)
    except Exception as error:
        reraise_if_hard_runtime(error)
        stats["eligibilityFailed"] = 1
        log_pipeline(
            {
                "event": "task_eligibility_failed",
                "pendingActionCandidates": len(pending),
                "error": str(error)[:400],
            }
        )
        return recovered, stats

    for claim in approved:
        if _task_already_published(claim, recovered):
            continue
        recovered.append(claim)
        stats["recoveredTaskCount"] += 1
    return recovered, stats


def _eligibility_task_claim(
    item,
    index: int,
    known_ids: set[str],
    ledger: CandidateLedger,
    meeting_sequences: set[int],
) -> ArtifactClaim | None:
    title = clean_inline(item.title)
    body = clean_multiline(item.description)
    if not title:
        return None
    source_ids = [str(value) for value in (item.sourceCandidateIds or []) if str(value) in known_ids]
    if not source_ids:
        return None
    evidence = _clip_evidence(item.evidenceSequences, source_ids, ledger, meeting_sequences)
    if not evidence:
        return None
    if not body or body == title:
        index_map = ledger.by_id()
        meanings = [
            index_map[candidate_id].meaning
            for candidate_id in source_ids
            if candidate_id in index_map and index_map[candidate_id].meaning
        ]
        body = " ".join(meanings) if meanings else title
    return ArtifactClaim(
        artifactKey=f"task:eligible:{index}:{title}",
        kind="task",
        title=title,
        body=body,
        owner=_optional_text(item.owner),
        dueDate=_optional_text(item.dueDate),
        priority=normalize_priority(getattr(item, "priority", None)),
        acceptanceCriteria=clean_inline(getattr(item, "acceptanceCriteria", "")),
        topic=normalize_topic(getattr(item, "topic", None)) or _dominant_topic(source_ids, ledger),
        sourceCandidateIds=source_ids,
        evidenceSequences=evidence,
    )


def _task_already_published(claim: ArtifactClaim, artifacts: list[ArtifactClaim]) -> bool:
    title = text_key(claim.title)
    for item in artifacts:
        if item.kind != "task":
            continue
        if not compatible_assignments([claim, item]) or (claim.owner and not item.owner) or (claim.dueDate and not item.dueDate):
            continue
        if title != text_key(item.title):
            continue
        same_sources = bool(claim.sourceCandidateIds) and set(claim.sourceCandidateIds) == set(item.sourceCandidateIds)
        same_details = text_key(claim.body) == text_key(item.body) and text_key(claim.acceptanceCriteria) == text_key(item.acceptanceCriteria)
        if same_sources or same_details:
            return True
    return False


def _meaning_already_a_task(candidate: MeetingCandidate, artifacts: list[ArtifactClaim]) -> bool:
    seed = text_key(candidate.meaning)
    if not seed:
        return False
    for item in artifacts:
        if item.kind != "task":
            continue
        if not compatible_assignments([candidate, item]) or (candidate.owner and not item.owner) or (candidate.dueDate and not item.dueDate):
            continue
        if seed in {text_key(item.title), text_key(item.body)}:
            return True
    return False


def _is_review_kind(candidate: MeetingCandidate) -> bool:
    kind = candidate.kind
    if isinstance(kind, CandidateKind):
        return kind in _REVIEW_KINDS
    try:
        return CandidateKind(str(kind)) in _REVIEW_KINDS
    except ValueError:
        return False
