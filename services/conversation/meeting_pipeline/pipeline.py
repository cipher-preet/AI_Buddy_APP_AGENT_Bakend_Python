"""Single semantic path for short and long meetings."""

from __future__ import annotations

import asyncio
import time
from datetime import datetime
from typing import Any

from services.conversation.fingerprints import note_fingerprint, task_fingerprint
from services.conversation.meeting_pipeline.composer import compose_artifacts
from services.conversation.meeting_pipeline.consolidator import GlobalArtifactConsolidator, recover_unpublished_notes
from services.conversation.meeting_pipeline.dates import normalize_supported_due_date
from services.conversation.meeting_pipeline.extractor import MeetingCandidateExtractor
from services.conversation.meeting_pipeline.flags import max_extraction_concurrency, outline_organizer_enabled
from services.conversation.meeting_pipeline.harness import (
    artifact_confidence,
    normalize_priority,
    strip_internal_references,
)
from services.conversation.meeting_pipeline.llm import bind_usage, reset_usage
from services.conversation.meeting_pipeline.invariants import apply_invariant_gate
from services.conversation.meeting_pipeline.ledger import CandidateLedger
from services.conversation.meeting_pipeline.observability import log_artifact, log_pipeline
from services.conversation.meeting_pipeline.organizer import MeetingOutlineOrganizer
from services.conversation.meeting_pipeline.schemas import (
    MeetingCandidate,
    MeetingPipelineResult,
    VerifiedArtifact,
    VerifierVerdict,
)
from services.conversation.meeting_pipeline.task_eligibility import (
    TaskEligibilityReviewer,
    recover_unpublished_actions,
    unique_task_claims,
)
from services.conversation.meeting_pipeline.verifier import ArtifactEvidenceVerifier
from services.conversation.meeting_pipeline.windows import (
    build_extraction_windows,
    covered_sequence_ids,
    turns_from_chunks,
)
from services.conversation.models import EvidenceSpan, ExtractedNote, ExtractedTask, WindowExtractionResult
from services.llm.async_runtime import reraise_if_hard_runtime
from services.llm.errors import provider_pressure
from services.llm.router import LLMRouter


PIPELINE_VERSION = "meeting-extract-compose-verify-v1"
_MAX_WINDOW_ATTEMPTS = 3
# Floor for artifacts without verifier signals. Persistence uses verificationVerdict == SUPPORTED.
COMPAT_CONFIDENCE = 0.5
_PRIORITY_RANK = {"High": 0, "Medium": 1, "Low": 2}


async def run_meeting_pipeline(
    chunks,
    conversation_id: str,
    user_id: str,
    space_id: str,
    *,
    router: LLMRouter,
    extractor: MeetingCandidateExtractor | None = None,
    consolidator: GlobalArtifactConsolidator | None = None,
    verifier: ArtifactEvidenceVerifier | None = None,
    task_eligibility: TaskEligibilityReviewer | None = None,
    organizer: MeetingOutlineOrganizer | None = None,
    meeting_at: datetime | None = None,
) -> MeetingPipelineResult:
    started = time.perf_counter()
    usage: list[dict[str, Any]] = []
    usage_token = bind_usage(usage)
    turns = turns_from_chunks(chunks)
    sequence_text = {turn.sequence_id: turn.raw_text for turn in turns if (turn.raw_text or "").strip()}
    windows = build_extraction_windows(turns, conversation_id=conversation_id)
    extractor = extractor or MeetingCandidateExtractor(router)
    consolidator = consolidator or GlobalArtifactConsolidator(router)
    verifier = verifier or ArtifactEvidenceVerifier(router)
    if task_eligibility is None and callable(getattr(router, "route", None)):
        task_eligibility = TaskEligibilityReviewer(router)
    if organizer is None and outline_organizer_enabled() and callable(getattr(router, "route", None)):
        organizer = MeetingOutlineOrganizer(router)
    ledger = CandidateLedger()
    retries = 0
    window_counts: list[int] = []
    window_records: list[dict[str, Any]] = []
    useful_zero = 0
    max_inflight = 0
    try:
        if windows:
            results = await _extract_windows(
                extractor,
                windows,
                conversation_id,
            )
            retries = results["retries"]
            max_inflight = int(results.get("maxInflight") or 0)
            for window, extracted in zip(windows, results["candidates"]):
                ledger.replace_window(window, extracted)
                window_counts.append(len(extracted))
                record = dict((getattr(extractor, "window_records_by_id", {}) or {}).get(window.window_id) or {})
                if not record:
                    record = {
                        "windowId": window.window_id,
                        "sequenceStart": window.sequence_start,
                        "sequenceEnd": window.sequence_end,
                        "sequenceIds": list(window.sequence_ids),
                        "ownedSequenceIds": list(window.owned_sequence_ids),
                        "usefulTokenCount": window.token_count,
                        "inputCharacterCount": len(window.text or ""),
                        "candidateCount": len(extracted),
                        "promptVersion": "meeting-candidate-extractor-v1",
                    }
                record["retryCount"] = retries
                window_records.append(record)
                if window.owned_sequence_ids and not extracted:
                    useful_zero += 1
                    log_pipeline(
                        {
                            "event": "useful_window_zero_candidates",
                            "windowId": window.window_id,
                            "sequenceStart": window.sequence_start,
                            "sequenceEnd": window.sequence_end,
                            "ownedSequenceIds": list(window.owned_sequence_ids),
                            "candidateCount": 0,
                            "rawCandidateCount": record.get("rawCandidateCount"),
                            "provider": record.get("provider"),
                            "model": record.get("model"),
                            "finishReason": record.get("finishReason"),
                            "schemaError": record.get("schemaError"),
                        }
                    )

        claims, summary, topics = await consolidator.consolidate(ledger, sequence_text)
        consolidated_task_count = sum(1 for item in claims if item.kind == "task")
        consolidated_note_count = sum(1 for item in claims if item.kind == "note")
        # Recover unpublished intended work as Tasks before note recovery so ACTION
        # candidates are not left stranded while notes stay on their own path.
        discarded = set(getattr(consolidator, "last_discarded_ids", None) or ())
        claims, action_recovery = await recover_unpublished_actions(
            claims,
            ledger,
            sequence_text,
            reviewer=task_eligibility,
            discarded=discarded,
        )
        claims = unique_task_claims(claims)
        claims, recovered_notes = recover_unpublished_notes(claims, ledger, set(sequence_text), discarded=discarded)
        claims, composition = compose_artifacts(claims, ledger, set(sequence_text))
        outline: dict[str, int] = {}
        if organizer is not None:
            claims, outline = await organizer.organize(claims, sequence_text)
        verified = await verifier.verify(claims, sequence_text, meeting_at=meeting_at) if claims else []
        accepted, rejected = apply_invariant_gate(
            verified,
            ledger=ledger,
            sequence_text=sequence_text,
            conversation_id=conversation_id,
        )
        tasks = [
            _to_task(item, conversation_id, space_id, sequence_text, meeting_at)
            for item in sorted(
                (item for item in accepted if item.kind == "task"),
                key=lambda item: (_PRIORITY_RANK.get(item.priority or "", 1), min(item.evidenceSequences or [0])),
            )
        ]
        notes = [
            _to_note(item, conversation_id, space_id, sequence_text)
            for item in sorted(
                (item for item in accepted if item.kind == "note"),
                key=lambda item: min(item.evidenceSequences or [0]),
            )
        ]
        if not tasks and not notes:
            rescued_notes, rescued_summary = _notes_from_spoken_lines(
                sequence_text,
                conversation_id,
                space_id,
            )
            if rescued_notes:
                notes = rescued_notes
                summary = rescued_summary
                print(
                    "Meeting transcript kept as notes:",
                    {"conversationId": conversation_id, "noteCount": len(notes)},
                )
        elif notes and not str(summary or "").strip():
            summary = _summary_from_notes(notes)
        duration_ms = int((time.perf_counter() - started) * 1000)
        provider = consolidator.last_provider or extractor.last_provider
        model = consolidator.last_model or extractor.last_model
        usage_records = list(usage)
        input_tokens = sum(int(item.get("inputTokens") or 0) for item in usage_records)
        output_tokens = sum(int(item.get("outputTokens") or 0) for item in usage_records)
        eligibility_calls = int(getattr(task_eligibility, "calls", 0) or 0)
        organizer_calls = int(getattr(organizer, "calls", 0) or 0)
        observability = {
            "session_id": conversation_id,
            "window_count": len(windows),
            "window_sequence_ranges": [
                {"windowId": window.window_id, "start": window.sequence_start, "end": window.sequence_end, "owned": window.owned_sequence_ids}
                for window in windows
            ],
            "extractor_candidate_count_per_window": window_counts,
            "extraction_window_records": window_records,
            "emptyCandidateWindowRate": (useful_zero / len(windows)) if windows else 0.0,
            "usefulWindowsWithZeroCandidates": useful_zero,
            "total_candidate_count": len(ledger.candidates),
            "consolidated_task_count": consolidated_task_count,
            "consolidated_note_count": consolidated_note_count,
            "recovered_note_count": recovered_notes,
            "recovered_task_count": int(action_recovery.get("recoveredTaskCount") or 0),
            "pending_action_candidates": int(action_recovery.get("pendingActionCandidates") or 0),
            "task_eligibility_reviewed": int(action_recovery.get("eligibilityReviewed") or 0),
            "task_eligibility_approved": int(action_recovery.get("eligibilityApproved") or 0),
            "task_eligibility_failed": int(action_recovery.get("eligibilityFailed") or 0),
            "task_deterministic_fallback": int(action_recovery.get("deterministicFallback") or 0),
            "tasks_enriched": composition.get("tasksEnriched", 0),
            "notes_clustered": composition.get("notesClustered", 0),
            "composed_task_count": composition.get("composedTaskCount", 0),
            "composed_note_count": composition.get("composedNoteCount", 0),
            "verified_supported_count": sum(1 for item in verified if item.verdict == VerifierVerdict.SUPPORTED),
            "verified_partial_count": verifier.partial,
            "verified_unsupported_count": sum(1 for item in verified if item.verdict == VerifierVerdict.UNSUPPORTED),
            "rejected_artifact_count": len(rejected),
            "provider": provider,
            "model": model,
            "extractor_provider": extractor.last_provider,
            "extractor_model": extractor.last_model,
            "consolidator_provider": consolidator.last_provider,
            "consolidator_model": consolidator.last_model,
            "task_eligibility_provider": getattr(task_eligibility, "last_provider", "none"),
            "task_eligibility_model": getattr(task_eligibility, "last_model", "none"),
            "verifier_provider": verifier.last_provider,
            "verifier_model": verifier.last_model,
            "retry_count": retries,
            "max_extraction_inflight": max_inflight,
            "processing_duration_ms": duration_ms,
            "extractor_calls": extractor.calls,
            "consolidator_calls": consolidator.calls,
            "consolidator_partitions": int(getattr(consolidator, "last_partition_count", 0) or 0),
            "consolidator_discarded_count": len(discarded),
            "consolidator_unresolved_ids": int(getattr(consolidator, "unresolved_ids", 0) or 0),
            "consolidator_evidence_fallbacks": int(getattr(consolidator, "evidence_fallbacks", 0) or 0),
            "consolidator_dropped_claims": int(getattr(consolidator, "dropped_claims", 0) or 0),
            "coverage_calls": int(getattr(consolidator, "coverage_calls", 0) or 0),
            "coverage_uncovered": int(getattr(consolidator, "coverage_uncovered", 0) or 0),
            "coverage_attached": int(getattr(consolidator, "coverage_attached", 0) or 0),
            "redundant_notes_dropped": composition.get("redundantNotesDropped", 0),
            "outline_calls": organizer_calls,
            "outline_sections_merged": outline.get("sectionsMerged", 0),
            "outline_tasks_merged": outline.get("tasksMerged", 0),
            "outline_near_duplicates_merged": outline.get("nearDuplicatesMerged", 0),
            "outline_off_topic_dropped": outline.get("offTopicDropped", 0),
            "outline_priorities_set": outline.get("prioritiesSet", 0),
            "outline_priorities_banded": outline.get("prioritiesBanded", 0),
            "outline_logistics_dropped": outline.get("logisticsDropped", 0),
            "outline_failed": outline.get("failed", 0),
            "task_eligibility_calls": eligibility_calls,
            "verifier_calls": verifier.calls,
            "repair_calls": getattr(verifier, "repair_calls", 0),
            "model_calls": extractor.calls + consolidator.calls + eligibility_calls + organizer_calls + verifier.calls,
            "transcript_sequence_count": len(sequence_text),
            "consolidator_cited_sequence_count": len(
                {sequence for item in ledger.candidates for sequence in item.evidenceSequences}
            ),
            "ledger_size": len(ledger.candidates),
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "covered_sequences": covered_sequence_ids(windows),
            "pipelineVersion": PIPELINE_VERSION,
        }
        log_pipeline(
            {
                **{key: value for key, value in observability.items() if key != "extraction_window_records"},
                "extraction_window_summaries": [
                    {
                        "windowId": record.get("windowId"),
                        "sequenceStart": record.get("sequenceStart"),
                        "sequenceEnd": record.get("sequenceEnd"),
                        "candidateCount": record.get("candidateCount"),
                        "rawCandidateCount": record.get("rawCandidateCount"),
                        "finishReason": record.get("finishReason"),
                        "schemaError": record.get("schemaError"),
                        "usefulTokenCount": record.get("usefulTokenCount"),
                    }
                    for record in window_records
                ],
            }
        )
        for item in [*accepted, *rejected]:
            log_artifact(
                {
                    "artifact_id": item.artifactKey,
                    "kind": item.kind,
                    "sourceCandidateIds": item.sourceCandidateIds,
                    "evidenceSequences": item.evidenceSequences,
                    "verifier_verdict": item.verdict.value,
                    "reason": item.reason,
                    "owner": item.owner,
                    "dueDate": item.dueDate,
                }
            )
        diagnostics = {
            "pipeline": PIPELINE_VERSION,
            "pipelineVersion": PIPELINE_VERSION,
            "artifactPipelineVersion": PIPELINE_VERSION,
            "pipelineMode": "meeting_pipeline",
            "eventSchemaVersion": "meeting-candidate-v1",
            "promptVersion": "meeting-candidate-extractor-v1,meeting-artifact-consolidator-v1,meeting-artifact-coverage-v1,meeting-task-eligibility-v1,meeting-outline-organizer-v1,meeting-logistics-review-v1,meeting-evidence-verifier-v1",
            "finalSynthesisInvoked": bool(ledger.candidates),
            "finalSynthesisVerdict": "PUBLISH" if tasks or notes else "NO_PUBLISHABLE_ARTIFACTS",
            "qualityAcceptedTaskCount": len(tasks),
            "qualityAcceptedNoteCount": len(notes),
            "validatedSemanticUnitCount": len(ledger.candidates),
            **observability,
        }
        return MeetingPipelineResult(
            tasks=tasks,
            notes=notes,
            candidates=ledger.candidates,
            windows=windows,
            claims=claims,
            verified=accepted,
            rejected=rejected,
            summary=summary,
            topics=topics,
            provider=str(provider),
            model=str(model),
            diagnostics=diagnostics,
            observability=observability,
            usage=usage_records,
            ledgerPayload=ledger.compact_payload(),
        )
    finally:
        reset_usage(usage_token)


def to_window_result(result: MeetingPipelineResult) -> WindowExtractionResult:
    return WindowExtractionResult(
        summary=result.summary,
        topics=result.topics,
        importantFacts=[item.meaning for item in result.candidates[:20]],
        tasks=result.tasks,
        notes=result.notes,
        extractionDiagnostics=result.diagnostics,
    )


async def _extract_windows(
    extractor: MeetingCandidateExtractor,
    windows,
    conversation_id: str,
) -> dict[str, Any]:
    limit = max_extraction_concurrency()
    semaphore = asyncio.Semaphore(limit)
    inflight = 0
    max_inflight = 0
    lock = asyncio.Lock()
    candidates: list[list[MeetingCandidate] | None] = [None] * len(windows)
    errors: list[Exception | None] = [None] * len(windows)
    retries = 0

    async def run_one(index: int) -> None:
        nonlocal inflight, max_inflight
        async with semaphore:
            async with lock:
                inflight += 1
                max_inflight = max(max_inflight, inflight)
            try:
                candidates[index] = await extractor.extract(windows[index], conversation_id=conversation_id)
                errors[index] = None
            except Exception as error:
                reraise_if_hard_runtime(error)
                errors[index] = error
            finally:
                async with lock:
                    inflight -= 1

    pending = list(range(len(windows)))
    attempts = 0
    while pending:
        await asyncio.gather(*(run_one(index) for index in pending))
        failed = [index for index in pending if candidates[index] is None]
        if not failed:
            break
        # The model chain already failed over. Calling it again only repeats the refusal.
        pressured = [index for index in failed if provider_pressure(errors[index])]
        if pressured:
            raise pending_error(errors, pressured)
        pending = failed
        attempts += 1
        retries += len(pending)
        if attempts >= _MAX_WINDOW_ATTEMPTS:
            raise pending_error(errors, pending)
    return {"candidates": candidates, "retries": retries, "maxInflight": max_inflight}


def pending_error(errors: list[Exception | None], pending: list[int]) -> Exception:
    for index in pending:
        if errors[index] is not None:
            return errors[index]  # type: ignore[return-value]
    return RuntimeError("meeting extractor failed after retries")


def _to_task(
    item: VerifiedArtifact,
    conversation_id: str,
    space_id: str,
    sequence_text: dict[int, str],
    meeting_at: datetime | None = None,
) -> ExtractedTask:
    evidence = _evidence_spans(item.evidenceSequences, sequence_text)
    resolved = normalize_supported_due_date(item.dueDate, meeting_at)
    task = ExtractedTask(
        title=strip_internal_references(item.title),
        body=strip_internal_references(_task_body(item)),
        operation="CREATE",
        ownerText=item.owner,
        dueDateText=item.dueDate,
        dueDateResolved=resolved,
        dueDateStatus="resolved" if resolved else ("ambiguous" if item.dueDate else "none"),
        priority=normalize_priority(item.priority),
        confidence=_confidence(item),
        sourceConversationId=conversation_id,
        evidence=evidence,
        origin="explicit",
        changes={
            "acceptanceCriteria": item.acceptanceCriteria or None,
            "topic": item.topic,
            "sourceCandidateIds": list(item.sourceCandidateIds),
            "evidenceVerified": item.verdict == VerifierVerdict.SUPPORTED,
            "verificationVerdict": item.verdict.value,
            "verifierReason": item.reason,
            "fieldSupport": item.fieldSupport.model_dump() if item.fieldSupport else {},
            "pipelineMode": "meeting_pipeline",
            "artifactPipelineVersion": PIPELINE_VERSION,
            "synthesisSource": "llm",
        },
    )
    task.fingerprint = task_fingerprint(space_id, task)
    return task


def _notes_from_spoken_lines(
    sequence_text: dict[int, str],
    conversation_id: str,
    space_id: str,
) -> tuple[list[ExtractedNote], str]:
    """Keep the spoken lines when every model returns an empty candidate list.

    A recorded meeting with real speech is saved with notes and a summary
    taken from the transcript, instead of an empty meeting.
    """
    lines: list[tuple[int, str]] = []
    for sequence in sorted(sequence_text):
        text = " ".join(str(sequence_text.get(sequence) or "").split())
        if len(text.split()) < 8:
            continue
        lines.append((int(sequence), text))
    if sum(len(text.split()) for _, text in lines) < 40:
        return [], ""
    notes: list[ExtractedNote] = []
    for sequence, text in lines[:8]:
        title = text if len(text) <= 90 else text[:87].rsplit(" ", 1)[0]
        body = text if len(text) <= 700 else text[:697].rsplit(" ", 1)[0]
        note = ExtractedNote(
            title=title,
            body=body,
            confidence=0.55,
            sourceConversationId=conversation_id,
            evidence=[EvidenceSpan(sequenceStart=sequence, sequenceEnd=sequence, text=body[:240])],
            artifactId=f"note:transcript:{sequence}",
            sourceWindowId=None,
            debug={"spaceId": space_id, "transcriptRescue": True},
        )
        note.fingerprint = note_fingerprint(space_id, note)
        notes.append(note)
    return notes, _summary_from_notes(notes)


def _summary_from_notes(notes: list[ExtractedNote]) -> str:
    text = " ".join(
        str(note.body or note.title or "").strip()
        for note in notes[:3]
        if note.body or note.title
    )
    text = " ".join(text.split())
    if len(text) <= 500:
        return text
    shortened = text[:497].rsplit(" ", 1)[0]
    return shortened or text[:497]


def _to_note(item: VerifiedArtifact, conversation_id: str, space_id: str, sequence_text: dict[int, str]) -> ExtractedNote:
    evidence = _evidence_spans(item.evidenceSequences, sequence_text)
    note = ExtractedNote(
        title=strip_internal_references(item.title),
        body=strip_internal_references(item.body),
        confidence=_confidence(item),
        sourceConversationId=conversation_id,
        evidence=evidence,
        debug={
            "topic": item.topic,
            "sourceCandidateIds": list(item.sourceCandidateIds),
            "evidenceVerified": item.verdict == VerifierVerdict.SUPPORTED,
            "verificationVerdict": item.verdict.value,
            "verifierReason": item.reason,
            "fieldSupport": item.fieldSupport.model_dump() if item.fieldSupport else {},
            "pipelineMode": "meeting_pipeline",
            "artifactPipelineVersion": PIPELINE_VERSION,
            "synthesisSource": "llm",
        },
    )
    note.fingerprint = note_fingerprint(space_id, note)
    return note


def _task_body(item: VerifiedArtifact) -> str:
    body = (item.body or "").strip()
    criteria = (item.acceptanceCriteria or "").strip()
    if not criteria or criteria.casefold() in body.casefold():
        return body
    return f"{body}\n\nExpected result: {criteria}" if body else f"Expected result: {criteria}"


def _confidence(item: VerifiedArtifact) -> float:
    if item.fieldSupport is None:
        return COMPAT_CONFIDENCE
    return artifact_confidence(
        supported=item.verdict == VerifierVerdict.SUPPORTED,
        field_support=item.fieldSupport.model_dump(),
        repaired=item.repaired,
        source_count=len(item.sourceCandidateIds),
        evidence_count=len(item.evidenceSequences),
    )


def _evidence_spans(sequences: list[int], sequence_text: dict[int, str]) -> list[EvidenceSpan]:
    spans: list[EvidenceSpan] = []
    for sequence in sequences:
        text = (sequence_text.get(sequence) or "").strip() or f"sequence {sequence}"
        spans.append(EvidenceSpan(sequenceStart=sequence, sequenceEnd=sequence, text=text))
    return spans
