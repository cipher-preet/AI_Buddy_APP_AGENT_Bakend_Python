"""Recall-first meeting candidate extraction. LLM semantics; Python provenance."""

from __future__ import annotations

from typing import Any

from services.conversation.event_pipeline.textutil import stable_id
from services.conversation.meeting_pipeline.harness import normalize_topic
from services.conversation.meeting_pipeline.llm import generate_structured
from services.conversation.meeting_pipeline.schemas import (
    CandidateKind,
    ExtractionWindow,
    MeetingCandidate,
    MeetingCandidateExtractorResponse,
)
from services.llm.errors import provider_pressure
from services.llm.fallback import FallbackLLMProvider
from services.llm.router import LLMCapability, LLMRouter

# Try another provider for empty answers only when the window contains substantial speech.
_EMPTY_RESULT_RETRY_TOKENS = 40

_PROMPT_VERSION = "meeting-candidate-extractor-v1"


class MeetingCandidateExtractor:
    def __init__(self, router: LLMRouter):
        self.router = router
        self.calls = 0
        self.last_provider = "none"
        self.last_model = "none"
        self.window_records_by_id: dict[str, dict[str, Any]] = {}

    async def extract(
        self,
        window: ExtractionWindow,
        *,
        conversation_id: str,
    ) -> list[MeetingCandidate]:
        self.calls += 1
        allowed = set(window.sequence_ids)
        payload = {
            "windowId": window.window_id,
            "windowIndex": window.window_index,
            "sequenceStart": window.sequence_start,
            "sequenceEnd": window.sequence_end,
            "ownedSequenceIds": window.owned_sequence_ids,
            "transcript": window.text,
            "extractionContract": {
                "meaning": "Complete standalone sentence a later reader can understand without the transcript.",
                "subject": "Name the concrete subject (feature, module, rule, document, person's deliverable). Never write 'Speaker N said/will'; speakers are diarization labels, not people.",
                "detail": "Keep concrete values: fields, options, thresholds, numbers, examples, sequences, statuses, conditions, and who/what they apply to.",
                "topic": "Short 2-5 word subject label. Reuse the exact same label for every candidate about the same subject.",
                "noisySpeech": "Transcript is noisy speech-to-text. Recover the intended word only when surrounding context makes it unambiguous; otherwise omit the detail.",
                "openVsDecided": "Unresolved debate or options still being weighed is QUESTION (state the options). A settled choice is DECISION.",
                "split": "A turn that both commits to work and explains how/why/what to include is several candidates, not one ACTION.",
                "recall": "Missing a real commitment, requirement, decision, or important fact is worse than extracting it twice.",
                "action": "Judge intended work from meaning across languages and scripts.",
                "skip": "Do not emit greetings, phone-call chatter, screen/navigation narration, comprehension checks, or fragments whose object cannot be identified.",
            },
        }
        response, provider, model = await generate_structured(
            self.router,
            LLMCapability.SEMANTIC_EXTRACTION,
            _PROMPT_VERSION,
            MeetingCandidateExtractorResponse,
            payload,
            stage="extractor",
            meta={"windowId": window.window_id},
        )
        raw_items = list(response.candidates or [])
        usable = [item for item in raw_items if item.meaning.strip() and _exact_sequences(item.evidenceSequences, allowed)]
        reviewed = bool(window.text.strip())
        recovered_count = 0
        if reviewed:
            self.calls += 1
            review, _, review_model = await generate_structured(
                self.router,
                LLMCapability.SEMANTIC_EXTRACTION,
                "meeting-transcript-coverage-v1",
                MeetingCandidateExtractorResponse,
                {
                    **payload,
                    "alreadyExtracted": [item.model_dump(mode="json", exclude={"candidateId"}) for item in usable],
                },
                stage="transcript_coverage",
                meta={"windowId": window.window_id},
            )
            owned = set(window.owned_sequence_ids or window.sequence_ids)
            additions = [
                item for item in review.candidates
                if item.meaning.strip() and _exact_sequences(item.evidenceSequences, owned)
            ]
            recovered_count = len(additions)
            raw_items.extend(additions)
            if window.token_count >= _EMPTY_RESULT_RETRY_TOKENS and not (usable or recovered_count):
                recovered = await self._ask_strong_fallback(window, payload, str(review_model or model or ""))
                if recovered is not None:
                    response, provider, model = recovered
                    raw_items.extend(response.candidates)
        self.last_provider = str(getattr(provider, "name", None) or provider or "unknown")
        self.last_model = str(model or "unknown")
        diagnostics = getattr(provider, "last_structured_diagnostics", None) or {}
        candidates: list[MeetingCandidate] = []
        dropped_empty_meaning = 0
        dropped_no_evidence = 0
        seen: set[tuple] = set()
        parsed: list[dict[str, Any]] = []
        for index, item in enumerate(raw_items):
            meaning = " ".join(str(item.meaning or "").split())
            evidence = _exact_sequences(item.evidenceSequences, allowed)
            parsed.append(
                {
                    "kind": item.kind.value if hasattr(item.kind, "value") else str(item.kind),
                    "meaning": meaning,
                    "evidenceSequences": list(item.evidenceSequences or []),
                    "keptEvidence": evidence,
                }
            )
            if not meaning:
                dropped_empty_meaning += 1
                continue
            if not evidence:
                dropped_no_evidence += 1
                continue
            kind = item.kind if isinstance(item.kind, CandidateKind) else CandidateKind.FACT
            owner = _optional_text(item.owner)
            due = _optional_text(item.dueDate)
            key = (kind, meaning.casefold(), (owner or "").casefold(), (due or "").casefold(), tuple(sorted(evidence)))
            if key in seen:
                continue
            seen.add(key)
            candidate_id = stable_id(
                "c",
                conversation_id,
                window.window_id,
                kind.value,
                meaning,
                ",".join(str(sequence) for sequence in evidence),
                index,
            )
            candidates.append(
                MeetingCandidate(
                    candidateId=candidate_id,
                    kind=kind,
                    meaning=meaning,
                    evidenceSequences=evidence,
                    owner=owner,
                    dueDate=due,
                    topic=normalize_topic(getattr(item, "topic", None)),
                    sourceWindowId=window.window_id,
                    sourceWindowIndex=window.window_index,
                )
            )
        record = {
            "windowId": window.window_id,
            "sequenceStart": window.sequence_start,
            "sequenceEnd": window.sequence_end,
            "sequenceIds": list(window.sequence_ids),
            "ownedSequenceIds": list(window.owned_sequence_ids),
            "usefulTokenCount": window.token_count,
            "inputCharacterCount": len(window.text or ""),
            "provider": self.last_provider,
            "model": self.last_model,
            "promptVersion": _PROMPT_VERSION,
            "inputTranscript": window.text,
            "rawModelResponse": diagnostics.get("rawContent"),
            "parsedResponse": parsed,
            "candidateCount": len(candidates),
            "coverageReviewed": reviewed,
            "coverageAdditions": recovered_count,
            "rawCandidateCount": len(raw_items),
            "droppedEmptyMeaning": dropped_empty_meaning,
            "droppedNoEvidence": dropped_no_evidence,
            "failureClass": _window_failure_class(
                raw_count=len(raw_items),
                kept=len(candidates),
                dropped_no_evidence=dropped_no_evidence,
                diagnostics=diagnostics,
            ),
            "finishReason": diagnostics.get("finishReason"),
            "inputTokens": diagnostics.get("promptTokens") or diagnostics.get("inputTokens"),
            "outputTokens": diagnostics.get("completionTokens") or diagnostics.get("outputTokens"),
            "latencyMs": diagnostics.get("latencyMs"),
            "retryCount": 0,
            "fallbackProvider": diagnostics.get("provider") if diagnostics.get("fallback") else None,
            "fallbackModel": diagnostics.get("model") if diagnostics.get("fallback") else None,
            "schemaError": diagnostics.get("retryReason") if diagnostics.get("structuredOutputSuccess") is False else None,
            "parsingOutcome": diagnostics.get("parsingOutcome"),
        }
        self.window_records_by_id[window.window_id] = record
        return candidates

    async def _ask_strong_fallback(self, window: ExtractionWindow, payload: dict[str, Any], used_model: str):
        """Ask the next model when the first one returns no notes for a real window."""
        later = _later_models(self.router, used_model)
        if not later:
            return None
        print(
            "Meeting extractor empty answer; trying the next model:",
            {"windowId": window.window_id, "usedModel": used_model, "next": [item.model for item in later]},
        )
        last_error: Exception | None = None
        answered = False
        for item in later:
            self.calls += 1
            single = FallbackLLMProvider(getattr(item.provider, "name", "krutrim"), [item])
            try:
                response, provider, model = await generate_structured(
                    self.router,
                    LLMCapability.SEMANTIC_EXTRACTION,
                    _PROMPT_VERSION,
                    MeetingCandidateExtractorResponse,
                    payload,
                    stage="extractor",
                    meta={"windowId": window.window_id, "strongFallback": True},
                    forced=(single, item.model),
                )
            except Exception as error:
                last_error = error
                print(
                    "Meeting extractor fallback model refused:",
                    {"windowId": window.window_id, "model": item.model, "error": str(error)[:200]},
                )
                continue
            answered = True
            if any(
                row.meaning.strip() and _exact_sequences(row.evidenceSequences, set(window.sequence_ids))
                for row in response.candidates
            ):
                return (response, provider, model)
        if last_error is not None and not answered and provider_pressure(last_error):
            raise last_error
        return None


def _later_models(router, used_model: str):
    method = getattr(router, "_cost_optimized_candidates", None)
    if not callable(method):
        return []
    items = list(method(LLMCapability.SEMANTIC_EXTRACTION) or [])
    later = []
    passed = False
    for item in items:
        if not passed and item.model == used_model:
            passed = True
            continue
        if passed:
            later.append(item)
    if not passed:
        later = [item for item in items if item.model != used_model]
    return later


def _window_failure_class(
    *,
    raw_count: int,
    kept: int,
    dropped_no_evidence: int,
    diagnostics: dict[str, Any],
) -> str | None:
    finish = str(diagnostics.get("finishReason") or "").lower()
    if diagnostics.get("structuredOutputSuccess") is False:
        return "STRUCTURED_OUTPUT_PARSE_LOSS"
    if finish in {"length", "max_tokens", "truncated"}:
        return "OUTPUT_TRUNCATION"
    if diagnostics.get("fallback"):
        return "PROVIDER_RETRY_LOSS"
    if raw_count > 0 and kept == 0 and dropped_no_evidence:
        return "STRUCTURED_OUTPUT_PARSE_LOSS"
    if kept == 0:
        return "MODEL_EXTRACTION_MISS"
    return None


def _exact_sequences(values, allowed: set[int]) -> list[int]:
    sequences: list[int] = []
    seen: set[int] = set()
    for value in values or []:
        try:
            sequence = int(value)
        except (TypeError, ValueError):
            continue
        if sequence not in allowed or sequence in seen:
            continue
        seen.add(sequence)
        sequences.append(sequence)
    return sequences


def _optional_text(value: str | None) -> str | None:
    text = " ".join(str(value or "").split())
    return text or None
