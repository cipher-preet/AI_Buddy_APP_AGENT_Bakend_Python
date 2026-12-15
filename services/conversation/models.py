from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Literal

from bson import ObjectId
from pydantic import BaseModel, Field, field_validator, model_validator


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def as_utc(value: datetime | None) -> datetime | None:
    """Treat Mongo naive datetimes as UTC so they can be compared with utc_now()."""
    if value is None:
        return None
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


class UtcAwareModel(BaseModel):
    @field_validator("*", mode="before")
    @classmethod
    def _coerce_utc_datetimes(cls, value):
        if isinstance(value, datetime):
            return as_utc(value)
        return value


def new_id(prefix: str | None = None) -> ObjectId:
    return ObjectId()


class ConversationStatus(str, Enum):
    RECORDING = "RECORDING"
    STOP_REQUESTED = "STOP_REQUESTED"
    WAITING_FOR_TRANSCRIPTS = "WAITING_FOR_TRANSCRIPTS"
    FINALIZING = "FINALIZING"
    READY_FOR_PROCESSING = "READY_FOR_PROCESSING"
    PROCESSING = "PROCESSING"
    VALIDATING = "VALIDATING"
    COMPLETED = "COMPLETED"
    PARTIAL = "PARTIAL"
    RETRY_PENDING = "RETRY_PENDING"
    FAILED = "FAILED"


VALID_TRANSITIONS: dict[ConversationStatus, set[ConversationStatus]] = {
    ConversationStatus.RECORDING: {
        ConversationStatus.STOP_REQUESTED,
        ConversationStatus.WAITING_FOR_TRANSCRIPTS,
        ConversationStatus.FAILED,
    },
    ConversationStatus.STOP_REQUESTED: {
        ConversationStatus.WAITING_FOR_TRANSCRIPTS,
        ConversationStatus.FINALIZING,
        ConversationStatus.READY_FOR_PROCESSING,
        ConversationStatus.PARTIAL,
        ConversationStatus.RETRY_PENDING,
        ConversationStatus.FAILED,
    },
    ConversationStatus.WAITING_FOR_TRANSCRIPTS: {
        ConversationStatus.FINALIZING,
        ConversationStatus.READY_FOR_PROCESSING,
        ConversationStatus.PROCESSING,
        ConversationStatus.PARTIAL,
        ConversationStatus.RETRY_PENDING,
        ConversationStatus.FAILED,
    },
    ConversationStatus.READY_FOR_PROCESSING: {
        ConversationStatus.PROCESSING,
        ConversationStatus.RETRY_PENDING,
        ConversationStatus.FAILED,
    },
    ConversationStatus.PROCESSING: {
        ConversationStatus.VALIDATING,
        ConversationStatus.FINALIZING,
        ConversationStatus.RETRY_PENDING,
        ConversationStatus.FAILED,
    },
    ConversationStatus.FINALIZING: {
        ConversationStatus.WAITING_FOR_TRANSCRIPTS,
        ConversationStatus.READY_FOR_PROCESSING,
        ConversationStatus.PROCESSING,
        ConversationStatus.PARTIAL,
        ConversationStatus.COMPLETED,
        ConversationStatus.FAILED,
    },
    ConversationStatus.VALIDATING: {
        ConversationStatus.COMPLETED,
        ConversationStatus.PARTIAL,
        ConversationStatus.RETRY_PENDING,
        ConversationStatus.FAILED,
    },
    ConversationStatus.PARTIAL: {
        ConversationStatus.PROCESSING,
        ConversationStatus.RETRY_PENDING,
        ConversationStatus.FAILED,
        ConversationStatus.COMPLETED,
    },
    ConversationStatus.RETRY_PENDING: {
        ConversationStatus.WAITING_FOR_TRANSCRIPTS,
        ConversationStatus.READY_FOR_PROCESSING,
        ConversationStatus.PROCESSING,
        ConversationStatus.FAILED,
    },
    ConversationStatus.FAILED: {ConversationStatus.RETRY_PENDING},
    ConversationStatus.COMPLETED: set(),
}


def assert_valid_transition(current: ConversationStatus, target: ConversationStatus) -> None:
    if current == target:
        return
    if target not in VALID_TRANSITIONS.get(current, set()):
        raise ValueError(f"Invalid conversation transition: {current} -> {target}")


class STTStatus(str, Enum):
    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


class TranscriptProcessingStatus(str, Enum):
    UNPROCESSED = "unprocessed"
    PROCESSED = "processed"
    ARCHIVED = "archived"
    EXPIRED = "expired"
    # Legacy value written by older pipelines. Treated as PROCESSED + exclusionReason.
    EXCLUDED = "excluded"


class TranscriptExclusionReason(str, Enum):
    EMPTY_TRANSCRIPT = "empty_transcript"
    STT_FAILED = "stt_failed"
    SEQUENCE_MISSING = "sequence_missing"


class WindowProcessingStatus(str, Enum):
    PENDING = "PENDING"
    PROCESSING = "PROCESSING"
    COMPLETED = "COMPLETED"
    RETRYING = "RETRYING"
    FAILED = "FAILED"


class ExtractionRunStatus(str, Enum):
    PROCESSING = "PROCESSING"
    VALIDATING = "VALIDATING"
    READY_TO_PUBLISH = "READY_TO_PUBLISH"
    PUBLISHED = "PUBLISHED"
    FAILED = "FAILED"


class FailureClass(str, Enum):
    TRANSIENT = "TRANSIENT"
    RATE_LIMIT = "RATE_LIMIT"
    INVALID_INPUT = "INVALID_INPUT"
    PROVIDER_ERROR = "PROVIDER_ERROR"
    SCHEMA_ERROR = "SCHEMA_ERROR"
    MISSING_DATA = "MISSING_DATA"
    CONFLICT = "CONFLICT"
    PERMANENT = "PERMANENT"


class ConversationDocument(UtcAwareModel):
    id: Any = Field(default_factory=new_id, alias="_id")
    userId: Any
    spaceId: Any
    status: ConversationStatus = ConversationStatus.RECORDING
    startedAt: datetime = Field(default_factory=utc_now)
    stoppedAt: datetime | None = None
    stoppedAtClient: datetime | None = None
    expectedLastSequence: int | None = None
    receivedAudioChunkCount: int = 0
    completedTranscriptChunkCount: int = 0
    failedTranscriptChunkCount: int = 0
    processingVersion: int = 1
    activeExtractionRunId: Any | None = None
    missingSequences: list[int] = Field(default_factory=list)
    lastError: str | None = None
    lastActivityAt: datetime = Field(default_factory=utc_now)
    processedAt: datetime | None = None
    finalizationAttempts: int = 0
    lastAccounting: dict[str, Any] = Field(default_factory=dict)
    sourceType: str | None = None
    createdAt: datetime = Field(default_factory=utc_now)
    updatedAt: datetime = Field(default_factory=utc_now)

    class Config:
        populate_by_name = True


class AudioChunkMetadata(BaseModel):
    conversationId: Any
    userId: Any
    spaceId: Any
    chunkId: str
    sequenceNumber: int = Field(ge=0)
    capturedAt: datetime | None = None
    durationMs: int | None = Field(default=None, ge=0)
    filePath: str | None = None
    filename: str
    contentType: str | None = None
    storageProvider: Literal["local", "s3"] = "local"
    s3Bucket: str | None = None
    s3ObjectKey: str | None = None
    sizeBytes: int | None = Field(default=None, ge=0)
    jobId: str | None = None
    createdAt: datetime = Field(default_factory=utc_now)


class TranscriptChunkDocument(UtcAwareModel):
    id: Any = Field(default_factory=new_id, alias="_id")
    conversationId: Any
    userId: Any
    spaceId: Any
    chunkId: str
    sequenceNumber: int = Field(ge=0)
    rawText: str | None = None
    normalizedText: str | None = None
    languageCode: str | None = None
    sttProvider: str = "sarvam"
    sttRequestId: str | None = None
    sttStatus: STTStatus = STTStatus.PENDING
    processingStatus: TranscriptProcessingStatus = TranscriptProcessingStatus.UNPROCESSED
    startTimeMs: int | None = None
    endTimeMs: int | None = None
    audioFilePath: str | None = None
    jobId: str | None = None
    sttAttempts: int = 0
    retryCount: int = 0
    lastError: str | None = None
    failureStage: str | None = None
    failureType: str | None = None
    terminal: bool = False
    archiveRef: str | None = None
    processingWindowId: Any | None = None
    processedAt: datetime | None = None
    publishedAt: datetime | None = None
    exclusionReason: str | None = None
    createdAt: datetime = Field(default_factory=utc_now)
    updatedAt: datetime = Field(default_factory=utc_now)
    expiresAt: datetime | None = None
    sourceType: str | None = None
    source: str | None = None
    meetingSessionId: str | None = None
    segments: list[dict[str, Any]] = Field(default_factory=list)

    class Config:
        populate_by_name = True

    @model_validator(mode="before")
    @classmethod
    def _normalize_legacy_excluded_status(cls, data: Any):
        """Legacy docs used processingStatus='excluded'. Treat as processed + exclusion."""
        if not isinstance(data, dict):
            return data
        status = data.get("processingStatus")
        if status is None:
            return data
        text = str(status).strip().lower()
        if text != TranscriptProcessingStatus.EXCLUDED.value:
            return data
        normalized = dict(data)
        normalized["processingStatus"] = TranscriptProcessingStatus.PROCESSED.value
        if not normalized.get("exclusionReason"):
            normalized["exclusionReason"] = TranscriptExclusionReason.EMPTY_TRANSCRIPT.value
        return normalized


class EvidenceSpan(BaseModel):
    sequenceStart: int
    sequenceEnd: int
    text: str

    @field_validator("text")
    @classmethod
    def evidence_not_empty(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("evidence text is required")
        return value


Operation = Literal["CREATE", "UPDATE", "COMPLETE", "CANCEL", "NO_ACTION", "NEEDS_CONFIRMATION"]


class ExtractedTask(BaseModel):
    title: str
    body: str = ""
    operation: Operation
    existingTaskId: str | None = None
    ownerText: str | None = None
    ownerUserId: str | None = None
    dueDateText: str | None = None
    dueDateResolved: str | None = None
    dueDateStatus: Literal["resolved", "ambiguous", "none"] = "none"
    priority: Literal["High", "Medium", "Low"] | None = None
    confidence: float = Field(ge=0, le=1)
    needsConfirmation: bool = False
    sourceConversationId: str
    fingerprint: str | None = None
    changes: dict[str, Any] = Field(default_factory=dict)
    evidence: list[EvidenceSpan]
    artifactId: str | None = None
    parentTitle: str | None = None
    sourceWindowId: str | None = None
    origin: Literal["explicit", "strongly_inferred", "unknown"] = "unknown"

    @field_validator("priority", mode="before")
    @classmethod
    def normalize_priority(cls, value: Any) -> str | None:
        text = str(value or "").strip().casefold()
        if not text:
            return None
        for label in ("High", "Medium", "Low"):
            if text.startswith(label.casefold()):
                return label
        return None


class ExtractedNote(BaseModel):
    title: str
    body: str
    confidence: float = Field(ge=0, le=1)
    sourceConversationId: str
    fingerprint: str | None = None
    evidence: list[EvidenceSpan]
    artifactId: str | None = None
    sourceWindowId: str | None = None
    debug: dict[str, Any] = Field(default_factory=dict)


class ExtractedDecision(BaseModel):
    title: str
    status: Literal["confirmed_decision", "proposal", "idea", "unresolved_discussion"]
    confidence: float = Field(ge=0, le=1)
    sourceConversationId: str
    evidence: list[EvidenceSpan]
    artifactId: str | None = None
    sourceWindowId: str | None = None
    superseded: bool = False
    reason: str | None = None


class ExtractedIssue(BaseModel):
    title: str
    kind: Literal["blocker", "risk", "open_question", "missing_information"]
    confidence: float = Field(ge=0, le=1)
    sourceConversationId: str
    evidence: list[EvidenceSpan]
    artifactId: str | None = None
    sourceWindowId: str | None = None


class Segment(BaseModel):
    segmentId: str
    conversationId: str
    sequenceStart: int
    sequenceEnd: int
    text: str
    tokenCount: int


class SectionExtractionResult(BaseModel):
    segmentId: str
    tasks: list[ExtractedTask] = Field(default_factory=list)
    notes: list[ExtractedNote] = Field(default_factory=list)
    decisions: list[ExtractedDecision] = Field(default_factory=list)
    issues: list[ExtractedIssue] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class CoverageItem(BaseModel):
    sequenceStart: int
    sequenceEnd: int
    label: Literal["covered", "small_talk", "duplicate", "non_actionable", "missing", "uncertain"]
    reason: str


class CoverageReport(BaseModel):
    score: float = Field(ge=0, le=1)
    criticalMissingCount: int = 0
    items: list[CoverageItem] = Field(default_factory=list)


class SemanticUnit(BaseModel):
    semanticKey: str = ""
    kind: str = "fact"
    meaning: str
    state: str = "unresolved"
    ownerText: str | None = None
    dueDateText: str | None = None
    relatedSemanticKeys: list[str] = Field(default_factory=list)
    evidence: list[EvidenceSpan] = Field(default_factory=list)
    evidenceIds: list[int] = Field(default_factory=list)
    quality: dict[str, Any] = Field(default_factory=dict)


class ExtractionOutcome(str, Enum):
    SUCCESS = "SUCCESS"
    VALID_EMPTY_EXTRACTION = "VALID_EMPTY_EXTRACTION"
    EXTRACTION_FAILED = "EXTRACTION_FAILED"
    SEMANTIC_INPUT_ASSEMBLY_FAILED = "SEMANTIC_INPUT_ASSEMBLY_FAILED"


class MeetingSummaryItem(BaseModel):
    title: str
    body: str = ""
    owner: str | None = None
    dueDate: str | None = None
    dueDateText: str | None = None
    evidenceSequences: list[int] = Field(default_factory=list)


class MeetingSummarySection(BaseModel):
    title: str
    kind: Literal["actions", "topic"]
    items: list[MeetingSummaryItem] = Field(default_factory=list)


class WindowExtractionResult(BaseModel):
    summary: str = ""
    narrative: str = ""
    topics: list[str] = Field(default_factory=list)
    importantFacts: list[str] = Field(default_factory=list)
    sections: list[MeetingSummarySection] = Field(default_factory=list)
    semanticUnits: list[SemanticUnit] = Field(default_factory=list)
    atomicEvents: list[dict[str, Any]] = Field(default_factory=list)
    tasks: list[ExtractedTask] = Field(default_factory=list)
    notes: list[ExtractedNote] = Field(default_factory=list)
    decisions: list[ExtractedDecision] = Field(default_factory=list)
    issues: list[ExtractedIssue] = Field(default_factory=list)
    openQuestions: list[str] = Field(default_factory=list)
    isCheckpoint: bool = False
    extractionOutcome: ExtractionOutcome = ExtractionOutcome.SUCCESS
    extractionError: str | None = None
    extractionDiagnostics: dict[str, Any] = Field(default_factory=dict)


class ConversationWindowDocument(UtcAwareModel):
    id: Any = Field(default_factory=new_id, alias="_id")
    conversationId: Any
    userId: Any
    spaceId: Any
    processingVersion: int = 1
    windowIndex: int = Field(ge=0)
    sequenceStart: int = Field(ge=0)
    sequenceEnd: int = Field(ge=0)
    text: str
    tokenCount: int = Field(ge=0)
    durationMs: int | None = None
    overlapSequenceStart: int | None = None
    isFinalPartial: bool = False
    closeReason: str | None = None
    sequenceCount: int = 0
    emptyChunkCount: int = 0
    nonEmptyChunkCount: int = 0
    usefulCharCount: int = 0
    usefulWordCount: int = 0
    usefulTokenCount: int = 0
    wallClockSpanMs: int | None = None
    meaningfulSpeechMs: int | None = None
    artifactCount: int = 0
    artifactPersistenceOk: bool = True
    extractionSkipped: bool = False
    checkpointKind: str | None = None
    status: WindowProcessingStatus = WindowProcessingStatus.PENDING
    result: WindowExtractionResult | None = None
    provider: str | None = None
    model: str | None = None
    tokenUsage: dict[str, int] = Field(default_factory=dict)
    attemptCount: int = 0
    lastError: str | None = None
    queuedAt: datetime | None = None
    startedAt: datetime | None = None
    completedAt: datetime | None = None
    createdAt: datetime = Field(default_factory=utc_now)
    updatedAt: datetime = Field(default_factory=utc_now)

    class Config:
        populate_by_name = True


class ExtractionRunDocument(BaseModel):
    id: Any = Field(default_factory=new_id, alias="_id")
    conversationId: Any
    userId: Any
    spaceId: Any
    processingVersion: int
    status: ExtractionRunStatus = ExtractionRunStatus.PROCESSING
    segmentCount: int = 0
    processedSegmentCount: int = 0
    coverageScore: float | None = None
    validationErrors: list[dict[str, Any]] = Field(default_factory=list)
    warningCount: int = 0
    provider: str
    model: str
    promptVersions: dict[str, str] = Field(default_factory=dict)
    tokenUsage: dict[str, int] = Field(default_factory=dict)
    checkpoints: dict[str, Any] = Field(default_factory=dict)
    stagedTasks: list[ExtractedTask] = Field(default_factory=list)
    stagedNotes: list[ExtractedNote] = Field(default_factory=list)
    stagedDecisions: list[ExtractedDecision] = Field(default_factory=list)
    stagedIssues: list[ExtractedIssue] = Field(default_factory=list)
    startedAt: datetime = Field(default_factory=utc_now)
    completedAt: datetime | None = None
    updatedAt: datetime = Field(default_factory=utc_now)

    class Config:
        populate_by_name = True


class ConversationSummaryDocument(BaseModel):
    id: Any = Field(default_factory=new_id, alias="_id")
    conversationId: Any
    userId: Any
    spaceId: Any
    summary: str
    topics: list[str] = Field(default_factory=list)
    importantFacts: list[str] = Field(default_factory=list)
    sections: list[MeetingSummarySection] = Field(default_factory=list)
    decisions: list[str] = Field(default_factory=list)
    openQuestions: list[str] = Field(default_factory=list)
    blockers: list[str] = Field(default_factory=list)
    taskIds: list[Any] = Field(default_factory=list)
    languageCodes: list[str] = Field(default_factory=list)
    processingVersion: int
    modelProvider: str
    modelName: str
    promptVersion: str
    createdAt: datetime = Field(default_factory=utc_now)

    class Config:
        populate_by_name = True


class SpaceMemoryDocument(BaseModel):
    id: Any = Field(default_factory=new_id, alias="_id")
    userId: Any
    spaceId: Any
    currentSummary: str = ""
    importantFacts: list[str] = Field(default_factory=list)
    importantDecisions: list[str] = Field(default_factory=list)
    openQuestionIds: list[Any] = Field(default_factory=list)
    activeTaskIds: list[Any] = Field(default_factory=list)
    blockerIds: list[Any] = Field(default_factory=list)
    recentConversationSummaryIds: list[Any] = Field(default_factory=list)
    lastUpdatedConversationId: Any | None = None
    version: int = 1
    updatedAt: datetime = Field(default_factory=utc_now)

    class Config:
        populate_by_name = True


class ArtifactType(str, Enum):
    TASK = "task"
    NOTE = "note"
    DECISION = "decision"
    COMMITMENT = "commitment"
    DEADLINE = "deadline"
    FOLLOW_UP = "follow_up"
    QUESTION = "question"
    ANSWER = "answer"
    IDEA = "idea"
    RISK = "risk"
    BLOCKER = "blocker"
    REQUIREMENT = "requirement"
    FACT = "fact"
    PREFERENCE = "preference"
    REFERENCE = "reference"


class ArtifactLifecycleStatus(str, Enum):
    PROVISIONAL = "provisional"
    PROPOSED = "proposed"
    ACTIVE = "active"
    CONFIRMED = "confirmed"
    MODIFIED = "modified"
    ASSIGNED = "assigned"
    BLOCKED = "blocked"
    SUPERSEDED = "superseded"
    COMPLETED = "completed"
    CANCELLED = "cancelled"
    REJECTED = "rejected"
    MERGED = "merged"
    UNRESOLVED = "unresolved"


class ArtifactResolutionKind(str, Enum):
    NEW = "NEW"
    UPDATE = "UPDATE"
    DUPLICATE = "DUPLICATE"
    RELATED = "RELATED"
    CONTRADICTION = "CONTRADICTION"
    COMPLETION = "COMPLETION"


class ReconcileAction(str, Enum):
    CREATE_NEW = "CREATE_NEW"
    UPDATE_EXISTING = "UPDATE_EXISTING"
    COMPLETE_EXISTING = "COMPLETE_EXISTING"
    CANCEL_EXISTING = "CANCEL_EXISTING"
    SUPERSEDE_EXISTING = "SUPERSEDE_EXISTING"
    RELATED_BUT_DISTINCT = "RELATED_BUT_DISTINCT"


class ArtifactReconcileDecision(BaseModel):
    incomingIndex: int = Field(ge=0)
    action: ReconcileAction = ReconcileAction.CREATE_NEW
    targetArtifactId: str | None = None
    evidence: list[EvidenceSpan] = Field(default_factory=list)
    reason: str = ""

    @field_validator("action", mode="before")
    @classmethod
    def _coerce_action(cls, value):
        if isinstance(value, ReconcileAction):
            return value
        raw = getattr(value, "value", value)
        normalized = str(raw or "").strip().upper().replace("-", "_").replace(" ", "_")
        aliases = {
            "CREATE": ReconcileAction.CREATE_NEW,
            "CREATE_NEW": ReconcileAction.CREATE_NEW,
            "UPDATE": ReconcileAction.UPDATE_EXISTING,
            "UPDATE_EXISTING": ReconcileAction.UPDATE_EXISTING,
            "COMPLETE": ReconcileAction.COMPLETE_EXISTING,
            "COMPLETION": ReconcileAction.COMPLETE_EXISTING,
            "COMPLETE_EXISTING": ReconcileAction.COMPLETE_EXISTING,
            "CANCEL": ReconcileAction.CANCEL_EXISTING,
            "CANCELLATION": ReconcileAction.CANCEL_EXISTING,
            "CANCEL_EXISTING": ReconcileAction.CANCEL_EXISTING,
            "SUPERSEDE": ReconcileAction.SUPERSEDE_EXISTING,
            "SUPERSEDE_EXISTING": ReconcileAction.SUPERSEDE_EXISTING,
            "RELATED": ReconcileAction.RELATED_BUT_DISTINCT,
            "RELATED_BUT_DISTINCT": ReconcileAction.RELATED_BUT_DISTINCT,
            "DUPLICATE": ReconcileAction.UPDATE_EXISTING,
        }
        if normalized in ReconcileAction._value2member_map_:
            return ReconcileAction(normalized)
        return aliases.get(normalized, ReconcileAction.CREATE_NEW)

    @field_validator("targetArtifactId", mode="before")
    @classmethod
    def _blank_target_id(cls, value):
        text = str(value or "").strip()
        return text or None


class ArtifactReconcileResponse(BaseModel):
    decisions: list[ArtifactReconcileDecision] = Field(default_factory=list)


class ArtifactHistoryEntry(BaseModel):
    at: datetime = Field(default_factory=utc_now)
    sourceWindowId: str | None = None
    resolution: ArtifactResolutionKind = ArtifactResolutionKind.UPDATE
    change: str = ""
    previousContent: str | None = None
    evidence: list[EvidenceSpan] = Field(default_factory=list)
    reconcileAction: str | None = None


class MeetingArtifactDocument(BaseModel):
    id: Any = Field(default_factory=new_id, alias="_id")
    conversationId: Any
    userId: Any
    spaceId: Any
    identityKey: str
    semanticHint: str | None = None
    artifactType: ArtifactType
    title: str
    content: str = ""
    ownerText: str | None = None
    ownerUserId: str | None = None
    dueDateText: str | None = None
    dueDateResolved: str | None = None
    dueDateStatus: Literal["resolved", "ambiguous", "none"] = "none"
    topic: str | None = None
    parentArtifactId: str | None = None
    relatedArtifactIds: list[str] = Field(default_factory=list)
    confidence: float = Field(default=0.5, ge=0, le=1)
    status: ArtifactLifecycleStatus = ArtifactLifecycleStatus.PROVISIONAL
    resolution: ArtifactResolutionKind = ArtifactResolutionKind.NEW
    sourceWindowId: Any | None = None
    sourceWindowIds: list[str] = Field(default_factory=list)
    sourceChunkIds: list[int] = Field(default_factory=list)
    sourceStartIndex: int | None = None
    sourceEndIndex: int | None = None
    evidence: list[EvidenceSpan] = Field(default_factory=list)
    supersededBy: str | None = None
    supersedes: str | None = None
    reason: str | None = None
    history: list[ArtifactHistoryEntry] = Field(default_factory=list)
    fingerprint: str | None = None
    needsConfirmation: bool = False
    operation: Operation | None = None
    existingTaskId: str | None = None
    createdAt: datetime = Field(default_factory=utc_now)
    updatedAt: datetime = Field(default_factory=utc_now)

    class Config:
        populate_by_name = True


class MeetingMemoryItem(BaseModel):
    artifactId: str
    artifactType: str
    title: str
    status: str = ArtifactLifecycleStatus.PROVISIONAL.value
    ownerText: str | None = None
    dueDateText: str | None = None
    topic: str | None = None
    contentPreview: str = ""


class TopicMemory(BaseModel):
    topicId: str
    label: str
    windowIndexes: list[int] = Field(default_factory=list)
    lastSequence: int | None = None
    artifactCount: int = 0


class MeetingMemoryDocument(BaseModel):
    id: Any = Field(default_factory=new_id, alias="_id")
    conversationId: Any
    userId: Any
    spaceId: Any
    version: int = 1
    shortSummary: str = ""
    activeTopics: list[TopicMemory] = Field(default_factory=list)
    knownTasks: list[MeetingMemoryItem] = Field(default_factory=list)
    knownNotes: list[MeetingMemoryItem] = Field(default_factory=list)
    decisions: list[MeetingMemoryItem] = Field(default_factory=list)
    requirements: list[MeetingMemoryItem] = Field(default_factory=list)
    commitments: list[MeetingMemoryItem] = Field(default_factory=list)
    openQuestions: list[MeetingMemoryItem] = Field(default_factory=list)
    deadlines: list[MeetingMemoryItem] = Field(default_factory=list)
    blockers: list[MeetingMemoryItem] = Field(default_factory=list)
    importantFacts: list[MeetingMemoryItem] = Field(default_factory=list)
    unresolvedReferences: list[str] = Field(default_factory=list)
    artifactCount: int = 0
    windowCount: int = 0
    updatedAt: datetime = Field(default_factory=utc_now)

    class Config:
        populate_by_name = True
