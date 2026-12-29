from types import SimpleNamespace

import pytest

from services.conversation.models import (
    ConversationDocument,
    ConversationStatus,
    ConversationWindowDocument,
    STTStatus,
    TranscriptChunkDocument,
    TranscriptProcessingStatus,
    WindowProcessingStatus,
)
from services.conversation.workflow import ConversationProcessingWorkflow


class _Repo:
    def __init__(self):
        self.conversation = ConversationDocument(
            _id="6b2d2bce635d0ba4aa25fb7b",
            userId="user_1",
            spaceId="space_1",
            status=ConversationStatus.READY_FOR_PROCESSING,
            expectedLastSequence=1,
        )
        self.chunks = [
            TranscriptChunkDocument(
                conversationId=self.conversation.id,
                userId="user_1",
                spaceId="space_1",
                chunkId="chunk_1",
                sequenceNumber=1,
                rawText="covered meeting speech",
                sttStatus=STTStatus.COMPLETED,
                processingStatus=TranscriptProcessingStatus.PROCESSED,
                processingWindowId="win_1",
            ),
            TranscriptChunkDocument(
                conversationId=self.conversation.id,
                userId="user_1",
                spaceId="space_1",
                chunkId="chunk_2",
                sequenceNumber=2,
                rawText="late chunk past expected last sequence",
                sttStatus=STTStatus.COMPLETED,
                processingStatus=TranscriptProcessingStatus.UNPROCESSED,
            ),
        ]
        self.windows = [
            ConversationWindowDocument(
                _id="win_1",
                conversationId=self.conversation.id,
                userId="user_1",
                spaceId="space_1",
                windowIndex=0,
                sequenceStart=1,
                sequenceEnd=1,
                text="[1] covered meeting speech",
                tokenCount=3,
                status=WindowProcessingStatus.COMPLETED,
                nonEmptyChunkCount=1,
            )
        ]
        self.published_finalization = []

    async def get_conversation(self, conversation_id):
        return self.conversation

    async def create_extraction_run(self, conversation, provider, model):
        return SimpleNamespace(id="run_1", status=None)

    async def transition(self, conversation_id, status, payload=None):
        self.conversation.status = status
        return self.conversation

    async def list_conversation_windows(self, conversation_id):
        return self.windows

    async def count_unwindowed_non_empty_transcripts(self, conversation_id, through_sequence=None):
        return sum(
            1
            for chunk in self.chunks
            if chunk.sttStatus == STTStatus.COMPLETED
            and chunk.processingStatus == TranscriptProcessingStatus.UNPROCESSED
            and (chunk.rawText or "").strip()
            and not chunk.exclusionReason
            and (through_sequence is None or chunk.sequenceNumber <= through_sequence)
        )


@pytest.mark.asyncio
async def test_processing_does_not_requeue_finalization_for_chunk_past_expected_sequence(monkeypatch):
    repo = _Repo()
    published = []

    class _Producer:
        async def publish(self, stream, event):
            published.append((stream, event.eventType, event.payload))
            return "1-0"

    async def _complete(self, conversation, run, windows):
        repo.conversation.status = ConversationStatus.COMPLETED

    monkeypatch.setattr("services.conversation.workflow.RedisStreamProducer", _Producer)
    monkeypatch.setattr(ConversationProcessingWorkflow, "_run_short_session_finalization", _complete)
    monkeypatch.setattr(
        "services.conversation.workflow.settings.ENABLE_INCREMENTAL_MEETING_PROCESSING",
        True,
    )

    workflow = ConversationProcessingWorkflow(
        repo,
        router=SimpleNamespace(route=lambda _capability: (SimpleNamespace(name="mistral"), "model")),
    )
    await workflow.run(str(repo.conversation.id))

    assert published == []
    assert repo.conversation.status == ConversationStatus.COMPLETED
    assert await repo.count_unwindowed_non_empty_transcripts(str(repo.conversation.id)) == 1
    assert (
        await repo.count_unwindowed_non_empty_transcripts(
            str(repo.conversation.id),
            through_sequence=repo.conversation.expectedLastSequence,
        )
        == 0
    )
