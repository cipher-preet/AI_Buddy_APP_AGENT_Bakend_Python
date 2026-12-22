import asyncio
from datetime import datetime, timezone
from types import SimpleNamespace

from services.conversation.finalization import ConversationFinalizationCoordinator
from services.conversation.inactivity import ConversationInactivityScanner
from services.conversation.models import ConversationDocument, ConversationStatus


class EmptySessionRepository:
    def __init__(self, conversation):
        self.conversation = conversation
        self.db = SimpleNamespace(conversations=SimpleNamespace(update_one=self._noop))

    async def _noop(self, *args, **kwargs):
        return None

    async def get_conversation(self, conversation_id):
        return self.conversation

    async def list_transcript_chunks(self, conversation_id):
        return []

    async def list_conversation_windows(self, conversation_id):
        return []

    async def count_audio_chunks(self, conversation_id):
        return 0

    async def get_extraction_run(self, *args, **kwargs):
        return None

    async def reclaim_stale_stt_chunks(self, *args, **kwargs):
        return []

    async def transition(self, conversation_id, status, updates=None):
        self.conversation.status = status
        return self.conversation


class FakeProducer:
    def __init__(self):
        self.events = []

    async def publish(self, stream, event):
        self.events.append((stream, event))
        return event.eventId


def _empty_conversation(status=ConversationStatus.WAITING_FOR_TRANSCRIPTS):
    return ConversationDocument(
        _id="conv_empty",
        userId="user_1",
        spaceId="space_1",
        status=status,
        expectedLastSequence=0,
        stoppedAt=datetime.now(timezone.utc),
        receivedAudioChunkCount=0,
        missingSequences=[0],
    )


def test_empty_stopped_conversation_completes_instead_of_waiting_for_transcripts():
    conversation = _empty_conversation()
    repo = EmptySessionRepository(conversation)
    producer = FakeProducer()
    coordinator = ConversationFinalizationCoordinator(repo, producer=producer)

    asyncio.run(coordinator.finalize("conv_empty"))

    assert conversation.status == ConversationStatus.COMPLETED
    assert producer.events == []


def test_meeting_with_no_uploaded_audio_is_not_closed_as_empty():
    conversation = _empty_conversation(ConversationStatus.STOP_REQUESTED)
    conversation.sourceType = "meeting_extension"
    conversation.expectedLastSequence = 4
    repo = EmptySessionRepository(conversation)
    coordinator = ConversationFinalizationCoordinator(repo, producer=FakeProducer())

    asyncio.run(coordinator.finalize("conv_empty"))

    assert conversation.status != ConversationStatus.COMPLETED


def test_inactivity_scan_republishes_empty_waiting_conversations():
    conversation = _empty_conversation()
    conversation.updatedAt = datetime(2026, 1, 1, tzinfo=timezone.utc)

    class Repository:
        async def find_inactive_recording_conversations(self, cutoff):
            return []

        async def find_stale_unfinalized_conversations(self, cutoff):
            return []

        async def find_empty_abandoned_conversations(self, cutoff):
            return [conversation]

        async def infer_last_sequence(self, conversation_id):
            return None

    producer = FakeProducer()
    scanner = ConversationInactivityScanner(Repository(), producer=producer)
    finalized = asyncio.run(scanner.scan_once())

    assert finalized == 1
    assert len(producer.events) == 1
    assert producer.events[0][1].eventType == "conversation.finalization.requested"
