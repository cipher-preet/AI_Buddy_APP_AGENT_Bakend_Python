from __future__ import annotations

import time

import pytest

from services.queue.maintenance import (
    cleanup_empty_dead_queues,
    cleanup_stale_speech_jobs,
    is_protected_redis_key,
    restore_missing_ttls,
    trim_dead_letter_stream,
)


class FakeRedis:
    def __init__(self) -> None:
        self.hashes: dict[str, dict[str, str]] = {}
        self.strings: dict[str, str] = {}
        self.lists: dict[str, list[str]] = {}
        self.streams: dict[str, list[tuple[str, dict[str, str]]]] = {}
        self.ttls: dict[str, int] = {}
        self.idle: dict[str, int] = {}

    def _kind(self, key: str) -> str:
        if key in self.hashes:
            return "hash"
        if key in self.strings:
            return "string"
        if key in self.lists:
            return "list"
        if key in self.streams:
            return "stream"
        return "none"

    async def scan_iter(self, match: str | None = None, count: int = 100):
        del count
        keys = list(self.hashes) + list(self.strings) + list(self.lists) + list(self.streams)
        prefix = (match or "*").rstrip("*")
        for key in keys:
            if match in (None, "*") or key.startswith(prefix):
                yield key

    async def hget(self, key: str, field: str):
        return self.hashes.get(key, {}).get(field)

    async def ttl(self, key: str) -> int:
        if self._kind(key) == "none":
            return -2
        return self.ttls.get(key, -1)

    async def object(self, command: str, key: str):
        assert command == "IDLETIME"
        return self.idle.get(key, 0)

    async def expire(self, key: str, seconds: int) -> bool:
        if self._kind(key) == "none":
            return False
        self.ttls[key] = int(seconds)
        return True

    async def delete(self, key: str) -> int:
        existed = self._kind(key) != "none"
        self.hashes.pop(key, None)
        self.strings.pop(key, None)
        self.lists.pop(key, None)
        self.streams.pop(key, None)
        self.ttls.pop(key, None)
        self.idle.pop(key, None)
        return 1 if existed else 0

    async def lrange(self, key: str, start: int, end: int):
        rows = self.lists.get(key, [])
        if end == -1:
            return rows[start:]
        return rows[start : end + 1]

    async def llen(self, key: str) -> int:
        return len(self.lists.get(key, []))

    async def xrange(self, key: str, min: str = "-", max: str = "+", count: int | None = None):
        del min, max
        rows = self.streams.get(key, [])
        return rows[:count] if count else rows

    async def xlen(self, key: str) -> int:
        return len(self.streams.get(key, []))

    async def type(self, key: str) -> str:
        return self._kind(key)

    async def xtrim(self, key: str, minid: str, approximate: bool = False):
        del approximate
        cutoff = int(str(minid).split("-", 1)[0])
        kept = []
        for message_id, fields in self.streams.get(key, []):
            stamp = int(str(message_id).split("-", 1)[0])
            if stamp >= cutoff:
                kept.append((message_id, fields))
        self.streams[key] = kept
        return 0


@pytest.mark.asyncio
async def test_cleanup_keeps_live_speech_jobs_and_expires_finished_ones():
    redis = FakeRedis()
    redis.lists["speech_transcribe_queue"] = ['{"job_id":"live-queued"}']
    redis.lists["completed_speech_queue"] = ["live-completed"]
    redis.hashes["speech_job:live-queued"] = {"status": "queued"}
    redis.hashes["speech_job:live-processing"] = {"status": "processing"}
    redis.hashes["speech_job:live-completed"] = {"status": "completed"}
    redis.hashes["speech_job:stale-done"] = {"status": "completed"}
    redis.hashes["speech_job:finished-no-ttl"] = {"status": "failed"}
    redis.idle["speech_job:stale-done"] = 90000
    redis.ttls["speech_job:live-queued"] = 80000
    redis.ttls["speech_job:live-processing"] = 80000
    redis.ttls["speech_job:live-completed"] = 80000
    redis.ttls["speech_job:stale-done"] = 100

    result = await cleanup_stale_speech_jobs(redis)

    assert "speech_job:live-queued" in redis.hashes
    assert "speech_job:live-processing" in redis.hashes
    assert "speech_job:live-completed" in redis.hashes
    assert "speech_job:stale-done" not in redis.hashes
    assert redis.ttls["speech_job:finished-no-ttl"] == 7200
    assert result == {"speech_expired": 1, "speech_deleted": 1}


@pytest.mark.asyncio
async def test_cleanup_does_not_delete_meeting_or_live_empty_streams():
    redis = FakeRedis()
    redis.streams["buddy:meeting:video-merge"] = []
    redis.streams["buddy:audio:ingestion"] = []
    redis.hashes["queue_api:event:meeting:abc:muxed:1:ready"] = {"state": "published"}
    redis.lists["orphan:old-queue"] = []
    redis.lists["calendar:scratch"] = []
    redis.strings["buddy:job-fence:global"] = "1"

    result = await cleanup_empty_dead_queues(redis)

    assert "buddy:meeting:video-merge" in redis.streams
    assert "buddy:audio:ingestion" in redis.streams
    assert "queue_api:event:meeting:abc:muxed:1:ready" in redis.hashes
    assert "calendar:scratch" in redis.lists
    assert "orphan:old-queue" not in redis.lists
    assert result == {"empty_queues_deleted": 1}
    assert is_protected_redis_key("buddy:dead-letter")
    assert not is_protected_redis_key("orphan:old-queue")


@pytest.mark.asyncio
async def test_restore_ttl_and_trim_old_dead_letters(monkeypatch):
    redis = FakeRedis()
    redis.hashes["queue_api:event:abc"] = {"state": "published"}
    redis.strings["speech_vector_done:job-1"] = "1"
    now_ms = int(time.time() * 1000)
    redis.streams["buddy:dead-letter"] = [
        (f"{now_ms - 8 * 24 * 60 * 60 * 1000}-0", {"event": "old"}),
        (f"{now_ms}-0", {"event": "recent"}),
    ]
    monkeypatch.setattr("services.queue.maintenance.settings.REDIS_DEAD_LETTER_STREAM", "buddy:dead-letter")

    ttl_result = await restore_missing_ttls(redis)
    trim_result = await trim_dead_letter_stream(redis)

    assert redis.ttls["queue_api:event:abc"] >= 86400
    assert redis.ttls["speech_vector_done:job-1"] == 86400
    assert ttl_result == {"ttl_restored": 2}
    assert [fields["event"] for _, fields in redis.streams["buddy:dead-letter"]] == ["recent"]
    assert trim_result == {"dead_letter_trimmed": 1}
