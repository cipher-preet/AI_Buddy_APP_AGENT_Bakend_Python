from __future__ import annotations

import inspect
from datetime import datetime, timezone

import pytest

from services.reminders.occurrence import occurrence_id, to_occurrence_key
from services.reminders.redis_client import (
    ReminderRedisConfigError,
    describe_redis_url,
    format_redis_target,
    redact_redis_secrets,
)
from services.reminders.schedule_store import ReminderRedisKeys


SAMPLE = "redis://default:super-secret-password@redis-18535.example.redislabs.com:18535"


def test_reminder_redis_target_omits_credentials():
    target = describe_redis_url(SAMPLE)
    formatted = format_redis_target(target)
    assert target["host"] == "redis-18535.example.redislabs.com"
    assert target["port"] == 18535
    assert target["tls"] is False
    assert "super-secret-password" not in formatted
    assert "super-secret-password" not in str(target)
    assert formatted == "host=redis-18535.example.redislabs.com port=18535 tls=false"


def test_redact_redis_secrets_strips_url():
    redacted = redact_redis_secrets(
        "connect failed redis://default:super-secret-password@host:18535 extra"
    )
    assert "super-secret-password" not in redacted
    assert "redis://<redacted>" in redacted


def test_missing_reminder_redis_url_is_explicit(monkeypatch):
    import services.reminders.redis_client as redis_client
    from types import SimpleNamespace

    monkeypatch.setattr(
        redis_client,
        "settings",
        SimpleNamespace(REMINDER_REDIS_URL=""),
    )
    with pytest.raises(ReminderRedisConfigError, match="REMINDER_REDIS_URL is not configured"):
        redis_client.get_reminder_redis_url()


def test_speech_queue_still_uses_redis_url():
    import services.queue.redis_queue as redis_queue
    from apps.api_gateway.workers import conversation_workers, speech_worker, vector_worker

    source = inspect.getsource(redis_queue)
    assert "settings.REDIS_URL" in source
    assert "REMINDER_REDIS_URL" not in source
    for module in (speech_worker, conversation_workers, vector_worker):
        worker_source = inspect.getsource(module)
        assert "REMINDER_REDIS_URL" not in worker_source
        assert "get_reminder_redis_client" not in worker_source


def test_reminder_worker_uses_reminder_redis_client():
    import apps.api_gateway.workers.reminder_worker as reminder_worker
    import services.reminders.schedule_store as schedule_store

    source = inspect.getsource(reminder_worker)
    assert "get_reminder_redis_client" in source
    assert "from services.queue.redis_queue import redis_client" not in source
    store_source = inspect.getsource(schedule_store)
    assert "settings.REDIS_URL" not in store_source
    assert "from services.queue.redis_queue import redis_client" not in store_source


def test_node_and_python_occurrence_member_format_matches():
    instant = datetime(2026, 8, 30, 10, 0, tzinfo=timezone.utc)
    assert to_occurrence_key(instant) == "2026-08-30T10:00:00Z"
    assert occurrence_id("67abc", instant) == "67abc:2026-08-30T10:00:00Z"
    keys = ReminderRedisKeys()
    assert keys.schedule == "buddy:reminder:schedule"
    assert keys.processing == "buddy:reminder:processing"
    assert keys.retry == "buddy:reminder:retry"
    assert keys.dead_letter == "buddy:reminder:dead-letter"
    assert keys.payload("67abc:2026-08-30T10:00:00Z") == (
        "buddy:reminder:payload:67abc:2026-08-30T10:00:00Z"
    )


def test_retry_relay_survives_conversation_redis_timeout(monkeypatch):
    import asyncio

    from redis.exceptions import TimeoutError as RedisTimeoutError

    from apps.api_gateway.workers import conversation_workers

    calls = {"n": 0}
    recycled = {"n": 0}

    async def fake_xrange(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] <= 2:
            raise RedisTimeoutError("Timeout reading from redis:6379")
        raise asyncio.CancelledError()

    async def fake_recycle(_client=None):
        recycled["n"] += 1

    async def instant_sleep(_seconds):
        return None

    monkeypatch.setattr(conversation_workers.redis_client, "xrange", fake_xrange)
    monkeypatch.setattr(conversation_workers.asyncio, "sleep", instant_sleep)
    monkeypatch.setattr(
        "services.queue.shared_redis.recycle_broken_redis_pool",
        fake_recycle,
    )

    async def run():
        with pytest.raises(asyncio.CancelledError):
            await conversation_workers.run_retry_relay()

    asyncio.run(run())
    assert recycled["n"] >= 1
    assert calls["n"] >= 3


def test_retry_relay_retries_xrange_after_timeout(monkeypatch):
    import asyncio

    from redis.exceptions import TimeoutError as RedisTimeoutError

    from apps.api_gateway.workers import conversation_workers

    calls = {"n": 0}
    recycled = {"n": 0}

    async def fake_xrange(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RedisTimeoutError("Timeout reading from redis:6379")
        return []

    async def fake_recycle(_client=None):
        recycled["n"] += 1

    monkeypatch.setattr(conversation_workers.redis_client, "xrange", fake_xrange)
    monkeypatch.setattr(
        "services.queue.shared_redis.recycle_broken_redis_pool",
        fake_recycle,
    )

    entries = asyncio.run(conversation_workers._read_retry_stream())
    assert entries == []
    assert calls["n"] == 2
    assert recycled["n"] == 1


def test_supervised_worker_restarts_after_timeout(monkeypatch):
    import asyncio

    from apps.api_gateway.workers.main import _run_supervised

    calls = {"n": 0}

    async def flaky():
        calls["n"] += 1
        if calls["n"] == 1:
            raise TimeoutError("Timeout reading from 127.0.0.1:6379")

    async def instant_sleep(_seconds):
        return None

    monkeypatch.setattr(asyncio, "sleep", instant_sleep)
    asyncio.run(_run_supervised("retry-relay", flaky))
    assert calls["n"] == 2


def test_supervised_worker_does_not_restart_on_fcm_config_error(monkeypatch):
    import asyncio

    from apps.api_gateway.workers.main import _run_supervised
    from services.reminders.fcm_factory import ReminderFcmConfigError

    calls = {"n": 0}

    async def broken():
        calls["n"] += 1
        raise ReminderFcmConfigError("firebase-admin is not installed")

    async def stop_soon():
        await asyncio.sleep(0)
        raise asyncio.CancelledError()

    class _Gate(asyncio.Event):
        async def wait(self):
            await stop_soon()

    monkeypatch.setattr(asyncio, "Event", _Gate)

    async def run():
        with pytest.raises(asyncio.CancelledError):
            await _run_supervised("reminder-worker", broken)

    asyncio.run(run())
    assert calls["n"] == 1
