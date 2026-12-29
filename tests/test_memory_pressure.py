from __future__ import annotations

import asyncio

from services.observability import diagnostics


def test_memory_pressure_inactive_when_host_memory_unknown(monkeypatch):
    monkeypatch.setattr(diagnostics, "system_memory_percent", lambda: None)
    assert diagnostics.memory_pressure_active(92) is False


def test_memory_pressure_trips_at_threshold(monkeypatch):
    monkeypatch.setattr(diagnostics, "system_memory_percent", lambda: 96.35)
    assert diagnostics.memory_pressure_active(92) is True
    monkeypatch.setattr(diagnostics, "system_memory_percent", lambda: 80.0)
    assert diagnostics.memory_pressure_active(92) is False


def test_wait_for_memory_headroom_sleeps_only_under_pressure(monkeypatch):
    sleeps: list[float] = []

    async def fake_sleep(seconds):
        sleeps.append(seconds)

    monkeypatch.setattr(diagnostics.asyncio, "sleep", fake_sleep)
    monkeypatch.setattr(diagnostics, "system_memory_percent", lambda: 97.09)
    monkeypatch.setattr(diagnostics, "diag_log", lambda *args, **kwargs: None)

    paused = asyncio.run(diagnostics.wait_for_memory_headroom(2.0))
    assert paused is True
    assert sleeps == [2.0]

    monkeypatch.setattr(diagnostics, "system_memory_percent", lambda: 70.0)
    sleeps.clear()
    paused = asyncio.run(diagnostics.wait_for_memory_headroom(2.0))
    assert paused is False
    assert sleeps == []
