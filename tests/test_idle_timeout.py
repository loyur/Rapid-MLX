# SPDX-License-Identifier: Apache-2.0
"""Tests for idle timeout model unloading."""

import asyncio

import pytest

from vllm_mlx.engine.batched import BatchedEngine
from vllm_mlx.server import _idle_timeout_monitor


class _FakeEngine:
    def __init__(self):
        self._loaded = True
        self.last_request_time = 100.0
        self._request_count_since_last_check = 0
        self.stop_calls = 0

    async def stop(self):
        self.stop_calls += 1
        self._loaded = False


@pytest.mark.asyncio
async def test_idle_timeout_monitor_stops_loaded_idle_engine(monkeypatch):
    import vllm_mlx.server as server

    engine = _FakeEngine()
    sleep_calls = 0

    async def fake_sleep(_seconds):
        nonlocal sleep_calls
        sleep_calls += 1
        if sleep_calls > 1:
            raise asyncio.CancelledError

    monkeypatch.setattr(server.asyncio, "sleep", fake_sleep)
    monkeypatch.setattr(server.time, "time", lambda: 161.0)

    with pytest.raises(asyncio.CancelledError):
        await _idle_timeout_monitor(engine, idle_seconds=60)

    assert engine.stop_calls == 1
    assert engine._loaded is False
    assert engine._request_count_since_last_check == 0


@pytest.mark.asyncio
async def test_idle_timeout_monitor_resets_activity_without_stopping(monkeypatch):
    import vllm_mlx.server as server

    engine = _FakeEngine()
    engine._request_count_since_last_check = 2
    sleep_calls = 0

    async def fake_sleep(_seconds):
        nonlocal sleep_calls
        sleep_calls += 1
        if sleep_calls > 1:
            raise asyncio.CancelledError

    monkeypatch.setattr(server.asyncio, "sleep", fake_sleep)

    with pytest.raises(asyncio.CancelledError):
        await _idle_timeout_monitor(engine, idle_seconds=60)

    assert engine.stop_calls == 0
    assert engine._request_count_since_last_check == 0


@pytest.mark.asyncio
async def test_batched_engine_start_lock_prevents_duplicate_loads():
    engine = BatchedEngine.__new__(BatchedEngine)
    engine._loaded = False
    engine._idle_lock = asyncio.Lock()
    engine.load_calls = 0

    async def fake_do_start():
        engine.load_calls += 1
        await asyncio.sleep(0)
        engine._loaded = True

    engine._do_start = fake_do_start

    await asyncio.gather(engine.start(), engine.start())

    assert engine.load_calls == 1
    assert engine._loaded is True


def test_batched_engine_touch_updates_idle_counters(monkeypatch):
    engine = BatchedEngine.__new__(BatchedEngine)
    engine.last_request_time = 1.0
    engine._request_count_since_last_check = 0

    monkeypatch.setattr("vllm_mlx.engine.batched.time.time", lambda: 42.0)

    engine.touch()

    assert engine.last_request_time == 42.0
    assert engine._request_count_since_last_check == 1
