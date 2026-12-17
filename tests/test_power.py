"""Unit tests for `src.utils.power.prevent_system_sleep`."""

from __future__ import annotations

import pytest

from src.utils import power
from src.utils.power import ES_CONTINUOUS, ES_SYSTEM_REQUIRED, prevent_system_sleep


def test_prevent_system_sleep_calls_windows_flags_and_restores_on_exit() -> None:
    calls = []
    with prevent_system_sleep(_setter=lambda f: calls.append(f) or 1) as active:
        assert active is True
        assert calls == [ES_CONTINUOUS | ES_SYSTEM_REQUIRED]
    assert calls == [ES_CONTINUOUS | ES_SYSTEM_REQUIRED, ES_CONTINUOUS]


def test_prevent_system_sleep_restores_on_exception() -> None:
    calls = []
    with pytest.raises(RuntimeError, match="boom"):
        with prevent_system_sleep(_setter=lambda f: calls.append(f) or 1):
            raise RuntimeError("boom")
    assert calls == [ES_CONTINUOUS | ES_SYSTEM_REQUIRED, ES_CONTINUOUS]


def test_prevent_system_sleep_nested_refcount_restores_only_on_outer_exit() -> None:
    calls = []
    setter = lambda f: calls.append(f) or 1
    with prevent_system_sleep(_setter=setter):
        with prevent_system_sleep(_setter=setter):
            assert calls == [ES_CONTINUOUS | ES_SYSTEM_REQUIRED]
        # Still inside outer guard -> must NOT reset yet
        assert calls == [ES_CONTINUOUS | ES_SYSTEM_REQUIRED]
    assert calls == [ES_CONTINUOUS | ES_SYSTEM_REQUIRED, ES_CONTINUOUS]


def test_prevent_system_sleep_noop_on_non_windows(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(power.sys, "platform", "linux")
    with prevent_system_sleep() as active:
        assert active is False


def test_prevent_system_sleep_real_platform_smoke() -> None:
    """Smoke test invoking the real OS path cleanly without side effects."""
    with prevent_system_sleep() as active:
        assert isinstance(active, bool)
