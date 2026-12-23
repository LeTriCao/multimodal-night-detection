"""Cross-platform idle-sleep guard for long-running training, evaluation, and caching jobs.

On Windows (`sys.platform == "win32"`), calls `kernel32.SetThreadExecutionState` with
`ES_CONTINUOUS | ES_SYSTEM_REQUIRED` (`0x80000001`), preventing idle system sleep while
still allowing the display/screen to power off normally for cooling and energy savings.
On exit (including exceptions and KeyboardInterrupt), restores `ES_CONTINUOUS` (`0x80000000`)
so Windows resumes its normal sleep schedule immediately.

On non-Windows platforms (Linux, macOS, Google Colab), acts as a safe no-op.
Supports nested `with prevent_system_sleep():` calls cleanly via a thread-safe reference count.
"""

from __future__ import annotations

import ctypes
import sys
import threading
from contextlib import contextmanager
from typing import Callable, Iterator, Optional

ES_CONTINUOUS = 0x80000000
ES_SYSTEM_REQUIRED = 0x00000001

_STATE_LOCK = threading.Lock()
_ACTIVE_DEPTH = 0


def _default_set_execution_state(flags: int) -> int:
    if sys.platform != "win32":
        return 0
    windll = getattr(ctypes, "windll", None)
    if windll is None:
        return 0
    kernel32 = getattr(windll, "kernel32", None)
    if kernel32 is None:
        return 0
    return int(kernel32.SetThreadExecutionState(ctypes.c_uint(int(flags))))


@contextmanager
def prevent_system_sleep(
    enabled: bool = True,
    _setter: Optional[Callable[[int], int]] = None,
) -> Iterator[bool]:
    """Prevent Windows idle sleep while keeping display auto-off enabled.

    Args:
        enabled: Set False to disable the guard cleanly (e.g., unit tests or dry runs).
        _setter: Optional injection hook for deterministic unit testing.

    Yields:
        True if the execution-state guard was actively engaged on this platform, else False.
    """
    global _ACTIVE_DEPTH

    if not enabled:
        yield False
        return

    setter = _setter or _default_set_execution_state
    is_active = _setter is not None or sys.platform == "win32"

    if not is_active:
        yield False
        return

    acquired = False
    try:
        with _STATE_LOCK:
            if _ACTIVE_DEPTH == 0:
                setter(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)
            _ACTIVE_DEPTH += 1
            acquired = True
        yield True
    finally:
        if acquired:
            with _STATE_LOCK:
                _ACTIVE_DEPTH = max(0, _ACTIVE_DEPTH - 1)
                if _ACTIVE_DEPTH == 0:
                    try:
                        setter(ES_CONTINUOUS)
                    except Exception:
                        pass
