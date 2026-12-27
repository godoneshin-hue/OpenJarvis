"""Space bar that cuts off speech playback, even when no terminal has focus."""

from __future__ import annotations

import logging
import sys
import threading
from contextlib import contextmanager
from typing import Iterator

logger = logging.getLogger(__name__)

_VK_SPACE = 0x20
_MOD_NOREPEAT = 0x4000
_WM_HOTKEY = 0x0312
_PM_REMOVE = 0x0001
_HOTKEY_ID = 1


def _watch_space(pressed: threading.Event, done: threading.Event) -> None:
    # A registered hotkey reports only this key, unlike a keyboard hook, which
    # sees everything typed. Registration and messages belong to this thread.
    import ctypes
    from ctypes import wintypes

    user32 = ctypes.WinDLL("user32", use_last_error=True)
    if not user32.RegisterHotKey(None, _HOTKEY_ID, _MOD_NOREPEAT, _VK_SPACE):
        logger.warning(
            "Space cannot interrupt speech (Windows error %s)", ctypes.get_last_error()
        )
        return
    try:
        message = wintypes.MSG()
        while not done.wait(0.02):
            if user32.PeekMessageW(
                ctypes.byref(message), None, _WM_HOTKEY, _WM_HOTKEY, _PM_REMOVE
            ):
                pressed.set()
                return
    finally:
        user32.UnregisterHotKey(None, _HOTKEY_ID)


@contextmanager
def space_interrupt() -> Iterator[threading.Event]:
    """Yield an event that is set when Space is pressed inside the block.

    Other programs do not get the key until the block ends. Only Windows is
    supported; elsewhere the event is never set.
    """
    pressed = threading.Event()
    if sys.platform != "win32":
        yield pressed
        return
    done = threading.Event()
    watcher = threading.Thread(
        target=_watch_space, args=(pressed, done), name="space-interrupt", daemon=True
    )
    watcher.start()
    try:
        yield pressed
    finally:
        done.set()
        watcher.join(timeout=1)


__all__ = ["space_interrupt"]
