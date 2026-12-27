"""Desktop wallpaper that shows what the hands-free assistant is doing (Windows).

The user picks a picture for each state. The change is not saved in the user's
profile, and the wallpaper they had before comes back when listening stops.
"""

from __future__ import annotations

import atexit
import json
import logging
import queue
import shutil
import sys
import threading
from pathlib import Path
from typing import Optional

from openjarvis.core.config import DEFAULT_CONFIG_DIR

logger = logging.getLogger(__name__)

PICTURE_TYPES = (".png", ".jpg", ".jpeg", ".bmp")
# What to show for each state, best first. After these, the user's own wallpaper.
STATES = {
    "idle": ("idle",),
    "listening": ("listening", "idle"),
    "thinking": ("thinking", "listening", "idle"),
    "speaking": ("speaking", "listening", "idle"),
}

_DIRECTORY = DEFAULT_CONFIG_DIR / "character"
_ORIGINAL_FILE = _DIRECTORY / "original.json"
_SPI_SETDESKWALLPAPER = 0x0014
_SPI_GETDESKWALLPAPER = 0x0073
_SPIF_SENDCHANGE = 0x0002  # without SPIF_UPDATEINIFILE, so it is not saved
_MAX_PATH = 260

_wanted: Optional[queue.SimpleQueue[str]] = None


def _get_wallpaper() -> str:
    import ctypes

    path = ctypes.create_unicode_buffer(_MAX_PATH)
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    if not user32.SystemParametersInfoW(_SPI_GETDESKWALLPAPER, _MAX_PATH, path, 0):
        raise ctypes.WinError(ctypes.get_last_error())
    return path.value


def _set_wallpaper(path: str) -> None:
    import ctypes

    user32 = ctypes.WinDLL("user32", use_last_error=True)
    if not user32.SystemParametersInfoW(
        _SPI_SETDESKWALLPAPER, 0, ctypes.c_wchar_p(path), _SPIF_SENDCHANGE
    ):
        raise ctypes.WinError(ctypes.get_last_error())


def _chosen(name: str) -> Optional[Path]:
    for suffix in PICTURE_TYPES:
        path = _DIRECTORY / f"{name}{suffix}"
        if path.is_file():
            return path
    return None


def choose(state: str, picture: Path) -> None:
    """Use a copy of *picture* for *state*."""
    suffix = picture.suffix.lower()
    if state not in STATES or suffix not in PICTURE_TYPES:
        raise ValueError(f"Not a usable picture: {picture.name}")
    _DIRECTORY.mkdir(parents=True, exist_ok=True)
    copy = _DIRECTORY / f"{state}.new"
    shutil.copyfile(picture, copy)
    forget(state)
    copy.replace(_DIRECTORY / f"{state}{suffix}")


def forget(state: str) -> None:
    """Remove the copy that is used for *state*."""
    while (path := _chosen(state)) is not None:
        path.unlink()


def _original() -> str:
    """Return the user's own wallpaper, remembering it the first time."""
    try:
        return str(json.loads(_ORIGINAL_FILE.read_text(encoding="utf-8"))["path"])
    except (OSError, ValueError, KeyError, TypeError):
        pass
    path = _get_wallpaper()
    if path and Path(path).parent == _DIRECTORY:
        path = ""  # one of ours, left over from a crash
    elif path and Path(path).is_file() and not Path(path).suffix:
        # Windows' own working copy, which the next change overwrites.
        copy = _DIRECTORY / "original.jpg"
        shutil.copyfile(path, copy)
        path = str(copy)
    _ORIGINAL_FILE.write_text(json.dumps({"path": path}), encoding="utf-8")
    return path


def _work(wanted: queue.SimpleQueue[str]) -> None:
    shown = None
    while True:
        state = wanted.get()
        while not wanted.empty():  # only the latest state matters
            state = wanted.get()
        try:
            if not any(_chosen(name) for name in STATES):
                shown = None
                continue
            original = _original()
            picture = next(filter(None, map(_chosen, STATES[state])), None)
            path = str(picture) if picture else original
            if path != shown:
                _set_wallpaper(path)
                shown = path
        except Exception:
            logger.warning("Could not change the wallpaper", exc_info=True)


def start() -> None:
    """Let :func:`show` change the wallpaper from now on."""
    global _wanted
    if sys.platform != "win32" or _wanted is not None:
        return
    _wanted = queue.SimpleQueue()
    # Windows can take a moment, which must not hold up the conversation.
    threading.Thread(
        target=_work, args=(_wanted,), name="character", daemon=True
    ).start()
    atexit.register(restore)


def show(state: str) -> None:
    """Show the picture for *state*, if the user chose any."""
    if _wanted is not None:
        _wanted.put(state)


def restore() -> None:
    """Bring back the wallpaper the user had before."""
    if sys.platform != "win32" or not _ORIGINAL_FILE.exists():
        return
    try:
        _set_wallpaper(_original())
        _ORIGINAL_FILE.unlink()
    except Exception:
        logger.warning("Could not restore the wallpaper", exc_info=True)


__all__ = ["PICTURE_TYPES", "STATES", "choose", "forget", "restore", "show", "start"]
