"""A character that shows what the hands-free assistant is doing (Windows).

The user picks a picture for each state. One with a transparent background is shown in
a small window that can be dragged. Any other becomes the wallpaper. That change is not
saved in the user's profile, and the wallpaper they had before comes back when
listening stops.

A click on the character turns the camera on or off, to use a hand as the mouse. Two
claps turn it on, too.
"""

from __future__ import annotations

import atexit
import json
import logging
import os
import queue
import shutil
import subprocess
import sys
import tempfile
import threading
import zipfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path, PurePosixPath
from typing import Optional

from openjarvis.core.config import DEFAULT_CONFIG_DIR
from openjarvis.speech import hand_mouse

logger = logging.getLogger(__name__)

PICTURE_TYPES = (".png", ".jpg", ".jpeg", ".bmp")
# What to show for each state, best first. After these, the user's own wallpaper.
STATES = {
    "idle": ("idle",),
    "listening": ("listening", "idle"),
    "thinking": ("thinking", "listening", "idle"),
    "speaking": ("speaking", "listening", "idle"),
    "confused": ("confused", "speaking", "listening", "idle"),
}

_DIRECTORY = DEFAULT_CONFIG_DIR / "character"
_ORIGINAL_FILE = _DIRECTORY / "original.json"
_PLACE_FILE = _DIRECTORY / "place.json"
_HIDDEN_FILE = _DIRECTORY / "hidden"  # exists while the user wants no pictures
_HIDDEN_CHECK_SECONDS = 0.5
_SPI_SETDESKWALLPAPER = 0x0014
_SPI_GETDESKWALLPAPER = 0x0073
_SPIF_SENDCHANGE = 0x0002  # without SPIF_UPDATEINIFILE, so it is not saved
_MAX_PATH = 260
_MAX_PICTURE_BYTES = 50_000_000
_SAME_PICTURE = 2  # mean difference of gray levels
_MAX_WAITING_SOUNDS = 100  # ~6 s
_GREETINGS = {
    "ko": {
        "ready": "나 켜져 있어! '컴퓨터'라고 불러 줘",
        "starting": "켜지는 중이야… 잠깐만!",
    },
    "ja": {
        "ready": "起きてるよ!「コンピューター」と呼んでね",
        "starting": "起動中… ちょっと待ってね",
    },
    "en": {
        "ready": "I'm on! Just say 'computer'",
        "starting": "Starting… one moment!",
    },
}

_wanted: Optional[queue.SimpleQueue[Optional[str]]] = None
_camera: Optional[_CameraProcess] = None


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


def choose_from_zip(archive: Path) -> list[str]:
    """Use the pictures in *archive* that are named after a state."""
    chosen = []
    with zipfile.ZipFile(archive) as files, tempfile.TemporaryDirectory() as folder:
        for item in files.infolist():
            name = PurePosixPath(item.filename)
            suffix = name.suffix.lower()
            if name.stem not in STATES or suffix not in PICTURE_TYPES:
                continue
            if item.file_size > _MAX_PICTURE_BYTES:
                raise ValueError(f"Too large: {name.name}")
            picture = Path(folder) / f"{name.stem}{suffix}"
            picture.write_bytes(files.read(item))
            choose(name.stem, picture)
            chosen.append(name.stem)
    return chosen


def forget(state: str) -> None:
    """Remove the copy that is used for *state*."""
    while (path := _chosen(state)) is not None:
        path.unlink()


def hide(hidden: bool = True) -> None:
    """Show no pictures, or show them again; also in a running listener."""
    if hidden:
        _DIRECTORY.mkdir(parents=True, exist_ok=True)
        _HIDDEN_FILE.touch()
    else:
        _HIDDEN_FILE.unlink(missing_ok=True)


def _picture(state: str) -> Optional[Path]:
    """Return what to show for *state*, if anything."""
    if _HIDDEN_FILE.exists():
        return None
    return next(filter(None, map(_chosen, STATES[state])), None)


def _original() -> str:
    """Return the user's own wallpaper, remembering it the first time."""
    try:
        return str(json.loads(_ORIGINAL_FILE.read_text(encoding="utf-8"))["path"])
    except (OSError, ValueError, KeyError, TypeError):
        pass
    path = _get_wallpaper()
    if path and Path(path).parent == _DIRECTORY:
        if Path(path).stem != "original":
            path = ""  # one of ours, left over from a crash
    elif path and Path(path).is_file() and not Path(path).suffix:
        # Windows' own working copy, which the next change overwrites.
        copy = _DIRECTORY / "original.jpg"
        shutil.copyfile(path, copy)
        path = str(copy)
    _ORIGINAL_FILE.write_text(json.dumps({"path": path}), encoding="utf-8")
    return path


def _is_cutout(picture: Path) -> bool:
    from PIL import Image

    with Image.open(picture) as image:
        return image.has_transparency_data


def _is_ours(path: str) -> bool:
    """Whether the wallpaper at *path* is one that an earlier version made.

    It drew cutouts on the user's wallpaper. After a reboot Windows can show its own
    working copy of that, which must not be taken for the user's wallpaper.
    """
    from PIL import Image, ImageChops, ImageStat

    if not path or not Path(path).is_file():
        return False
    if Path(path).parent == _DIRECTORY:
        return True
    if Path(path).suffix:
        return False

    def small(name: str | Path) -> Image.Image:
        with Image.open(name) as image:
            return image.convert("L").resize((64, 36))

    shown = small(path)
    return any(
        ImageStat.Stat(ImageChops.difference(shown, small(drawn))).mean[0]
        < _SAME_PICTURE
        for drawn in _DIRECTORY.glob("*-drawn*.jpg")
    )


def greeting(kind: str) -> str:
    """Return what the character says when it is "ready", or "starting"."""
    from openjarvis.core.config import load_config

    try:
        language = (load_config().speech.language or "en").split(",")[0].strip()
    except Exception:  # a broken config is reported elsewhere
        language = "en"
    return _GREETINGS.get(language, _GREETINGS["en"])[kind]


@contextmanager
def starting() -> Iterator[None]:
    """Show the character, thinking, until the listener shows its own."""
    from openjarvis.speech import character_window

    window = None
    try:
        picture = _picture("thinking")
        if sys.platform == "win32" and picture is not None and _is_cutout(picture):
            window = character_window.CharacterWindow(
                _PLACE_FILE, character_window.greet, greeting("starting")
            )
            window.show(picture)
            window.greet(for_good=True)
    except Exception:
        logger.warning("Could not show the character", exc_info=True)
    try:
        yield
    finally:
        if window is not None:
            window.close()


def _work(wanted: queue.SimpleQueue[Optional[str]]) -> None:
    """Show each state that is *wanted*, until None is."""
    from openjarvis.speech.character_window import CharacterWindow

    shown = None
    window = None
    try:
        # Left over from a listener that could not clean up.
        if _is_ours(_get_wallpaper()):
            restore()
        for drawn in _DIRECTORY.glob("*-drawn*.jpg"):
            drawn.unlink()
        _ORIGINAL_FILE.unlink(missing_ok=True)
    except Exception:
        logger.warning("Could not read the wallpaper", exc_info=True)
    state, hidden = "", False
    while True:
        try:
            state = wanted.get(timeout=_HIDDEN_CHECK_SECONDS)
        except queue.Empty:
            if not state or hidden == _HIDDEN_FILE.exists():
                continue
        while not wanted.empty():  # only the latest state matters
            state = wanted.get()
        if state is None:
            return
        try:
            hidden = _HIDDEN_FILE.exists()
            picture = _picture(state)
            cutout = picture is not None and _is_cutout(picture)
            if cutout and window is None:
                window = CharacterWindow(_PLACE_FILE, toggle_camera, greeting("ready"))
            if window is not None:
                window.show(picture if cutout else None)
            if picture is not None and not cutout:
                _original()  # remembers it
                wallpaper = str(picture)
            elif _ORIGINAL_FILE.exists():
                wallpaper = _original()
            else:
                continue
            key = wallpaper, picture and picture.stat().st_mtime_ns
            if key != shown:
                _set_wallpaper(wallpaper)
                shown = key
        except Exception:
            logger.warning("Could not show the character", exc_info=True)


class _CameraProcess:
    """The process that has the camera ready; see :mod:`hand_mouse`."""

    def __init__(self) -> None:
        self._messages: queue.Queue[bytes] = queue.Queue()
        self._process: Optional[subprocess.Popen] = None
        threading.Thread(target=self._send, name="camera", daemon=True).start()

    def toggle(self) -> None:
        self._messages.put(hand_mouse.message(hand_mouse.TOGGLE))

    def hear(self, sound: bytes) -> None:
        """Pass on what the assistant's microphone records, to hear claps."""
        if self._messages.qsize() < _MAX_WAITING_SOUNDS:  # it may still be loading
            self._messages.put(hand_mouse.message(hand_mouse.SOUND, sound))

    def _send(self) -> None:
        toggle = hand_mouse.message(hand_mouse.TOGGLE)
        self._start()
        while True:
            message = self._messages.get()
            try:
                if self._process is None or self._process.poll() is not None:
                    if message != toggle:
                        continue  # it crashed; only a click starts it again
                    self._start()
                self._process.stdin.write(message)
                self._process.stdin.flush()
            except Exception:
                logger.warning("The camera does not answer", exc_info=True)

    def _start(self) -> None:
        try:
            with open(DEFAULT_CONFIG_DIR / "camera.log", "w", encoding="utf-8") as log:
                # It ends when its input does, so also if this process is stopped.
                self._process = subprocess.Popen(
                    hand_mouse.command(),
                    stdin=subprocess.PIPE,
                    stdout=log,
                    stderr=log,
                    env={**os.environ, "PYTHONIOENCODING": "utf-8"},
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
        except OSError:
            logger.warning("Could not start the camera", exc_info=True)


def toggle_camera() -> None:
    """Turn the hand pointer on, or off if it is on."""
    if _camera is not None:
        _camera.toggle()


def start() -> None:
    """Let :func:`show` change the character from now on."""
    from openjarvis.speech import voice_io

    global _wanted, _camera
    if sys.platform != "win32" or _wanted is not None:
        return
    _wanted = queue.SimpleQueue()
    _camera = _CameraProcess()
    voice_io.Microphone.on_audio = staticmethod(_camera.hear)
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


__all__ = [
    "PICTURE_TYPES",
    "STATES",
    "choose",
    "choose_from_zip",
    "forget",
    "greeting",
    "hide",
    "restore",
    "show",
    "start",
    "starting",
    "toggle_camera",
]
