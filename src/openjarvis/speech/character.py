"""Desktop wallpaper that shows what the hands-free assistant is doing (Windows).

The user picks a picture for each state. One with a transparent background is
drawn on the user's own wallpaper, as large as a desktop icon. The change is not
saved in the user's profile, and the wallpaper they had before comes back when
listening stops.

A click on such a character turns the camera on or off, to use a hand as the mouse.
Two claps turn it on, too.
"""

from __future__ import annotations

import atexit
import hashlib
import io
import json
import logging
import os
import queue
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import zipfile
from pathlib import Path, PurePosixPath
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
    "confused": ("confused", "speaking", "listening", "idle"),
}

_DIRECTORY = DEFAULT_CONFIG_DIR / "character"
_ORIGINAL_FILE = _DIRECTORY / "original.json"
_SPI_SETDESKWALLPAPER = 0x0014
_SPI_GETDESKWALLPAPER = 0x0073
_SPIF_SENDCHANGE = 0x0002  # without SPIF_UPDATEINIFILE, so it is not saved
_MAX_PATH = 260
_COLOR_DESKTOP = 1
_CURRENT_SETTINGS = -1
_MAX_PICTURE_BYTES = 50_000_000
_LOGPIXELSY = 90
_MONITOR_DEFAULTTOPRIMARY = 1
# At 100 % scaling. A desktop icon with its name is about this tall.
_CHARACTER_HEIGHT = 100
_CHARACTER_MARGIN = 24
_SAME_PICTURE = 2  # mean difference of gray levels

_CLICK_POLL_SECONDS = 0.02
# Starting the camera takes a moment, in which people tend to click again.
_CLICK_PAUSE_SECONDS = 3.0
_VK_LBUTTON = 0x01

_wanted: Optional[queue.SimpleQueue[str]] = None
# Where the character stands, in the units of the mouse position.
_spot: Optional[tuple[float, float, float, float]] = None
_camera: Optional[subprocess.Popen] = None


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


def _screen() -> tuple[tuple[int, int], tuple[int, int], float, float]:
    """Return the size, the corner above the taskbar, and the scaling, in pixels.

    The last number is how many pixels one unit of the mouse position is.
    """
    import win32api
    import win32gui
    import win32print

    mode = win32api.EnumDisplaySettings(None, _CURRENT_SETTINGS)
    size = mode.PelsWidth, mode.PelsHeight
    monitor = win32api.MonitorFromPoint((0, 0), _MONITOR_DEFAULTTOPRIMARY)
    info = win32api.GetMonitorInfo(monitor)
    # Windows gives these in smaller units if Python does not handle scaling.
    ratio = size[1] / info["Monitor"][3]
    corner = round(info["Work"][2] * ratio), round(info["Work"][3] * ratio)
    context = win32gui.GetDC(0)
    try:
        scaling = win32print.GetDeviceCaps(context, _LOGPIXELSY) / 96
    finally:
        win32gui.ReleaseDC(0, context)
    return size, corner, scaling * ratio, ratio


def _desktop_color() -> tuple[int, int, int]:
    import ctypes

    color = ctypes.WinDLL("user32").GetSysColor(_COLOR_DESKTOP)
    return color & 0xFF, color >> 8 & 0xFF, color >> 16 & 0xFF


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


def _draw(picture: Path, original: str) -> Path:
    """Return *picture*, drawn on the *original* wallpaper if it is a cutout."""
    from PIL import Image, ImageOps

    with Image.open(picture) as image:
        if not image.has_transparency_data:
            return picture
        cutout = image.convert("RGBA")
    global _spot
    size, corner, scaling, ratio = _screen()
    if original and Path(original).is_file():
        with Image.open(original) as image:
            desktop = ImageOps.fit(image.convert("RGB"), size)
    else:
        desktop = Image.new("RGB", size, _desktop_color())
    cutout = ImageOps.contain(cutout, (size[0], round(_CHARACTER_HEIGHT * scaling)))
    margin = round(_CHARACTER_MARGIN * scaling)
    place = corner[0] - cutout.width - margin, corner[1] - cutout.height
    desktop.paste(cutout, place, cutout)
    right, bottom = place[0] + cutout.width, place[1] + cutout.height
    _spot = place[0] / ratio, place[1] / ratio, right / ratio, bottom / ratio
    content = io.BytesIO()
    desktop.save(content, "JPEG", quality=95, subsampling=0)
    # A new name each time, since Windows may keep showing an old file's content.
    digest = hashlib.sha256(content.getbuffer()).hexdigest()[:12]
    for old in _DIRECTORY.glob(f"{picture.stem}-drawn*.jpg"):
        old.unlink()
    drawn = _DIRECTORY / f"{picture.stem}-drawn-{digest}.jpg"
    drawn.write_bytes(content.getbuffer())
    return drawn


def _is_ours(path: str) -> bool:
    """Whether the wallpaper at *path* is one that :func:`_draw` made.

    After a reboot Windows can show its own working copy of it, which must not
    be taken for the user's wallpaper.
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


def _work(wanted: queue.SimpleQueue[str]) -> None:
    shown = None
    drawn: dict[tuple, Path] = {}
    try:
        if not _is_ours(_get_wallpaper()):
            # Left over from a listener that could not clean up, before a reboot.
            _ORIGINAL_FILE.unlink(missing_ok=True)
    except Exception:
        logger.warning("Could not read the wallpaper", exc_info=True)
    while True:
        state = wanted.get()
        while not wanted.empty():  # only the latest state matters
            state = wanted.get()
        try:
            if not any(_chosen(name) for name in STATES):
                shown = None
                continue
            original = _original()
            # All of them the first time, so that later changes are instant.
            for picture in filter(None, map(_chosen, STATES)):
                key = picture, picture.stat().st_mtime_ns
                if key not in drawn:
                    drawn[key] = _draw(picture, original)
            picture = next(filter(None, map(_chosen, STATES[state])), None)
            key = (picture, picture.stat().st_mtime_ns) if picture else (original,)
            if key != shown:
                _set_wallpaper(str(drawn[key]) if picture else original)
                shown = key
        except Exception:
            logger.warning("Could not change the wallpaper", exc_info=True)


def _clicked_at() -> Optional[tuple[int, int]]:
    """Return where the mouse is, if its left button was pressed just now."""
    import ctypes

    import win32api

    # Any bit: down now, or a tap that is already over since the last call.
    if not ctypes.WinDLL("user32").GetAsyncKeyState(_VK_LBUTTON):
        return None
    return win32api.GetCursorPos()


def _is_on_character(x: int, y: int) -> bool:
    from openjarvis.speech.hand_mouse import DESKTOP_CLASSES, root_class_at

    if _spot is None:
        return False
    left, top, right, bottom = _spot
    if not (left <= x < right and top <= y < bottom):
        return False
    return root_class_at(x, y)[1] in DESKTOP_CLASSES  # not covered by a window


def _open_camera_large() -> None:
    """React to two claps. While the camera is on, it listens for them itself."""
    if _camera is None or _camera.poll() is not None:
        print("Two claps: opening the camera.", flush=True)  # for the log
        toggle_camera(full=True)


def toggle_camera(*, full: bool = False) -> None:
    """Turn the hand pointer on, or off if it is on.

    With *full* its window fills the screen.
    """
    global _camera
    import psutil

    from openjarvis.speech import hand_mouse

    if _camera is not None and _camera.poll() is None:
        # On Windows the interpreter of a virtual environment is a child of this.
        try:
            for child in psutil.Process(_camera.pid).children(recursive=True):
                child.kill()
        except psutil.Error:
            pass
        _camera.kill()
        _camera = None
        return
    with open(DEFAULT_CONFIG_DIR / "camera.log", "w", encoding="utf-8") as log:
        _camera = subprocess.Popen(
            hand_mouse.command(os.getpid(), full=full),
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=log,
            env={**os.environ, "PYTHONIOENCODING": "utf-8"},
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )


def _watch_clicks() -> None:
    ignore_until = 0.0
    while True:
        time.sleep(_CLICK_POLL_SECONDS)
        try:
            place = _clicked_at()
            if (
                place is not None
                and time.monotonic() >= ignore_until
                and _is_on_character(*place)
            ):
                ignore_until = time.monotonic() + _CLICK_PAUSE_SECONDS
                toggle_camera()
        except Exception:
            logger.warning("Could not react to a click", exc_info=True)
            time.sleep(1)


def start() -> None:
    """Let :func:`show` change the wallpaper from now on."""
    from openjarvis.speech import clap, hand_mouse

    global _wanted
    if sys.platform != "win32" or _wanted is not None:
        return
    _wanted = queue.SimpleQueue()
    # Windows can take a moment, which must not hold up the conversation.
    threading.Thread(
        target=_work, args=(_wanted,), name="character", daemon=True
    ).start()
    threading.Thread(target=_watch_clicks, name="character-click", daemon=True).start()
    threading.Thread(
        target=clap.watch,
        args=(hand_mouse.sound_model, _open_camera_large),
        name="clap",
        daemon=True,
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
    "restore",
    "show",
    "start",
    "toggle_camera",
]
