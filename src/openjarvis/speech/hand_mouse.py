"""Move the mouse pointer with a hand in front of the camera (Windows).

A window shows the camera while it is on. Pictures are looked at on this computer
only: none is saved or sent. The voice assistant runs this as a module, so that a crash
in the camera driver cannot end it. That process gets ready with the camera off, and
turns it on when the assistant asks or when it hears two claps.
"""

from __future__ import annotations

import hashlib
import logging
import math
import os
import queue
import struct
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import IO, Any, Callable, Mapping, Optional, Sequence

from openjarvis.core.config import DEFAULT_CONFIG_DIR

logger = logging.getLogger(__name__)

_MODEL_FILE = DEFAULT_CONFIG_DIR / "hand_landmarker.task"
_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)
_MODEL_SHA256 = "fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1"

# Points of a hand: https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker
_WRIST, _THUMB_TIP, _INDEX_KNUCKLE, _INDEX_TIP = 0, 4, 5, 8
_LITTLE_KNUCKLE = 17
_PALM = (0, 1, 5, 9, 13, 17)
_PALM_COLOR = (200, 200, 200)
_FINGERS = (  # a color for each, as in OpenPose; blue, green, red
    ((1, 2, 3, 4), (60, 60, 255)),
    ((5, 6, 7, 8), (0, 200, 255)),
    ((9, 10, 11, 12), (90, 220, 60)),
    ((13, 14, 15, 16), (255, 160, 30)),
    ((17, 18, 19, 20), (255, 70, 200)),
)

# The part of the picture that covers the whole screen, so that its edges can be
# reached with the hand still in view: left, top, right, bottom.
_REACH = (0.2, 0.15, 0.8, 0.7)
# Distance of thumb and index finger, relative to the size of the palm.
# Pinching moves the fingertip, so the pointer holds still while the fingers approach
# each other. It must not when they are only near each other, or for long: many people
# point like that, and a finger that points at the camera looks folded.
_PINCH_NEAR = 0.55
_PINCH_FAR = 0.65  # it moves again
_APPROACH = 0.1  # by this much within the following time
_APPROACH_SECONDS = 0.5
_HOLD_SECONDS = 0.5
_HOLD_DISTANCE = 0.06  # of the hand, as a share of the screen
_PINCH_BEGINS_SECONDS = 0.1  # before that, the fingertip already moves
_PINCH_CLOSED = 0.33
_PINCH_OPEN = 0.45
_PINCH_FRAMES = 2  # one alone may be a misreading; also for opening
# A pinch that goes on and moves is a drag. Shares of the screen, and seconds.
_DRAG_DISTANCE = 0.025
_DRAG_SECONDS = 0.2
_DROP_SECONDS = 0.25  # of open fingers that look like a fist
# Length of the index finger, relative to the same: photos of fists gave 0.16 to
# 0.25, and of pinches 0.62 to 0.78.
_FOLDED = 0.4
# A palm that leans towards the camera looks shorter, but not narrower.
_PALM_WIDTHS = 1.3

# A slow hand moves the pointer less than its own way, to hit small things, and a
# fast one all of it. Distances are shares of the screen's width.
_FULL_SPEED = 0.4  # per second
_SLOWEST_SHARE = 0.4
_LARGEST_OFFSET = 0.06  # between the hand and the pointer, as a result
_OFFSET_RECOVERY = 3.0  # share of it that ends per distance of a fast hand
_SCREEN_SHAPE = 9 / 16

_GLIDE_SECONDS = 0.008  # between the steps in which the pointer moves on
_GLIDE_SHARE = 0.6  # of the rest of its way

_CAMERA_SIZE = (1280, 720)
_FAST_CAMERA_SIZE = (640, 480)  # for cameras that are slow at the size above
_SPEED_PICTURES = 30
_REPORT_PICTURES = 150
_SLOW_SECONDS = 0.06  # for each picture
_WINDOW = "Hand (Esc: camera off)"
_WINDOW_SIZE = (400, 225)
_GROW_STEPS = 8
_GROW_STEP_MS = 15
_WINDOW_MARGIN = 24
_TASKBAR = 60
_NO_HAND_SECONDS = 60.0
_MISSED_SECONDS = 0.3  # a moving hand is missed in single pictures
_NO_PICTURE_SECONDS = 5.0
_ESC = 27
_STARTING = "카메라 켜는 중…"
_STARTING_FONT = "malgun.ttf"
_CLICK_SECONDS = 0.3  # how long a click is shown

# Starts the lines of the log that tell what the hand did.
ACTION = "Hand action:"
_DESKTOP, _CAMERA_WINDOW = "desktop", "camera"

# Messages from the voice assistant: a kind and the length of the content.
_MESSAGE = struct.Struct("<cI")
TOGGLE, SOUND = b"t", b"s"

_GA_ROOT = 2
_MOUSEEVENTF_LEFTDOWN, _MOUSEEVENTF_LEFTUP = 0x0002, 0x0004
_SWP_NOSIZE_NOZORDER_NOACTIVATE = 0x0001 | 0x0004 | 0x0010
_REFUSED_MOVES = 30  # before it is worth a line in the log
_DOUBLE_CLICK_SECONDS = 0.35  # less than Windows' usual limit
_MB_ICONWARNING_TOPMOST = 0x30 | 0x40000
_DESKTOP_CLASSES = ("Progman", "WorkerW")


_refused = 0  # moves of the pointer in a row that Windows did not do


class _Smooth:
    """One Euro filter: steady while the hand rests, quick while it moves."""

    def __init__(self, cutoff: float = 2.0, speed_weight: float = 25.0) -> None:
        self._cutoff, self._weight = cutoff, speed_weight
        self._value: Optional[float] = None
        self._speed = 0.0

    def __call__(self, value: float, seconds: float) -> float:
        if self._value is None:
            self._value = value
            return value
        speed = (value - self._value) / seconds
        self._speed += self._share(1.0, seconds) * (speed - self._speed)
        cutoff = self._cutoff + self._weight * abs(self._speed)
        self._value += self._share(cutoff, seconds) * (value - self._value)
        return self._value

    @staticmethod
    def _share(cutoff: float, seconds: float) -> float:
        return 1 / (1 + 1 / (2 * math.pi * cutoff * seconds))


@dataclass(frozen=True)
class Pointer:
    """Where the hand points, as shares of the screen's width and height."""

    x: float
    y: float
    pinched: bool = False
    click: bool = False  # the button goes down now
    pressed: bool = False  # it is down
    dragging: bool = False


class HandMouse:
    """Turn the points of a hand into pointer movement and clicks."""

    def __init__(self) -> None:
        self.lost()

    def lost(self) -> None:
        """Start over, because no hand is in view."""
        self._smooth = _Smooth(), _Smooth()
        self._hand: Optional[tuple[float, float]] = None
        self._offset = (0.0, 0.0)  # from the hand to the pointer
        self._place = (0.0, 0.0)
        self._places: deque[tuple[float, float, float]] = deque(maxlen=30)
        self._held = False
        self._hold_from: Optional[tuple[float, float, float]] = None
        self._pinches: deque[tuple[float, float]] = deque(maxlen=30)
        self._open_since: Optional[float] = None
        self._time = 0.0
        self._closed_frames = 0
        self._open_frames = 0
        # A hand that comes into view with closed fingers must not click.
        self._pinched = True
        self._pressed_at: Optional[tuple[float, float, float]] = None
        self._dragging = False

    def update(
        self,
        points: Sequence[tuple[float, float]],
        now: float,
        size: tuple[int, int],
    ) -> Pointer:
        """Take 21 *points* in pixels of a mirrored camera picture of *size*."""

        def distance(a: int, b: int) -> float:
            return math.dist(points[a], points[b])

        palm = max(
            distance(_WRIST, _INDEX_KNUCKLE),
            distance(_INDEX_KNUCKLE, _LITTLE_KNUCKLE) * _PALM_WIDTHS,
            1.0,
        )
        pinch = distance(_THUMB_TIP, _INDEX_TIP) / palm
        # In a fist the thumb is near the index finger, too.
        fist = distance(_INDEX_KNUCKLE, _INDEX_TIP) / palm < _FOLDED
        left, top, right, bottom = _REACH
        x, y = points[_INDEX_TIP]
        seconds = max(now - self._time, 0.001)
        self._time = now
        x = self._smooth[0]((x / size[0] - left) / (right - left), seconds)
        y = self._smooth[1]((y / size[1] - top) / (bottom - top), seconds)
        if self._pressed_at is not None and not self._dragging:
            since, from_x, from_y = self._pressed_at
            way = math.hypot(x - from_x, (y - from_y) * _SCREEN_SHAPE)
            self._dragging = way > _DRAG_DISTANCE and now - since >= _DRAG_SECONDS
        if self._dragging:  # opening the fingers must not move what is dropped
            hold = pinch > _PINCH_OPEN
        else:
            knuckle = points[_INDEX_KNUCKLE]
            hold = self._has_to_hold(
                0.0 if fist else pinch,
                knuckle[0] / size[0] / (right - left),
                knuckle[1] / size[1] / (bottom - top),
            )
        self._follow(x, y, seconds, hold=hold)

        click = False
        closed = pinch < _PINCH_CLOSED and not fist
        self._closed_frames = self._closed_frames + 1 if closed else 0
        # The fingers of a moving hand can look like a fist.
        opened = pinch >= _PINCH_OPEN and not fist
        self._open_frames = self._open_frames + 1 if opened else 0
        if pinch < _PINCH_OPEN:
            self._open_since = None
        elif self._open_since is None:
            self._open_since = now
        if self._pinched:
            if self._open_frames >= (_PINCH_FRAMES if self._pressed_at else 1) or (
                self._pressed_at is not None
                and self._open_since is not None
                and now - self._open_since >= _DROP_SECONDS
            ):
                self._pinched = self._dragging = False
                self._pressed_at = None
                self._hold_from = None  # the fingers still move apart
        elif self._closed_frames >= _PINCH_FRAMES:
            self._pinched = click = True
            self._pressed_at = now, x, y
        x, y = (min(max(value, 0.0), 1.0) for value in self._place)
        return Pointer(
            *(x, y),
            pinched=closed or self._pressed_at is not None,
            click=click,
            pressed=self._pressed_at is not None,
            dragging=self._dragging,
        )

    def _has_to_hold(self, pinch: float, x: float, y: float) -> bool:
        """Whether the fingers are about to touch or part, of a hand at *x*, *y*."""
        now = self._time
        # The last one before that time stays, as pictures can be missing.
        while len(self._pinches) > 1 and now - self._pinches[1][0] > _APPROACH_SECONDS:
            self._pinches.popleft()
        self._pinches.append((now, pinch))
        if not self._held:
            self._hold_from = None
            farthest = max(pinch for _, pinch in self._pinches)
            if pinch >= _PINCH_NEAR or farthest - pinch < _APPROACH:
                return False
        elif pinch >= _PINCH_FAR:
            return False
        if self._hold_from is None:
            self._hold_from = now, x, y
        since, from_x, from_y = self._hold_from
        way = math.hypot(x - from_x, (y - from_y) * _SCREEN_SHAPE)
        if self._pressed_at is None and (
            now - since > _HOLD_SECONDS or way > _HOLD_DISTANCE
        ):
            self._pinches.clear()  # only coming even nearer counts from now on
            return False
        return True

    def _follow(self, x: float, y: float, seconds: float, *, hold: bool) -> None:
        """Move the pointer for a hand at *x*, *y*, unless it has to *hold* still."""
        first = self._hand is None
        last_x, last_y = self._hand or (x, y)
        self._hand = x, y
        if hold and not first:
            # Back to where the hand pointed before the pinch.
            if not self._held and not self._dragging:
                begin = self._time - _PINCH_BEGINS_SECONDS
                earlier = [place for when, *place in self._places if when <= begin]
                self._place = tuple(earlier[-1]) if earlier else self._place
            self._held = True
            return
        if self._held:  # go on from there, without a jump
            self._offset = self._place[0] - x, self._place[1] - y
            self._held = False
        else:
            step = x - last_x, (y - last_y) * _SCREEN_SHAPE
            way = math.hypot(*step)
            share = min(max(way / seconds / _FULL_SPEED, _SLOWEST_SHARE), 1.0)
            keep = max(1 - _OFFSET_RECOVERY * way, 0.0) if share == 1.0 else 1.0
            across, down = self._offset[0] * keep, self._offset[1] * keep
            # Less and less behind the hand, so that the speed never jumps.
            behind = -(across * step[0] + down * _SCREEN_SHAPE * step[1])
            behind /= max(way, 1e-9) * _LARGEST_OFFSET
            lag = (1 - share) * min(max(1 - behind, 0.0), 1.0)
            self._offset = across - (x - last_x) * lag, down - (y - last_y) * lag
        self._offset = (
            _within_reach(x, self._offset[0]),
            _within_reach(y, self._offset[1]),
        )
        self._place = x + self._offset[0], y + self._offset[1]
        self._places.append((self._time, *self._place))


def _within_reach(hand: float, offset: float) -> float:
    """Return *offset* without what would put the pointer beyond the screen.

    Otherwise, the pointer would stay at the edge until the hand is back.
    """
    if offset > 0:
        return min(offset, max(1 - hand, 0.0))
    return max(offset, min(-hand, 0.0))


class _Cursor:
    """Move the mouse pointer smoothly between the pictures of the camera."""

    def __init__(self) -> None:
        self.lost()

    def lost(self) -> None:
        self._at: Optional[tuple[float, float]] = None
        self._target: Optional[tuple[int, int]] = None

    def aim(self, place: tuple[int, int], *, at_once: bool = False) -> None:
        # A resting hand leaves the real mouse alone.
        if at_once or self._target is None or math.dist(place, self._target) >= 2:
            self._target = place
            if at_once or self._at is None:
                self._at = place
                _move(*place)
            else:
                self.glide()

    def glide(self) -> None:
        """Go the next part of the way; to be called again and again."""
        if self._at == self._target or self._at is None or self._target is None:
            return
        x, y = (a + _GLIDE_SHARE * (b - a) for a, b in zip(self._at, self._target))
        self._at = (x, y) if math.dist((x, y), self._target) > 1 else self._target
        _move(round(self._at[0]), round(self._at[1]))


def _downloaded(file: Path, url: str, sha256: str) -> bytes:
    """Return the content of a model file, downloading it the first time."""
    import httpx

    if file.is_file():
        content = file.read_bytes()
        if hashlib.sha256(content).hexdigest() == sha256:
            return content
    response = httpx.get(url, timeout=60, follow_redirects=True)
    content = response.raise_for_status().content
    if hashlib.sha256(content).hexdigest() != sha256:
        raise RuntimeError(f"The downloaded {file.name} is not the expected file")
    file.parent.mkdir(parents=True, exist_ok=True)
    partial = file.with_suffix(".new")
    partial.write_bytes(content)
    partial.replace(file)
    return content


def _model() -> bytes:
    return _downloaded(_MODEL_FILE, _MODEL_URL, _MODEL_SHA256)


def sound_model() -> bytes:
    """Return the model that recognizes claps."""
    from openjarvis.speech import clap

    return _downloaded(clap.MODEL_FILE, clap.MODEL_URL, clap.MODEL_SHA256)


def _screen_size() -> tuple[int, int]:
    import win32api

    return win32api.GetSystemMetrics(0), win32api.GetSystemMetrics(1)


def _move(x: int, y: int) -> None:
    global _refused
    import win32api
    import win32gui

    try:
        win32api.SetCursorPos((x, y))
        moved = win32api.GetCursorPos() == (x, y)
    except win32api.error:  # for example while Windows asks for permission
        moved = False
    _refused = 0 if moved else _refused + 1
    if _refused == _REFUSED_MOVES:
        window = win32gui.GetForegroundWindow()
        name = win32gui.GetClassName(window) if window else "none"
        print(f"Windows does not move the pointer; window: {name}", flush=True)


def _classes_at(x: int, y: int) -> tuple[str, str]:
    """Return the window classes at a point: of the control and of its window."""
    import win32gui

    try:
        window = win32gui.WindowFromPoint((x, y))
        root = win32gui.GetAncestor(window, _GA_ROOT)
        return win32gui.GetClassName(window), win32gui.GetClassName(root)
    except win32gui.error:  # it has just closed
        return "", ""


def _tell(action: str, where: str = "") -> None:
    """Log what the hand did, for `jarvis listen watch`."""
    print(ACTION, action, where, flush=True)


def _process_at(x: int, y: int) -> int:
    import win32gui
    import win32process

    try:
        window = win32gui.WindowFromPoint((x, y))
        return win32process.GetWindowThreadProcessId(window)[1]
    except win32gui.error:
        return 0


def _program(process: int) -> str:
    """Return a program's name. Not the window's title, which can be private."""
    import psutil

    try:
        return psutil.Process(process).name().removesuffix(".exe") if process else ""
    except (psutil.Error, OSError):  # the click counts, not its name
        return ""


class _Button:
    """The left mouse button, held down as long as the fingers touch."""

    def __init__(self) -> None:
        self.down = False

    def press(self, x: int, y: int) -> None:
        import win32api

        self.down, self._at, self._since = True, (x, y), time.monotonic()
        self._dragged = False
        control, window = _classes_at(x, y)
        # There a single click only selects.
        self._opens_twice = window in _DESKTOP_CLASSES or (
            window == "CabinetWClass" and control == "DirectUIHWND"
        )
        # Windows would wait for the button to go up before the hand is looked at
        # again, so the camera's own window is moved without it.
        self._own = _own_window_at(x, y)
        if self._own is None:
            win32api.mouse_event(_MOUSEEVENTF_LEFTDOWN, 0, 0)
        self._on_desktop = window in _DESKTOP_CLASSES
        self._process = _process_at(x, y)  # a click may close the window

    def drag(self, x: int, y: int) -> None:
        self._dragged = True
        if self.down and self._own is not None:
            import win32gui

            window, left, top = self._own
            place = left + x - self._at[0], top + y - self._at[1]
            win32gui.SetWindowPos(
                window, 0, *place, 0, 0, _SWP_NOSIZE_NOZORDER_NOACTIVATE
            )

    def release(self, *, lost: bool = False) -> None:
        """Let go, because the fingers opened or the hand is *lost*."""
        if not self.down:
            return
        import win32api

        self.down = False
        clicks = 0
        click = not (self._dragged or lost)
        if self._own is None:
            win32api.mouse_event(_MOUSEEVENTF_LEFTUP, 0, 0)
            if self._opens_twice and click:
                # After a long pinch, its click is too old to be the first of two.
                quick = time.monotonic() - self._since < _DOUBLE_CLICK_SECONDS
                clicks = 1 if quick else 2
        elif click:
            clicks = 1
        for _ in range(clicks):
            win32api.mouse_event(_MOUSEEVENTF_LEFTDOWN, 0, 0)
            win32api.mouse_event(_MOUSEEVENTF_LEFTUP, 0, 0)
        if self._own is not None:
            where = _CAMERA_WINDOW
        else:
            where = _DESKTOP if self._on_desktop else _program(self._process)
        if self._dragged:
            _tell("drag", where)
        elif click:
            twice = self._own is None and self._opens_twice
            _tell("double-click" if twice else "click", where)


def _own_window_at(x: int, y: int) -> Optional[tuple[int, int, int]]:
    """Return the window at a point and its place, if this process made it."""
    import win32gui
    import win32process

    try:
        root = win32gui.GetAncestor(win32gui.WindowFromPoint((x, y)), _GA_ROOT)
        if win32process.GetWindowThreadProcessId(root)[1] != os.getpid():
            return None
        left, top, _, _ = win32gui.GetWindowRect(root)
    except win32gui.error:
        return None
    return root, left, top


def _set_size(camera: Any, size: tuple[int, int]) -> None:
    import cv2

    camera.set(cv2.CAP_PROP_FRAME_WIDTH, size[0])
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, size[1])


def _open_camera() -> Any:
    import cv2

    # DirectShow opens at once; the default can take half a minute on Windows.
    for backend in (cv2.CAP_DSHOW, cv2.CAP_ANY):
        camera = cv2.VideoCapture(0, backend)
        if camera.isOpened():
            # Most cameras send large pictures quickly only when compressed.
            camera.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter.fourcc(*"MJPG"))
            _set_size(camera, _CAMERA_SIZE)
            return camera
        camera.release()
    raise RuntimeError("카메라를 열 수 없어요. 다른 앱이 쓰고 있거나 꺼져 있어요.")


class _Camera:
    """The camera, read in a thread, so that only the newest picture is used."""

    def __init__(self) -> None:
        self._news = threading.Condition()
        self._picture: Any = None
        self._time = 0.0
        self._error: Optional[Exception] = None
        self._closing = False
        self._thread = threading.Thread(target=self._read, daemon=True)
        self._thread.start()

    def _read(self) -> None:
        camera = None
        try:
            camera = _open_camera()
            pictures, last = 0, time.monotonic()
            while not self._closing:
                good, picture = camera.read()
                now = time.monotonic()
                if not good:
                    if now - last > _NO_PICTURE_SECONDS:
                        raise RuntimeError("카메라에서 화면이 안 와요.")
                    time.sleep(0.05)
                    continue
                last = now
                with self._news:
                    self._picture, self._time = picture, now
                    self._news.notify()
                pictures += 1
                if pictures == 1:
                    first = now
                elif pictures == _SPEED_PICTURES:
                    if (now - first) / (pictures - 1) > _SLOW_SECONDS:
                        logger.warning("Slow camera; using smaller pictures")
                        _set_size(camera, _FAST_CAMERA_SIZE)
        except Exception as exc:
            with self._news:
                self._error = exc
                self._news.notify()
        finally:
            if camera is not None:
                camera.release()

    def _has_news(self) -> bool:
        return self._picture is not None or self._error is not None

    def picture(self, seconds: float) -> Optional[tuple[Any, float]]:
        """Return a new picture and its time, or None if none comes in *seconds*."""
        with self._news:
            self._news.wait_for(
                lambda: self._picture is not None or self._error, seconds
            )
            if self._picture is None:
                if self._error is not None:
                    raise self._error
                return None
            picture, self._picture = self._picture, None
            return picture, self._time

    def close(self) -> None:
        self._closing = True
        self._thread.join(timeout=5)


def draw_hand(
    picture: Any,
    points: Sequence[tuple[float, float]],
    pinched: bool,
    depths: Optional[Sequence[float]] = None,
    *,
    clicked: bool = False,
) -> None:
    """Draw the surface, bones, and points of a hand onto *picture*.

    With *depths* (smaller is nearer to the camera), near points are larger. A ring
    marks the tip of the index finger, which moves the pointer, and is filled for
    a click.
    """
    import cv2
    import numpy as np

    places = [(round(x), round(y)) for x, y in points]
    palm = max(math.dist(points[_WRIST], points[_INDEX_KNUCKLE]), 1.0)
    scale = max(palm / 100, 0.5)

    surface = picture.copy()
    cv2.fillPoly(surface, [np.array([places[n] for n in _PALM])], _PALM_COLOR)
    for finger, color in _FINGERS:
        for a, b in zip(finger, finger[1:]):
            cv2.line(surface, places[a], places[b], color, max(round(22 * scale), 3))
    cv2.addWeighted(surface, 0.35, picture, 0.65, 0, dst=picture)

    line = max(round(3 * scale), 1)
    for a, b in zip(_PALM, (*_PALM[1:], _PALM[0])):
        cv2.line(picture, places[a], places[b], _PALM_COLOR, line, cv2.LINE_AA)
    far, near = (max(depths), min(depths)) if depths else (0.0, 0.0)
    for finger, color in _FINGERS:
        for a, b in zip(finger, finger[1:]):
            cv2.line(picture, places[a], places[b], color, line, cv2.LINE_AA)
    colors = {n: color for finger, color in _FINGERS for n in finger}
    for number, place in enumerate(places):
        size = 5.0
        if depths and far > near:
            size = 3 + 5 * (far - depths[number]) / (far - near)
        color = colors.get(number, _PALM_COLOR)
        if number in (_THUMB_TIP, _INDEX_TIP):
            size += 3
            color = (0, 200, 0) if pinched else color
        size = max(round(size * scale), 2)
        cv2.circle(picture, place, size + 1, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(picture, place, size, color, -1, cv2.LINE_AA)
    ring, color = max(round(26 * scale), 8), (0, 200, 0) if pinched else (0, 200, 255)
    cv2.circle(
        picture, places[_INDEX_TIP], ring, color, -1 if clicked else line, cv2.LINE_AA
    )


def leading_hand(
    wrists: Sequence[tuple[float, float]], last: Optional[tuple[float, float]]
) -> int:
    """Choose the hand that moves the pointer: the one that did it before."""
    if last is None:
        return 0
    return min(range(len(wrists)), key=lambda n: math.dist(wrists[n], last))


class _View:
    """The camera window: small in a corner, or as large as the screen."""

    def __init__(self, screen: tuple[int, int]) -> None:
        import cv2

        self._screen = screen
        self.full = False
        cv2.namedWindow(_WINDOW, cv2.WINDOW_NORMAL)
        self._small()

    def _small(self) -> None:
        import cv2

        self._size = _WINDOW_SIZE
        cv2.resizeWindow(_WINDOW, *_WINDOW_SIZE)
        # Bottom left: icons and the character are usually elsewhere.
        cv2.moveWindow(_WINDOW, *self._corner())
        cv2.setWindowProperty(_WINDOW, cv2.WND_PROP_TOPMOST, 1)

    def _corner(self) -> tuple[int, int]:
        top = self._screen[1] - _WINDOW_SIZE[1] - _TASKBAR - _WINDOW_MARGIN
        return _WINDOW_MARGIN, max(top, 0)

    def toggle(self, picture: Any) -> None:
        """Grow to the whole screen, or shrink back into the corner."""
        import cv2

        self.full = not self.full
        if not self.full:
            cv2.setWindowProperty(_WINDOW, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_NORMAL)
            self._small()
            return
        left, top = self._corner()
        for step in range(1, _GROW_STEPS + 1):
            share = 1 - (1 - step / _GROW_STEPS) ** 3  # fast first, then gentle
            self._size = tuple(
                round(small + (large - small) * share)
                for small, large in zip(_WINDOW_SIZE, self._screen)
            )
            cv2.moveWindow(_WINDOW, round(left * (1 - share)), round(top * (1 - share)))
            cv2.resizeWindow(_WINDOW, *self._size)
            self.show(picture)
            cv2.waitKey(_GROW_STEP_MS)
        cv2.setWindowProperty(_WINDOW, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
        cv2.setWindowProperty(_WINDOW, cv2.WND_PROP_TOPMOST, 1)

    def show(self, picture: Any) -> None:
        """Show *picture* as large as fits, without distorting it."""
        import cv2
        import numpy as np

        width, height = self._size
        share = min(width / picture.shape[1], height / picture.shape[0])
        size = (
            max(round(picture.shape[1] * share), 1),
            max(round(picture.shape[0] * share), 1),
        )
        method = cv2.INTER_AREA if share < 1 else cv2.INTER_LINEAR
        fitted = cv2.resize(picture, size, interpolation=method)
        if size != (width, height):
            left, top = (width - size[0]) // 2, (height - size[1]) // 2
            framed = np.zeros((height, width, 3), "uint8")
            framed[top : top + size[1], left : left + size[0]] = fitted
            fitted = framed
        cv2.imshow(_WINDOW, fitted)


def _speed(times: Sequence[tuple[float, float]], size: tuple[int, int]) -> str:
    """Describe how fast the hand is followed, for the log."""
    between = sorted(b[0] - a[0] for a, b in zip(times, times[1:]))
    used = sorted(delay for _, delay in times)
    return (
        f"Hand: {size[0]}x{size[1]}, a picture every "
        f"{1000 * between[len(between) // 2]:.0f} ms, used after "
        f"{1000 * used[len(used) // 2]:.0f} ms"
    )


def _starting_picture() -> Any:
    """Return what the window shows until the camera sends pictures."""
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont

    width, height = _CAMERA_SIZE
    image = Image.new("RGB", _CAMERA_SIZE, (40, 40, 40))
    text = _STARTING
    try:
        font = ImageFont.truetype(_STARTING_FONT, 72)
    except OSError:  # not Windows
        font, text = ImageFont.load_default(72), "Starting..."
    ImageDraw.Draw(image).text(
        (width / 2, height / 2), text, font=font, fill="white", anchor="mm"
    )
    return np.array(image)


class HandCamera:
    """Everything that takes long to load, ready for turning the camera on."""

    def __init__(self) -> None:
        import cv2  # noqa: F401
        import mediapipe  # noqa: F401

        self._model = _model()
        self._trackers: dict[int, Any] = {}
        self._started = time.monotonic()
        self._stamp = -1
        self._starting = _starting_picture()
        self._tracker(1)

    def _tracker(self, number: int) -> Any:
        """Return what finds up to *number* hands."""
        from mediapipe.tasks.python import BaseOptions, vision

        if number not in self._trackers:
            options = vision.HandLandmarkerOptions(
                base_options=BaseOptions(model_asset_buffer=self._model),
                running_mode=vision.RunningMode.VIDEO,
                num_hands=number,
                min_hand_detection_confidence=0.6,
                min_tracking_confidence=0.6,
            )
            self._trackers[number] = vision.HandLandmarker.create_from_options(options)
        return self._trackers[number]

    def _find_hands(self, picture: Any, now: float, number: int) -> Any:
        import cv2
        import mediapipe

        image = mediapipe.Image(
            image_format=mediapipe.ImageFormat.SRGB,
            data=cv2.cvtColor(picture, cv2.COLOR_BGR2RGB),
        )
        self._stamp = max(self._stamp + 1, int((now - self._started) * 1000))
        found = self._tracker(number).detect_for_video(image, self._stamp)
        return found.hand_landmarks

    def follow(
        self,
        *,
        full: bool = False,
        clapped: Callable[[], bool] = lambda: False,
        ended: Callable[[], bool] = lambda: False,
    ) -> None:
        """Turn the camera on and follow the hand.

        It returns when the window is closed, no hand is seen for a while, or
        *ended* says so. A clap switches between a small window and the whole
        screen; *full* starts with the latter.
        """
        import cv2

        from openjarvis.speech import character_window

        width, height = _screen_size()
        mouse, cursor, button = HandMouse(), _Cursor(), _Button()
        wrist = size = None
        times: list[tuple[float, float]] = []  # of each picture, and until it is used
        clicked = -_CLICK_SECONDS
        camera = _Camera()
        try:
            view = _View((width, height))
            view.show(self._starting)
            cv2.pollKey()
            if full:
                view.toggle(self._starting)
            character_window.bring_to_front()  # the camera window may cover it
            _tell("full" if full else "on")
            last_hand = None
            while not ended():
                news = camera.picture(_GLIDE_SECONDS)
                if news is None:
                    cursor.glide()
                    if size is None and self._closed():
                        return
                    continue
                picture, now = news
                if last_hand is None:
                    last_hand = now
                picture = cv2.flip(picture, 1)
                size = picture.shape[1], picture.shape[0]
                # Looking for a second hand takes longer than following the first.
                found = self._find_hands(picture, now, 2 if view.full else 1)
                hands = [
                    [(p.x * size[0], p.y * size[1]) for p in hand] for hand in found
                ]
                if hands:
                    last_hand = now
                    leader = leading_hand([hand[_WRIST] for hand in hands], wrist)
                    wrist = hands[leader][_WRIST]
                    pointer = mouse.update(hands[leader], now, size)
                    # Nothing can be clicked under the full window.
                    if not view.full:
                        place = (
                            round(pointer.x * (width - 1)),
                            round(pointer.y * (height - 1)),
                        )
                        ends = button.down and not pointer.pressed
                        cursor.aim(place, at_once=pointer.click or ends)
                        if pointer.click:
                            clicked = now
                            button.press(*place)
                        elif pointer.dragging:
                            button.drag(*place)
                        elif ends:
                            button.release()
                    for number, hand in enumerate(hands):
                        draw_hand(
                            picture,
                            hand,
                            number == leader and pointer.pinched,
                            [p.z for p in found[number]],
                            clicked=number == leader
                            and (button.down or now - clicked < _CLICK_SECONDS),
                        )
                    times.append((now, time.monotonic() - now))
                    if len(times) == _REPORT_PICTURES:
                        print(_speed(times, size), flush=True)
                elif now - last_hand > _MISSED_SECONDS:
                    mouse.lost()
                    cursor.lost()
                    button.release(lost=True)
                    wrist = None
                    if now - last_hand > _NO_HAND_SECONDS:
                        return
                view.show(picture)
                if clapped():
                    mouse.lost()
                    cursor.lost()
                    button.release(lost=True)
                    view.toggle(picture)
                    _tell("full" if view.full else "small")
                    character_window.bring_to_front()
                if self._closed():
                    return
        finally:
            button.release(lost=True)
            camera.close()
            cv2.destroyAllWindows()
            cv2.pollKey()
            _tell("off")

    @staticmethod
    def _closed() -> bool:
        """Whether Esc was pressed or the window closed."""
        import cv2

        # Unlike waitKey, this does not wait, which takes up to 16 ms on Windows.
        if cv2.pollKey() & 0xFF == _ESC:
            return True
        return cv2.getWindowProperty(_WINDOW, cv2.WND_PROP_VISIBLE) < 1


def run() -> None:
    """Turn the camera on now, with a microphone of its own to hear claps."""
    from openjarvis.speech import clap

    hand_camera = HandCamera()
    claps = clap.listen(sound_model)
    try:
        hand_camera.follow(clapped=claps.clapped if claps else lambda: False)
    finally:
        if claps:
            claps.close()


class _Requests:
    """What the voice assistant sends: clicks on the character, and its microphone.

    It has two claps turn the camera on, and one clap change the size of the window.
    """

    def __init__(
        self,
        pipe: IO[bytes],
        classify: Optional[Callable[[Any], Mapping[str, float]]],
    ) -> None:
        self._pipe, self._classify = pipe, classify
        self._camera_on = threading.Event()
        self._clapped, self._toggled = threading.Event(), threading.Event()
        self._wanted: queue.Queue[Optional[bool]] = queue.Queue()
        threading.Thread(target=self._read, daemon=True).start()

    def wait(self) -> Optional[bool]:
        """Wait until the camera is wanted; return whether in full, None at the end."""
        self._camera_on.clear()
        full = self._wanted.get()
        while full is not None and not self._wanted.empty():  # impatient clicks
            full = self._wanted.get()
        self._clapped.clear()
        self._toggled.clear()
        self._camera_on.set()
        return full

    def clapped(self) -> bool:
        return self._clapped.is_set() and not self._clapped.clear()

    def ended(self) -> bool:
        return self._toggled.is_set()

    def _read(self) -> None:
        try:
            self._handle_messages()
        except Exception:
            logger.exception("Lost the voice assistant")
        self._toggled.set()
        self._wanted.put(None)

    def _handle_messages(self) -> None:
        from openjarvis.speech import clap

        detector, for_camera_on = None, None
        while len(header := self._pipe.read(_MESSAGE.size)) == _MESSAGE.size:
            kind, length = _MESSAGE.unpack(header)
            content = self._pipe.read(length)
            camera_on = self._camera_on.is_set()
            if kind == TOGGLE:
                if camera_on:
                    self._toggled.set()
                else:
                    self._wanted.put(False)
            elif kind == SOUND and self._classify is not None:
                if detector is None or for_camera_on != camera_on:
                    detector = clap.ClapDetector(self._classify, twice=not camera_on)
                    for_camera_on = camera_on
                if not detector.feed_pcm(content):
                    continue
                if camera_on:
                    self._clapped.set()
                elif not clap.hands_are_busy():
                    print("Two claps: opening the camera.", flush=True)  # for the log
                    self._wanted.put(True)


def message(kind: bytes, content: bytes = b"") -> bytes:
    """Return what to send to the process that :func:`command` starts."""
    return _MESSAGE.pack(kind, len(content)) + content


def _explain(exc: Exception) -> None:
    """Show why there is no camera; started from the desktop, there is no terminal."""
    reason = str(exc)
    if isinstance(exc, ImportError):
        reason = f"손 인식 프로그램이 설치되지 않았어요. ({exc})"
    if sys.platform == "win32":
        import ctypes

        ctypes.windll.user32.MessageBoxW(
            None, reason, "computer", _MB_ICONWARNING_TOPMOST
        )


def serve(pipe: IO[bytes]) -> None:
    """Get ready, then turn the camera on whenever it is asked for in *pipe*."""
    from openjarvis.speech import clap

    hand_camera: Optional[HandCamera] = None
    classify = None
    try:
        hand_camera = HandCamera()
        classify = clap.classifier(sound_model)
    except Exception:
        # Nobody asked for the camera yet, so do not disturb.
        logger.warning("Not everything is ready", exc_info=True)
    print("Ready.", flush=True)
    requests = _Requests(pipe, classify)
    while (full := requests.wait()) is not None:
        try:
            hand_camera = hand_camera or HandCamera()
            hand_camera.follow(
                full=full, clapped=requests.clapped, ended=requests.ended
            )
        except Exception as exc:
            logger.exception("Hand tracking ended")
            _explain(exc)


def command() -> list[str]:
    """Return the command that runs :func:`serve` in a process of its own."""
    return [sys.executable, "-m", __name__]


def main() -> None:
    serve(sys.stdin.buffer)
    # MediaPipe prints errors when it is taken down with the interpreter.
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()


__all__ = [
    "ACTION",
    "SOUND",
    "TOGGLE",
    "HandCamera",
    "HandMouse",
    "Pointer",
    "command",
    "draw_hand",
    "leading_hand",
    "message",
    "run",
    "serve",
    "sound_model",
]
