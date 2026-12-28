"""Move the mouse pointer with a hand in front of the camera (Windows).

A window shows the camera while it is on. Pictures are looked at on this computer
only: none is saved or sent. Run as a module, so that a crash in the camera driver
cannot end the voice assistant.
"""

from __future__ import annotations

import argparse
import hashlib
import logging
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Sequence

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
_PINCH_NEAR = 0.5  # the pointer holds still, since pinching moves the fingertip
_PINCH_CLOSED = 0.25
_PINCH_OPEN = 0.4
_PINCH_FRAMES = 2  # one alone may be a misreading
# Length of the index finger, relative to the same: photos of fists gave 0.16 to
# 0.25, and of pinches 0.62 to 0.78.
_FOLDED = 0.4

_CAMERA_SIZE = (1280, 720)
_FAST_CAMERA_SIZE = (640, 480)  # for cameras that are slow at the size above
_SPEED_PICTURES = 30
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

_GA_ROOT = 2
_MOUSEEVENTF_LEFTDOWN, _MOUSEEVENTF_LEFTUP = 0x0002, 0x0004
_MB_ICONWARNING_TOPMOST = 0x30 | 0x40000
DESKTOP_CLASSES = ("Progman", "WorkerW")


class _Smooth:
    """One Euro filter: steady while the hand rests, quick while it moves."""

    def __init__(self, cutoff: float = 1.2, speed_weight: float = 6.0) -> None:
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
    click: bool = False


class HandMouse:
    """Turn the points of a hand into pointer movement and clicks."""

    def __init__(self) -> None:
        self.lost()

    def lost(self) -> None:
        """Start over, because no hand is in view."""
        self._smooth = _Smooth(), _Smooth()
        self._place: Optional[tuple[float, float]] = None
        self._time = 0.0
        self._closed_frames = 0
        # A hand that comes into view with closed fingers must not click.
        self._pinched = True

    def update(
        self,
        points: Sequence[tuple[float, float]],
        now: float,
        size: tuple[int, int],
    ) -> Pointer:
        """Take 21 *points* in pixels of a mirrored camera picture of *size*."""

        def distance(a: int, b: int) -> float:
            return math.dist(points[a], points[b])

        palm = max(distance(_WRIST, _INDEX_KNUCKLE), 1.0)
        pinch = distance(_THUMB_TIP, _INDEX_TIP) / palm
        # In a fist the thumb is near the index finger, too.
        fist = distance(_INDEX_KNUCKLE, _INDEX_TIP) / palm < _FOLDED
        if self._place is None or (pinch > _PINCH_NEAR and not fist):
            left, top, right, bottom = _REACH
            x, y = points[_INDEX_TIP]
            x = (x / size[0] - left) / (right - left)
            y = (y / size[1] - top) / (bottom - top)
            seconds = max(now - self._time, 0.001)
            self._place = (
                self._smooth[0](min(max(x, 0.0), 1.0), seconds),
                self._smooth[1](min(max(y, 0.0), 1.0), seconds),
            )
        self._time = now

        click = False
        closed = pinch < _PINCH_CLOSED and not fist
        self._closed_frames = self._closed_frames + 1 if closed else 0
        if self._pinched:
            self._pinched = pinch < _PINCH_OPEN or fist
        elif self._closed_frames >= _PINCH_FRAMES:
            self._pinched = click = True
        return Pointer(*self._place, pinched=closed, click=click)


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
    import win32api

    win32api.SetCursorPos((x, y))


def root_class_at(x: int, y: int) -> tuple[str, str]:
    """Return the window classes at a point: of the control and of its window."""
    import win32gui

    window = win32gui.WindowFromPoint((x, y))
    root = win32gui.GetAncestor(window, _GA_ROOT)
    return win32gui.GetClassName(window), win32gui.GetClassName(root)


def _click(x: int, y: int) -> None:
    """Click, or double-click where a single click only selects an icon."""
    import win32api

    control, window = root_class_at(x, y)
    icons = window in DESKTOP_CLASSES or (
        window == "CabinetWClass" and control == "DirectUIHWND"
    )
    for _ in range(2 if icons else 1):
        win32api.mouse_event(_MOUSEEVENTF_LEFTDOWN, 0, 0)
        win32api.mouse_event(_MOUSEEVENTF_LEFTUP, 0, 0)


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


def draw_hand(
    picture: Any,
    points: Sequence[tuple[float, float]],
    pinched: bool,
    depths: Optional[Sequence[float]] = None,
) -> None:
    """Draw the surface, bones, and points of a hand onto *picture*.

    With *depths* (smaller is nearer to the camera), near points are larger.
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


def run(parent: Optional[int] = None, *, full: bool = False) -> None:
    """Follow the hand until the window is closed or no hand is seen for a while.

    A clap switches between a small window and the whole screen; *full* starts with
    the latter. It also ends with the process *parent*, so the camera is never left on.
    """
    import cv2
    import mediapipe
    import psutil
    from mediapipe.tasks.python import BaseOptions, vision

    from openjarvis.speech import clap

    options = vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_buffer=_model()),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.6,
        min_tracking_confidence=0.6,
    )
    owner = psutil.Process(parent) if parent else None
    width, height = _screen_size()
    mouse = HandMouse()
    claps = None
    camera = _open_camera()
    try:
        claps = clap.listen(sound_model)
        with vision.HandLandmarker.create_from_options(options) as landmarker:
            view = _View((width, height))
            started = last_hand = last_picture = time.monotonic()
            last_stamp, shown, wrist = -1, None, None
            pictures = 0
            while owner is None or owner.is_running():
                good, picture = camera.read()
                now = time.monotonic()
                if not good:
                    if now - last_picture > _NO_PICTURE_SECONDS:
                        raise RuntimeError("카메라에서 화면이 안 와요.")
                    time.sleep(0.05)
                    continue
                pictures += 1
                if pictures == 1:
                    first_picture = now
                elif pictures == _SPEED_PICTURES:
                    if (now - first_picture) / (pictures - 1) > _SLOW_SECONDS:
                        logger.warning("Slow camera; using smaller pictures")
                        _set_size(camera, _FAST_CAMERA_SIZE)
                last_picture = now
                picture = cv2.flip(picture, 1)
                size = picture.shape[1], picture.shape[0]
                image = mediapipe.Image(
                    image_format=mediapipe.ImageFormat.SRGB,
                    data=cv2.cvtColor(picture, cv2.COLOR_BGR2RGB),
                )
                last_stamp = max(last_stamp + 1, int((now - started) * 1000))
                found = landmarker.detect_for_video(image, last_stamp).hand_landmarks
                hands = [
                    [(p.x * size[0], p.y * size[1]) for p in hand] for hand in found
                ]
                if hands:
                    last_hand = now
                    leader = leading_hand([hand[_WRIST] for hand in hands], wrist)
                    wrist = hands[leader][_WRIST]
                    pointer = mouse.update(hands[leader], now, size)
                    place = (
                        round(pointer.x * (width - 1)),
                        round(pointer.y * (height - 1)),
                    )
                    # Nothing can be clicked under the full window. A resting hand
                    # leaves the real mouse alone.
                    if not view.full:
                        moved = shown is None or math.dist(place, shown) >= 2
                        if moved or pointer.click:
                            _move(*place)
                            shown = place
                        if pointer.click:
                            _click(*place)
                    for number, hand in enumerate(hands):
                        draw_hand(
                            picture,
                            hand,
                            number == leader and pointer.pinched,
                            [p.z for p in found[number]],
                        )
                elif now - last_hand > _MISSED_SECONDS:
                    mouse.lost()
                    shown = wrist = None
                    if now - last_hand > _NO_HAND_SECONDS:
                        return
                view.show(picture)
                clapped = claps is not None and claps.clapped()
                if clapped or (full and pictures == 1):
                    view.toggle(picture)
                if cv2.waitKey(1) & 0xFF == _ESC:
                    return
                if cv2.getWindowProperty(_WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                    return
    finally:
        camera.release()
        if claps is not None:
            claps.close()
        cv2.destroyAllWindows()


def command(parent: int, *, full: bool = False) -> list[str]:
    """Return the command that runs this in a process of its own."""
    options = ["--parent", str(parent), *(["--full"] if full else [])]
    return [sys.executable, "-m", __name__, *options]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", type=int)
    parser.add_argument("--full", action="store_true")
    arguments = parser.parse_args()
    try:
        run(arguments.parent, full=arguments.full)
    except Exception as exc:
        logger.exception("Hand tracking ended")
        reason = str(exc)
        if isinstance(exc, ImportError):
            reason = f"손 인식 프로그램이 설치되지 않았어요. ({exc})"
        if sys.platform == "win32":
            import ctypes

            # Started from the desktop, there is no terminal to print to.
            ctypes.windll.user32.MessageBoxW(
                None, reason, "computer", _MB_ICONWARNING_TOPMOST
            )
        sys.exit(1)


if __name__ == "__main__":
    main()


__all__ = [
    "DESKTOP_CLASSES",
    "HandMouse",
    "Pointer",
    "command",
    "draw_hand",
    "leading_hand",
    "root_class_at",
    "run",
    "sound_model",
]
