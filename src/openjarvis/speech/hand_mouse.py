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
_BONES = (
    *((0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8)),
    *((5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15), (15, 16)),
    *((13, 17), (0, 17), (17, 18), (18, 19), (19, 20)),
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

_CAMERA_SIZE = (640, 480)
_WINDOW = "Hand (Esc: camera off)"
_WINDOW_SIZE = (320, 240)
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

    def update(self, points: Sequence[tuple[float, float]], now: float) -> Pointer:
        """Take 21 *points* in pixels of a mirrored camera picture."""

        def distance(a: int, b: int) -> float:
            return math.dist(points[a], points[b])

        palm = max(distance(_WRIST, _INDEX_KNUCKLE), 1.0)
        pinch = distance(_THUMB_TIP, _INDEX_TIP) / palm
        # In a fist the thumb is near the index finger, too.
        fist = distance(_INDEX_KNUCKLE, _INDEX_TIP) / palm < _FOLDED
        if self._place is None or (pinch > _PINCH_NEAR and not fist):
            left, top, right, bottom = _REACH
            x, y = points[_INDEX_TIP]
            x = (x / _CAMERA_SIZE[0] - left) / (right - left)
            y = (y / _CAMERA_SIZE[1] - top) / (bottom - top)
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


def _model() -> bytes:
    """Return the hand model, downloading it the first time."""
    import httpx

    if _MODEL_FILE.is_file():
        content = _MODEL_FILE.read_bytes()
        if hashlib.sha256(content).hexdigest() == _MODEL_SHA256:
            return content
    response = httpx.get(_MODEL_URL, timeout=60, follow_redirects=True)
    content = response.raise_for_status().content
    if hashlib.sha256(content).hexdigest() != _MODEL_SHA256:
        raise RuntimeError("The downloaded hand model is not the expected file")
    _MODEL_FILE.parent.mkdir(parents=True, exist_ok=True)
    partial = _MODEL_FILE.with_suffix(".new")
    partial.write_bytes(content)
    partial.replace(_MODEL_FILE)
    return content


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


def _open_camera() -> Any:
    import cv2

    # DirectShow opens at once; the default can take half a minute on Windows.
    for backend in (cv2.CAP_DSHOW, cv2.CAP_ANY):
        camera = cv2.VideoCapture(0, backend)
        if camera.isOpened():
            camera.set(cv2.CAP_PROP_FRAME_WIDTH, _CAMERA_SIZE[0])
            camera.set(cv2.CAP_PROP_FRAME_HEIGHT, _CAMERA_SIZE[1])
            return camera
        camera.release()
    raise RuntimeError("카메라를 열 수 없어요. 다른 앱이 쓰고 있거나 꺼져 있어요.")


def draw_hand(
    picture: Any, points: Sequence[tuple[float, float]], pinched: bool
) -> None:
    """Draw the points and bones of a hand onto *picture*."""
    import cv2

    places = [(round(x), round(y)) for x, y in points]
    for a, b in _BONES:
        cv2.line(picture, places[a], places[b], (255, 255, 255), 2, cv2.LINE_AA)
    for number, place in enumerate(places):
        tip = number in (_THUMB_TIP, _INDEX_TIP)
        color = (0, 200, 0) if tip and pinched else (0, 200, 255)
        cv2.circle(picture, place, 9 if tip else 5, color, -1, cv2.LINE_AA)


def run(parent: Optional[int] = None) -> None:
    """Follow the hand until the window is closed or no hand is seen for a while.

    It also ends with the process *parent*, so the camera is never left on.
    """
    import cv2
    import mediapipe
    import psutil
    from mediapipe.tasks.python import BaseOptions, vision

    options = vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_buffer=_model()),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=0.6,
        min_tracking_confidence=0.6,
    )
    owner = psutil.Process(parent) if parent else None
    width, height = _screen_size()
    mouse = HandMouse()
    camera = _open_camera()
    try:
        with vision.HandLandmarker.create_from_options(options) as landmarker:
            cv2.namedWindow(_WINDOW, cv2.WINDOW_AUTOSIZE)
            cv2.setWindowProperty(_WINDOW, cv2.WND_PROP_TOPMOST, 1)
            # Bottom left: icons and the character are usually elsewhere.
            top = height - _WINDOW_SIZE[1] - _TASKBAR - _WINDOW_MARGIN
            cv2.moveWindow(_WINDOW, _WINDOW_MARGIN, max(top, 0))
            started = last_hand = last_picture = time.monotonic()
            last_stamp, shown = -1, None
            while owner is None or owner.is_running():
                good, picture = camera.read()
                now = time.monotonic()
                if not good:
                    if now - last_picture > _NO_PICTURE_SECONDS:
                        raise RuntimeError("카메라에서 화면이 안 와요.")
                    time.sleep(0.05)
                    continue
                last_picture = now
                picture = cv2.flip(cv2.resize(picture, _CAMERA_SIZE), 1)
                image = mediapipe.Image(
                    image_format=mediapipe.ImageFormat.SRGB,
                    data=cv2.cvtColor(picture, cv2.COLOR_BGR2RGB),
                )
                last_stamp = max(last_stamp + 1, int((now - started) * 1000))
                hands = landmarker.detect_for_video(image, last_stamp).hand_landmarks
                if hands:
                    last_hand = now
                    points = [
                        (p.x * _CAMERA_SIZE[0], p.y * _CAMERA_SIZE[1]) for p in hands[0]
                    ]
                    pointer = mouse.update(points, now)
                    place = (
                        round(pointer.x * (width - 1)),
                        round(pointer.y * (height - 1)),
                    )
                    # A resting hand leaves the real mouse alone.
                    if shown is None or math.dist(place, shown) >= 2 or pointer.click:
                        _move(*place)
                        shown = place
                    if pointer.click:
                        _click(*place)
                    draw_hand(picture, points, pointer.pinched)
                elif now - last_hand > _MISSED_SECONDS:
                    mouse.lost()
                    shown = None
                    if now - last_hand > _NO_HAND_SECONDS:
                        return
                cv2.imshow(_WINDOW, cv2.resize(picture, _WINDOW_SIZE))
                if cv2.waitKey(1) & 0xFF == _ESC:
                    return
                if cv2.getWindowProperty(_WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                    return
    finally:
        camera.release()
        cv2.destroyAllWindows()


def command(parent: int) -> list[str]:
    """Return the command that runs this in a process of its own."""
    return [sys.executable, "-m", __name__, "--parent", str(parent)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", type=int)
    parent = parser.parse_args().parent
    try:
        run(parent)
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
    "root_class_at",
    "run",
]
