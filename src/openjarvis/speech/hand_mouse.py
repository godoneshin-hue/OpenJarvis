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
import threading
import time
from collections import deque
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
_PINCH_FAR = 0.6  # it moves again
_PINCH_BEGINS_SECONDS = 0.1  # before that, the fingertip already moves
_PINCH_CLOSED = 0.25
_PINCH_OPEN = 0.4
_PINCH_FRAMES = 2  # one alone may be a misreading
# Length of the index finger, relative to the same: photos of fists gave 0.16 to
# 0.25, and of pinches 0.62 to 0.78.
_FOLDED = 0.4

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

_GA_ROOT = 2
_MOUSEEVENTF_LEFTDOWN, _MOUSEEVENTF_LEFTUP = 0x0002, 0x0004
_MB_ICONWARNING_TOPMOST = 0x30 | 0x40000
DESKTOP_CLASSES = ("Progman", "WorkerW")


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
    click: bool = False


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
        left, top, right, bottom = _REACH
        x, y = points[_INDEX_TIP]
        seconds = max(now - self._time, 0.001)
        self._time = now
        self._follow(
            self._smooth[0]((x / size[0] - left) / (right - left), seconds),
            self._smooth[1]((y / size[1] - top) / (bottom - top), seconds),
            seconds,
            hold=fist or pinch < (_PINCH_FAR if self._held else _PINCH_NEAR),
        )

        click = False
        closed = pinch < _PINCH_CLOSED and not fist
        self._closed_frames = self._closed_frames + 1 if closed else 0
        if self._pinched:
            self._pinched = pinch < _PINCH_OPEN or fist
        elif self._closed_frames >= _PINCH_FRAMES:
            self._pinched = click = True
        x, y = (min(max(value, 0.0), 1.0) for value in self._place)
        return Pointer(x, y, pinched=closed, click=click)

    def _follow(self, x: float, y: float, seconds: float, *, hold: bool) -> None:
        """Move the pointer for a hand at *x*, *y*, unless it has to *hold* still."""
        first = self._hand is None
        last_x, last_y = self._hand or (x, y)
        self._hand = x, y
        if hold and not first:
            if not self._held:  # back to where the hand pointed before the pinch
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
        self._place = x + self._offset[0], y + self._offset[1]
        self._places.append((self._time, *self._place))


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


def _speed(times: Sequence[tuple[float, float]], size: tuple[int, int]) -> str:
    """Describe how fast the hand is followed, for the log."""
    between = sorted(b[0] - a[0] for a, b in zip(times, times[1:]))
    used = sorted(delay for _, delay in times)
    return (
        f"Hand: {size[0]}x{size[1]}, a picture every "
        f"{1000 * between[len(between) // 2]:.0f} ms, used after "
        f"{1000 * used[len(used) // 2]:.0f} ms"
    )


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

    model = _model()
    trackers: dict[int, Any] = {}

    def tracker(number: int) -> Any:
        """Return what finds up to *number* hands."""
        if number not in trackers:
            options = vision.HandLandmarkerOptions(
                base_options=BaseOptions(model_asset_buffer=model),
                running_mode=vision.RunningMode.VIDEO,
                num_hands=number,
                min_hand_detection_confidence=0.6,
                min_tracking_confidence=0.6,
            )
            trackers[number] = vision.HandLandmarker.create_from_options(options)
        return trackers[number]

    owner = psutil.Process(parent) if parent else None
    width, height = _screen_size()
    mouse, cursor = HandMouse(), _Cursor()
    claps = view = wrist = None
    camera = _Camera()
    try:
        claps = clap.listen(sound_model)
        tracker(1)  # get ready while the camera starts
        started = last_hand = time.monotonic()
        last_stamp = -1
        times: list[tuple[float, float]] = []  # of each picture, and until it is used
        while owner is None or owner.is_running():
            news = camera.picture(_GLIDE_SECONDS)
            if news is None:
                cursor.glide()
                continue
            picture, now = news
            if view is None:
                view = _View((width, height))
                last_hand = now
                grow = full
            picture = cv2.flip(picture, 1)
            size = picture.shape[1], picture.shape[0]
            image = mediapipe.Image(
                image_format=mediapipe.ImageFormat.SRGB,
                data=cv2.cvtColor(picture, cv2.COLOR_BGR2RGB),
            )
            last_stamp = max(last_stamp + 1, int((now - started) * 1000))
            # Looking for a second hand takes longer than following the first.
            finder = tracker(2 if view.full else 1)
            found = finder.detect_for_video(image, last_stamp).hand_landmarks
            hands = [[(p.x * size[0], p.y * size[1]) for p in hand] for hand in found]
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
                    cursor.aim(place, at_once=pointer.click)
                    if pointer.click:
                        _click(*place)
                for number, hand in enumerate(hands):
                    draw_hand(
                        picture,
                        hand,
                        number == leader and pointer.pinched,
                        [p.z for p in found[number]],
                    )
                times.append((now, time.monotonic() - now))
                if len(times) == _REPORT_PICTURES:
                    print(_speed(times, size), flush=True)
            elif now - last_hand > _MISSED_SECONDS:
                mouse.lost()
                cursor.lost()
                wrist = None
                if now - last_hand > _NO_HAND_SECONDS:
                    return
            view.show(picture)
            if (claps is not None and claps.clapped()) or grow:
                grow = False
                cursor.lost()
                view.toggle(picture)
            # Unlike waitKey, this does not wait, which takes up to 16 ms on Windows.
            if cv2.pollKey() & 0xFF == _ESC:
                return
            if cv2.getWindowProperty(_WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                return
    finally:
        camera.close()
        if claps is not None:
            claps.close()
        for tracker in trackers.values():
            tracker.close()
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
