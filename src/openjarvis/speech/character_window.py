"""A small window without a frame that shows a cutout picture (Windows).

It stays above other windows, and gets above those that do the same when its picture
changes. It can be dragged to another place, which it keeps, and
tells when it is clicked. It can say something in a speech bubble.
"""

from __future__ import annotations

import ctypes
import json
import logging
import queue
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable, Optional

logger = logging.getLogger(__name__)

# At 100 % scaling. A desktop icon with its name is about this tall.
_HEIGHT = 100
_MARGIN = 24
_DRAG_DISTANCE = 6  # less is a click with an unsteady hand

_WM_DESTROY, _WM_CLOSE, _WM_MOUSEMOVE = 0x0002, 0x0010, 0x0200
_WM_LBUTTONDOWN, _WM_LBUTTONUP = 0x0201, 0x0202
_MK_LBUTTON = 0x0001
_WM_CHANGED, _WM_GREET, _WM_HUSH = 0x8001, 0x8002, 0x8003
_WS_POPUP = 0x80000000
# Layered, no button in the taskbar, topmost, does not take the keyboard.
_EX_STYLE = 0x00080000 | 0x00000080 | 0x00000008 | 0x08000000
_SW_HIDE, _SW_SHOWNOACTIVATE = 0, 4
_SWP_NOSIZE, _SWP_NOMOVE = 0x0001, 0x0002
_SWP_NOZORDER, _SWP_NOACTIVATE = 0x0004, 0x0010
_HWND_TOPMOST = -1
_CLASS_NAME = "OpenJarvisCharacter"
_ULW_ALPHA = 2
_AC_SRC_ALPHA = 1
_IDC_HAND = 32649
_SPI_GETWORKAREA = 0x0030
_PER_MONITOR_AWARE_V2 = -4
_MONITOR_DEFAULTTONULL, _MONITOR_DEFAULTTONEAREST = 0, 2
# How high it hops when it greets, at 100 % scaling.
_HOPS = tuple(round(4 * high * (1 - high / 10)) for high in range(1, 10)) + (0,)
_GREETING_SECONDS = 7
_FONTS = ("malgun.ttf", "YuGothM.ttc", "meiryo.ttc", "segoeui.ttf")


class _Point(ctypes.Structure):
    _fields_ = [("x", ctypes.c_long), ("y", ctypes.c_long)]


class _Rect(ctypes.Structure):
    _fields_ = [(name, ctypes.c_long) for name in ("left", "top", "right", "bottom")]


class _Blend(ctypes.Structure):
    _fields_ = [
        (name, ctypes.c_ubyte) for name in ("operation", "flags", "alpha", "format")
    ]


class _BitmapHeader(ctypes.Structure):
    _fields_ = [
        ("size", ctypes.c_uint32),
        ("width", ctypes.c_long),
        ("height", ctypes.c_long),
        ("planes", ctypes.c_uint16),
        ("bits", ctypes.c_uint16),
        ("compression", ctypes.c_uint32),
        ("image_size", ctypes.c_uint32),
        ("x_density", ctypes.c_long),
        ("y_density", ctypes.c_long),
        ("colors", ctypes.c_uint32),
        ("important_colors", ctypes.c_uint32),
    ]


def _scaled(picture: Path, height: int) -> Any:
    from PIL import Image

    with Image.open(picture) as image:
        cutout = image.convert("RGBA")
    width = max(round(cutout.width * height / cutout.height), 1)
    return cutout.resize((width, height), Image.Resampling.LANCZOS)


def _pixels(image: Any) -> bytes:
    """Return the pixels in the format Windows wants."""
    from PIL import Image, ImageChops

    red, green, blue, alpha = image.split()
    colors = [ImageChops.multiply(color, alpha) for color in (blue, green, red)]
    return Image.merge("RGBA", (*colors, alpha)).tobytes()


def _bubble(text: str, scaling: float) -> Any:
    """Draw a speech bubble without its tip."""
    from PIL import Image, ImageDraw, ImageFont

    size = round(15 * scaling)
    for name in _FONTS:
        try:
            font = ImageFont.truetype(name, size)
            break
        except OSError:
            continue
    else:
        font = ImageFont.load_default(size)
    left, top, right, bottom = font.getbbox(text)
    padding, line = round(12 * scaling), max(round(1.5 * scaling), 1)
    width, height = right - left + 2 * padding, bottom - top + 2 * padding
    image = Image.new("RGBA", (width, height))
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle(
        (0, 0, width - 1, height - 1),
        radius=round(12 * scaling),
        fill="white",
        outline="#333333",
        width=line,
    )
    draw.text((padding - left, padding - top), text, font=font, fill="#111111")
    return image


def _speaking(
    cutout: Any, text: str, scaling: float, room: tuple[int, int]
) -> tuple[Any, int, int]:
    """Put a bubble above *cutout*.

    *room* is how much space there is to the left and right of its middle. Returns
    the picture, where the middle of the cutout is in it, and the bubble's height.
    """
    from PIL import Image, ImageDraw

    bubble = _bubble(text, scaling)
    tip = round(9 * scaling)
    width = max(bubble.width, cutout.width)
    middle = min(max(width // 2, width - room[1]), max(room[0], cutout.width // 2))
    middle = min(max(middle, cutout.width // 2), width - cutout.width // 2)
    image = Image.new("RGBA", (width, bubble.height + tip + cutout.height))
    image.paste(bubble, ((width - bubble.width) // 2, 0))
    line = max(round(1.5 * scaling), 1)
    foot = bubble.height - line
    edge = [(middle - tip, foot), (middle, foot + tip), (middle + tip, foot)]
    draw = ImageDraw.Draw(image)
    draw.polygon(edge, fill="white")
    draw.line(edge, fill="#333333", width=line)
    image.paste(cutout, (middle - cutout.width // 2, bubble.height + tip))
    return image, middle, bubble.height


class _User32:
    """The functions used here, with their types: handles do not fit into an int."""

    def __init__(self) -> None:
        handle, number = ctypes.c_void_p, ctypes.c_int
        user32 = ctypes.WinDLL("user32", use_last_error=True)
        gdi32 = ctypes.WinDLL("gdi32", use_last_error=True)
        for library, name, result, arguments in (
            (user32, "GetDC", handle, [handle]),
            (user32, "ReleaseDC", number, [handle, handle]),
            (user32, "GetCursorPos", number, [ctypes.POINTER(_Point)]),
            (user32, "MonitorFromPoint", handle, [_Point, ctypes.c_uint]),
            (user32, "SetCapture", handle, [handle]),
            (user32, "ReleaseCapture", number, []),
            (user32, "GetDpiForSystem", ctypes.c_uint, []),
            (user32, "SetThreadDpiAwarenessContext", handle, [handle]),
            (user32, "SetWindowPos", number, [handle, handle, *[number] * 4, number]),
            (
                user32,
                "SystemParametersInfoW",
                number,
                [ctypes.c_uint, ctypes.c_uint, handle, ctypes.c_uint],
            ),
            (
                user32,
                "UpdateLayeredWindow",
                number,
                [
                    *(handle, handle, ctypes.POINTER(_Point), ctypes.POINTER(_Point)),
                    *(handle, ctypes.POINTER(_Point), ctypes.c_uint32),
                    *(ctypes.POINTER(_Blend), ctypes.c_uint32),
                ],
            ),
            (gdi32, "CreateCompatibleDC", handle, [handle]),
            (gdi32, "DeleteDC", number, [handle]),
            (gdi32, "SelectObject", handle, [handle, handle]),
            (gdi32, "DeleteObject", number, [handle]),
            (
                gdi32,
                "CreateDIBSection",
                handle,
                [
                    *(handle, ctypes.POINTER(_BitmapHeader), ctypes.c_uint),
                    *(ctypes.POINTER(handle), handle, ctypes.c_uint32),
                ],
            ),
        ):
            function = getattr(library, name)
            function.restype, function.argtypes = result, arguments
            setattr(self, name, function)


class CharacterWindow:
    """Show a picture; *on_click* runs in a thread of its own for each click.

    *greeting* is what it says when :func:`greet` is called in any process.
    """

    def __init__(
        self, place_file: Path, on_click: Callable[[], None], greeting: str = ""
    ) -> None:
        self._place_file, self._on_click = place_file, on_click
        self._greeting = greeting
        self._greeting_ends = 0.0
        self._seconds = float(_GREETING_SECONDS)
        self._bubble_height = 0  # 0 while it says nothing
        self._shown: Any = None  # the picture without a bubble
        self._pictures: queue.SimpleQueue[Optional[Path]] = queue.SimpleQueue()
        self._loaded: dict[tuple, Any] = {}
        self._window = 0
        self._size = (0, 0)
        self._middle = 0  # of the character in the picture
        self._foot = (0, 0)  # the middle of the lower edge, for pictures of any width
        self._pressed: Optional[tuple[_Point, tuple[int, int]]] = None
        self._dragged = False
        self._ready = threading.Event()
        self._thread = threading.Thread(
            target=self._run, name="character-window", daemon=True
        )
        self._thread.start()

    def show(self, picture: Optional[Path]) -> None:
        """Show *picture*, or nothing."""
        import win32gui

        self._pictures.put(picture)
        self._ready.wait(10)
        if self._window:
            win32gui.PostMessage(self._window, _WM_CHANGED, 0, 0)

    def greet(self, *, for_good: bool = False) -> None:
        """Hop and say the greeting, *for_good* until the window closes."""
        import win32gui

        if for_good:
            self._seconds = 24 * 3600.0
        if self._ready.wait(10) and self._window:
            win32gui.PostMessage(self._window, _WM_GREET, 0, 0)

    def close(self) -> None:
        import win32gui

        if self._ready.wait(10) and self._window:
            win32gui.PostMessage(self._window, _WM_CLOSE, 0, 0)
            self._thread.join(3)

    def _run(self) -> None:
        import win32gui

        try:
            self._user32 = _User32()
            # Real pixels, so that the picture is sharp and the mouse position fits.
            self._user32.SetThreadDpiAwarenessContext(_PER_MONITOR_AWARE_V2)
            self._scaling = self._user32.GetDpiForSystem() / 96
            window_class = win32gui.WNDCLASS()
            window_class.lpszClassName = _CLASS_NAME
            window_class.lpfnWndProc = self._handle
            window_class.hCursor = win32gui.LoadCursor(0, _IDC_HAND)
            window_class.hInstance = win32gui.GetModuleHandle(None)
            win32gui.RegisterClass(window_class)
            self._foot = self._first_place()
            self._window = win32gui.CreateWindowEx(
                _EX_STYLE,
                window_class.lpszClassName,
                "computer",
                _WS_POPUP,
                *(0, 0, 0, 0, 0, 0),
                window_class.hInstance,
                None,
            )
        except Exception:
            logger.warning("Could not show the character", exc_info=True)
            return
        finally:
            self._ready.set()
        self._change()
        win32gui.PumpMessages()

    def _first_place(self) -> tuple[int, int]:
        """Return the place it was dragged to, or the corner above the clock."""
        try:
            x, y = json.loads(self._place_file.read_text(encoding="utf-8"))
            middle = _Point(int(x), int(y) - round(_HEIGHT * self._scaling / 2))
            # The monitor it was on may be gone.
            if self._user32.MonitorFromPoint(middle, _MONITOR_DEFAULTTONULL):
                return int(x), int(y)
        except (OSError, ValueError, TypeError):
            pass
        area = _Rect()
        self._user32.SystemParametersInfoW(_SPI_GETWORKAREA, 0, ctypes.byref(area), 0)
        inset = round((_MARGIN + _HEIGHT / 2) * self._scaling)
        return area.right - inset, area.bottom

    def _handle(self, window: int, message: int, wparam: int, lparam: int) -> Any:
        import win32gui

        try:
            if message == _WM_CHANGED:
                self._change()
                return 0
            if message == _WM_GREET:
                self._greet()
                return 0
            if message == _WM_HUSH:
                if time.monotonic() >= self._greeting_ends:
                    self._hush()
                return 0
            if message == _WM_LBUTTONDOWN:
                self._pressed, self._dragged = (self._cursor(), self._foot), False
                self._user32.SetCapture(window)
                return 0
            if message == _WM_MOUSEMOVE and self._pressed is not None:
                if wparam & _MK_LBUTTON:
                    self._drag()
                    # Moving a window can end this.
                    self._user32.SetCapture(window)
                else:  # let go where this window did not notice
                    self._release()
                return 0
            if message == _WM_LBUTTONUP and self._pressed is not None:
                self._drag()
                self._release()
                if (lparam >> 16) & 0xFFFF < self._bubble_height:
                    self._hush()  # only the character itself is a button
                elif not self._dragged:
                    threading.Thread(target=self._on_click, daemon=True).start()
                return 0
            if message == _WM_DESTROY:
                win32gui.PostQuitMessage(0)
                return 0
        except Exception:
            logger.warning("Problem with the character", exc_info=True)
        return win32gui.DefWindowProc(window, message, wparam, lparam)

    def _cursor(self) -> _Point:
        point = _Point()
        self._user32.GetCursorPos(ctypes.byref(point))
        return point

    def _drag(self) -> None:
        start, foot = self._pressed
        now = self._cursor()
        across, down = now.x - start.x, now.y - start.y
        if not self._dragged:
            if max(abs(across), abs(down)) < _DRAG_DISTANCE * self._scaling:
                return
            self._dragged = True
        self._foot = foot[0] + across, foot[1] + down
        self._move()

    def _move(self, hop: int = 0) -> None:
        left, top = self._corner()
        self._user32.SetWindowPos(
            self._window,
            None,
            *(left, top - hop),
            *(0, 0, _SWP_NOSIZE | _SWP_NOZORDER | _SWP_NOACTIVATE),
        )

    def _work_area(self) -> tuple[int, int, int, int]:
        """Return the part of the nearest monitor that the taskbar leaves free."""
        import win32api

        monitor = win32api.MonitorFromPoint(self._foot, _MONITOR_DEFAULTTONEAREST)
        return win32api.GetMonitorInfo(monitor)["Work"]

    def _greet(self) -> None:
        """Hop and say the greeting, where it can be seen."""
        import win32gui

        if self._shown is None or not self._greeting:
            return
        left, top, right, bottom = self._work_area()
        half = self._shown.width // 2
        self._foot = (
            min(max(self._foot[0], left + half), right - half),
            min(max(self._foot[1], top + 2 * self._shown.height), bottom),
        )
        self._greeting_ends = time.monotonic() + self._seconds
        self._draw()
        win32gui.ShowWindow(self._window, _SW_SHOWNOACTIVATE)
        bring_to_front()
        for _ in range(2):
            for hop in _HOPS:
                self._move(round(3 * hop * self._scaling))
                time.sleep(0.02)
        if self._seconds > _GREETING_SECONDS:
            return
        timer = threading.Timer(self._seconds + 0.1, self._post_hush)
        timer.daemon = True
        timer.start()

    def _post_hush(self) -> None:
        import win32gui

        win32gui.PostMessage(self._window, _WM_HUSH, 0, 0)

    def _hush(self) -> None:
        self._greeting_ends = 0.0
        self._draw()

    def _release(self) -> None:
        self._pressed = None
        self._user32.ReleaseCapture()
        if self._dragged:
            self._place_file.parent.mkdir(parents=True, exist_ok=True)
            self._place_file.write_text(json.dumps(self._foot), encoding="utf-8")

    def _corner(self) -> tuple[int, int]:
        return self._foot[0] - self._middle, self._foot[1] - self._size[1]

    def _change(self) -> None:
        import win32gui

        if self._pictures.empty():
            return
        while not self._pictures.empty():  # only the latest matters
            picture = self._pictures.get()
        if picture is None:
            self._shown = None
            win32gui.ShowWindow(self._window, _SW_HIDE)
            return
        key = picture, picture.stat().st_mtime_ns
        if key not in self._loaded:
            self._loaded[key] = _scaled(picture, round(_HEIGHT * self._scaling))
        self._shown = self._loaded[key]
        self._draw()
        win32gui.ShowWindow(self._window, _SW_SHOWNOACTIVATE)
        bring_to_front()  # when it is called, for one

    def _draw(self) -> None:
        image = self._shown
        if image is None:
            return
        self._middle, self._bubble_height = image.width // 2, 0
        if time.monotonic() < self._greeting_ends:
            left, _, right, _ = self._work_area()
            room = self._foot[0] - left, right - self._foot[0]
            image, self._middle, self._bubble_height = _speaking(
                image, self._greeting, self._scaling, room
            )
        self._paint(_pixels(image), image.size)

    def _paint(self, pixels: bytes, size: tuple[int, int]) -> None:
        api = self._user32
        self._size = size
        screen = api.GetDC(None)
        memory = api.CreateCompatibleDC(screen)
        header = _BitmapHeader(
            size=ctypes.sizeof(_BitmapHeader),
            width=size[0],
            height=-size[1],  # from the top
            planes=1,
            bits=32,
        )
        place = ctypes.c_void_p()
        bitmap = api.CreateDIBSection(
            screen, ctypes.byref(header), 0, ctypes.byref(place), None, 0
        )
        try:
            if not bitmap:
                raise ctypes.WinError(ctypes.get_last_error())
            ctypes.memmove(place, pixels, len(pixels))
            before = api.SelectObject(memory, bitmap)
            done = api.UpdateLayeredWindow(
                self._window,
                screen,
                ctypes.byref(_Point(*self._corner())),
                ctypes.byref(_Point(*size)),
                memory,
                ctypes.byref(_Point(0, 0)),
                0,
                ctypes.byref(_Blend(0, 0, 255, _AC_SRC_ALPHA)),
                _ULW_ALPHA,
            )
            error = ctypes.get_last_error()
            api.SelectObject(memory, before)
            if not done:
                raise ctypes.WinError(error)
        finally:
            if bitmap:
                api.DeleteObject(bitmap)
            api.DeleteDC(memory)
            api.ReleaseDC(None, screen)


def bring_to_front() -> None:
    """Put the character above every other window; from any process."""
    if sys.platform != "win32":
        return
    import win32gui

    try:
        if window := win32gui.FindWindow(_CLASS_NAME, None):
            flags = _SWP_NOMOVE | _SWP_NOSIZE | _SWP_NOACTIVATE
            win32gui.SetWindowPos(window, _HWND_TOPMOST, 0, 0, 0, 0, flags)
    except win32gui.error:
        logger.warning("Could not bring the character to the front", exc_info=True)


def greet() -> bool:
    """Let the character of any process greet; return whether there is one."""
    if sys.platform != "win32":
        return False
    import win32gui

    try:
        window = win32gui.FindWindow(_CLASS_NAME, None)
        if not window or not win32gui.IsWindowVisible(window):
            return False
        win32gui.PostMessage(window, _WM_GREET, 0, 0)
        return True
    except win32gui.error:
        return False


__all__ = ["CharacterWindow", "bring_to_front", "greet"]
