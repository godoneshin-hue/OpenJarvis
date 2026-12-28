"""A small window without a frame that shows a cutout picture (Windows).

It stays above other windows, and gets above those that do the same when its picture
changes. It can be dragged to another place, which it keeps, and
tells when it is clicked.
"""

from __future__ import annotations

import ctypes
import json
import logging
import queue
import sys
import threading
from pathlib import Path
from typing import Any, Callable, Optional

logger = logging.getLogger(__name__)

# At 100 % scaling. A desktop icon with its name is about this tall.
_HEIGHT = 100
_MARGIN = 24
_DRAG_DISTANCE = 6  # less is a click with an unsteady hand

_WM_DESTROY, _WM_MOUSEMOVE = 0x0002, 0x0200
_WM_LBUTTONDOWN, _WM_LBUTTONUP = 0x0201, 0x0202
_MK_LBUTTON = 0x0001
_WM_CHANGED = 0x8001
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
_MONITOR_DEFAULTTONULL = 0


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


def _pixels(picture: Path, height: int) -> tuple[bytes, tuple[int, int]]:
    """Return *picture* scaled to *height*, in the format Windows wants."""
    from PIL import Image, ImageChops

    with Image.open(picture) as image:
        cutout = image.convert("RGBA")
    width = max(round(cutout.width * height / cutout.height), 1)
    cutout = cutout.resize((width, height), Image.Resampling.LANCZOS)
    red, green, blue, alpha = cutout.split()
    colors = [ImageChops.multiply(color, alpha) for color in (blue, green, red)]
    return Image.merge("RGBA", (*colors, alpha)).tobytes(), cutout.size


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
    """Show a picture; *on_click* runs in a thread of its own for each click."""

    def __init__(self, place_file: Path, on_click: Callable[[], None]) -> None:
        self._place_file, self._on_click = place_file, on_click
        self._pictures: queue.SimpleQueue[Optional[Path]] = queue.SimpleQueue()
        self._loaded: dict[tuple, tuple[bytes, tuple[int, int]]] = {}
        self._window = 0
        self._size = (0, 0)
        self._foot = (0, 0)  # the middle of the lower edge, for pictures of any width
        self._pressed: Optional[tuple[_Point, tuple[int, int]]] = None
        self._dragged = False
        self._ready = threading.Event()
        threading.Thread(target=self._run, name="character-window", daemon=True).start()

    def show(self, picture: Optional[Path]) -> None:
        """Show *picture*, or nothing."""
        import win32gui

        self._pictures.put(picture)
        self._ready.wait(10)
        if self._window:
            win32gui.PostMessage(self._window, _WM_CHANGED, 0, 0)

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
                if not self._dragged:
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
        self._user32.SetWindowPos(
            self._window,
            None,
            *self._corner(),
            *(0, 0, _SWP_NOSIZE | _SWP_NOZORDER | _SWP_NOACTIVATE),
        )

    def _release(self) -> None:
        self._pressed = None
        self._user32.ReleaseCapture()
        if self._dragged:
            self._place_file.parent.mkdir(parents=True, exist_ok=True)
            self._place_file.write_text(json.dumps(self._foot), encoding="utf-8")

    def _corner(self) -> tuple[int, int]:
        return self._foot[0] - self._size[0] // 2, self._foot[1] - self._size[1]

    def _change(self) -> None:
        import win32gui

        if self._pictures.empty():
            return
        while not self._pictures.empty():  # only the latest matters
            picture = self._pictures.get()
        if picture is None:
            win32gui.ShowWindow(self._window, _SW_HIDE)
            return
        key = picture, picture.stat().st_mtime_ns
        if key not in self._loaded:
            self._loaded[key] = _pixels(picture, round(_HEIGHT * self._scaling))
        self._paint(*self._loaded[key])
        win32gui.ShowWindow(self._window, _SW_SHOWNOACTIVATE)
        bring_to_front()  # when it is called, for one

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


__all__ = ["CharacterWindow", "bring_to_front"]
