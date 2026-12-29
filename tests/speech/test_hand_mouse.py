"""The hand pointer: movement, pinch clicks, and turning the camera on and off."""

from __future__ import annotations

import hashlib
import math
import os
import sys
import threading
import time
from types import SimpleNamespace

import pytest

from openjarvis.speech import character, clap, hand_mouse
from openjarvis.speech.hand_mouse import HandMouse


def _hand(x, y, gap=1.0, fist=False):
    """A hand whose index finger is at *x*, *y*; *gap* is relative to the palm."""
    points = [(x, y + 150.0)] * 21
    points[5] = (x, y + 50)  # the palm is 100 long
    points[17] = (x + 60, y + 70)
    points[8] = (x, y + (40 if fist else 0))
    points[4] = (x + gap * 100, points[8][1])
    return points


def _feed(mouse, hands, start=0.0):
    return [
        mouse.update(hand, start + i / 30, (640, 480)) for i, hand in enumerate(hands)
    ]


@pytest.mark.parametrize(
    ("x", "y", "place"),
    [(128, 72, (0, 0)), (512, 336, (1, 1)), (0, 0, (0, 0)), (320, 204, (0.5, 0.5))],
)
def test_pointing_reaches_the_whole_screen(x, y, place):
    pointer = _feed(HandMouse(), [_hand(x, y)] * 10)[-1]
    assert (pointer.x, pointer.y) == pytest.approx(place, abs=0.01)


def test_a_pinch_clicks_once_where_the_hand_pointed():
    mouse = HandMouse()
    before = _feed(mouse, [_hand(300, 200)] * 10)[-1]
    # The fingertip moves down while the fingers close.
    pinch = [_hand(300, 215, 0.4), _hand(300, 230, 0.2), *[_hand(300, 230, 0.1)] * 20]
    pointers = _feed(mouse, pinch, 1.0)
    assert [p.click for p in pointers].count(True) == 1
    assert all((p.x, p.y) == (before.x, before.y) for p in pointers)
    # Not fully open yet, so this is still the same pinch.
    again = [_hand(300, 230, 0.3)] * 3 + [_hand(300, 230, 0.1)] * 5
    assert not any(p.click for p in _feed(mouse, again, 2.0))
    again = [_hand(300, 230, 0.8)] * 3 + [_hand(300, 230, 0.1)] * 5
    assert sum(p.click for p in _feed(mouse, again, 3.0)) == 1


def test_what_must_not_click():
    closed = [_hand(300, 200, 0.1)] * 10
    assert not any(p.click for p in _feed(HandMouse(), closed)), "came in closed"
    mouse = HandMouse()
    one_frame = [_hand(300, 200)] * 5 + [_hand(300, 200, 0.1)] + [_hand(300, 200)] * 5
    assert not any(p.click for p in _feed(mouse, one_frame))
    fist = [_hand(300, 200, 0.1, fist=True)] * 10
    assert not any(p.click for p in _feed(mouse, fist, 1.0))
    mouse.lost()
    assert not any(p.click for p in _feed(mouse, closed, 2.0))


@pytest.mark.parametrize(
    ("gap", "fist"),
    [(0.5, False), (0.4, False), (0.62, False), (0.8, True), (0.2, True)],
)
def test_the_pointer_never_stops_for_good(gap, fist):
    """A thumb near the index finger, or one that points at the camera, is no pinch."""
    mouse = HandMouse()
    _feed(mouse, [_hand(300, 200)] * 10)
    moving = [
        _hand(300 + 80 * math.sin(i / 10), 200, gap, fist=fist) for i in range(150)
    ]
    places = [p.x for p in _feed(mouse, moving, 1.0)]
    still = [a == b for a, b in zip(places, places[1:])]
    assert not any(still[20:]) and sum(still) < 10
    # From there, a pinch still clicks, and holds the pointer meanwhile.
    if not fist:
        _feed(mouse, [_hand(300, 200, gap)] * 20, 7.0)
        pinch = [_hand(300, 200 + 5 * i, max(gap - 0.12 * i, 0.1)) for i in range(6)]
        pointers = _feed(mouse, pinch, 8.0)
        assert sum(p.click for p in pointers) == 1
        assert max(p.y for p in pointers) - min(p.y for p in pointers) < 0.03


def test_the_pointer_leaves_the_edge_as_soon_as_the_hand_turns_back():
    mouse = HandMouse()
    _feed(mouse, [_hand(300, 200)] * 10)
    mouse._offset = (0.5, 0.0)  # the hand went on while the pointer was held
    _feed(mouse, [_hand(300 + 4 * i, 200) for i in range(50)], 1.0)
    back = _feed(mouse, [_hand(496 - 6 * i, 200) for i in range(12)], 3.0)
    assert back[0].x > 0.9 and back[-1].x < 0.9


def test_open_fingers_that_look_like_a_fist_drop_after_a_moment():
    mouse = HandMouse()
    _feed(mouse, [_hand(300, 200)] * 10)
    assert _feed(mouse, [_hand(300, 200, 0.2)] * 5, 1.0)[-1].pressed
    opened = _feed(mouse, [_hand(300, 200, 0.9, fist=True)] * 12, 1.2)
    assert opened[2].pressed and not opened[-1].pressed


def test_a_pointer_that_windows_does_not_move_is_logged_once(monkeypatch, capsys):
    class Refused(Exception):
        pass

    def refuse(place):
        raise Refused

    api = SimpleNamespace(error=Refused, SetCursorPos=refuse, GetCursorPos=None)
    gui = SimpleNamespace(
        GetForegroundWindow=lambda: 7, GetClassName=lambda window: "AdminApp"
    )
    monkeypatch.setitem(sys.modules, "win32api", api)
    monkeypatch.setitem(sys.modules, "win32gui", gui)
    monkeypatch.setattr(hand_mouse, "_refused", 0)
    for _ in range(100):
        hand_mouse._move(1, 2)
    assert capsys.readouterr().out.count("AdminApp") == 1
    api.SetCursorPos, api.GetCursorPos = lambda place: None, lambda: (1, 2)
    hand_mouse._move(1, 2)
    assert hand_mouse._refused == 0


def test_a_resting_hand_holds_the_pointer_still():
    shaking = [_hand(300 + (-1) ** i * 2, 200) for i in range(60)]
    places = [p.x for p in _feed(HandMouse(), shaking)][30:]
    assert max(places) - min(places) < 0.004


def test_a_slow_hand_is_more_precise_and_a_fast_one_goes_all_the_way():
    # 30 pixels are 30 / 384 of the screen.
    slow = _feed(HandMouse(), [_hand(300 + i / 3, 200) for i in range(91)])
    assert 0.3 < (slow[-1].x - slow[0].x) / (30 / 384) < 0.7
    fast = _feed(HandMouse(), [_hand(200 + min(i, 8) * 25, 200) for i in range(40)])
    assert fast[-1].x - fast[0].x == pytest.approx(200 / 384, abs=0.02)


def test_a_slow_hand_still_reaches_the_edges():
    pointers = _feed(HandMouse(), [_hand(320 + i, 200 + i / 1.6) for i in range(300)])
    assert (pointers[-1].x, pointers[-1].y) == (1, 1)
    pointers = _feed(HandMouse(), [_hand(320 - i, 200 - i / 1.6) for i in range(300)])
    assert (pointers[-1].x, pointers[-1].y) == (0, 0)


def test_the_pointer_does_not_jump_after_a_pinch():
    mouse = HandMouse()
    _feed(mouse, [_hand(300, 200)] * 10)
    held = _feed(mouse, [_hand(300 + i, 200, 0.1) for i in range(15)], 1.0)[-1]
    after = _feed(mouse, [_hand(315, 200, 0.8)] * 3, 1.5)
    assert all(p.x == pytest.approx(held.x, abs=0.01) for p in after)


def test_the_pointer_glides_and_leaves_the_real_mouse_alone(monkeypatch):
    moves = []
    monkeypatch.setattr(hand_mouse, "_move", lambda x, y: moves.append((x, y)))
    cursor = hand_mouse._Cursor()
    cursor.glide()
    cursor.aim((100, 100))
    cursor.aim((200, 100))
    for _ in range(20):
        cursor.glide()
    assert moves[0] == (100, 100) and moves[-1] == (200, 100)
    assert moves == sorted(moves) and 4 < len(moves) < 12
    count = len(moves)
    cursor.aim((201, 100))  # a resting hand
    cursor.glide()
    assert len(moves) == count
    cursor.aim((201, 100), at_once=True)
    assert moves[-1] == (201, 100)


def test_only_the_newest_picture_is_used(monkeypatch):
    released = []

    class Camera:
        count = 0

        def read(self):
            time.sleep(0.002)
            self.count += 1
            return True, self.count

        def release(self):
            released.append(True)

    monkeypatch.setattr(hand_mouse, "_open_camera", Camera)
    monkeypatch.setattr(hand_mouse, "_SPEED_PICTURES", 0)
    camera = hand_mouse._Camera()
    first, _ = camera.picture(5)
    time.sleep(0.1)
    second, _ = camera.picture(5)
    assert second > first + 1
    camera.close()
    assert released


def test_a_camera_that_does_not_open_is_reported(monkeypatch):
    def fail():
        raise RuntimeError("in use")

    monkeypatch.setattr(hand_mouse, "_open_camera", fail)
    with pytest.raises(RuntimeError, match="in use"):
        hand_mouse._Camera().picture(5)


@pytest.fixture
def button(monkeypatch):
    """A mouse button; its events, the window under it, and its own window."""
    desk = SimpleNamespace(events=[], classes=("Button", "App"), own=None, moved=[])
    api = SimpleNamespace(mouse_event=lambda *event: desk.events.append(event[0]))
    gui = SimpleNamespace(SetWindowPos=lambda *args: desk.moved.append(args[:4]))
    monkeypatch.setitem(sys.modules, "win32api", api)
    monkeypatch.setitem(sys.modules, "win32gui", gui)
    monkeypatch.setattr(hand_mouse, "_classes_at", lambda x, y: desk.classes)
    monkeypatch.setattr(hand_mouse, "_own_window_at", lambda x, y: desk.own)
    monkeypatch.setattr(hand_mouse, "_process_at", lambda x, y: 5)
    monkeypatch.setattr(hand_mouse, "_program", lambda process: "chrome")
    desk.button = hand_mouse._Button()
    return desk


@pytest.mark.parametrize(
    ("classes", "clicks"),
    [
        (("SysListView32", "Progman"), 2),
        (("DirectUIHWND", "CabinetWClass"), 2),
        (("Shell_TrayWnd", "Shell_TrayWnd"), 1),
        (("Chrome_RenderWidgetHostHWND", "Chrome_WidgetWin_1"), 1),
    ],
)
def test_icons_are_opened_and_buttons_are_clicked(button, classes, clicks):
    button.classes = classes
    button.button.press(1, 2)
    assert button.events == [2], "it stays down, to drag"
    button.button.release()
    button.button.release(lost=True)
    assert button.events == [2, 4] * clicks


def test_what_the_hand_does_is_logged(button, capsys):
    def pinch(*, drag=False, lost=False):
        button.button.press(1, 2)
        if drag:
            button.button.drag(50, 60)
        button.button.release(lost=lost)

    pinch()
    pinch(drag=True)
    pinch(lost=True)  # neither a click nor a drag
    button.classes = ("SysListView32", "Progman")
    pinch()
    button.own = 7, 100, 200
    pinch()
    done = ["click chrome", "drag chrome", "double-click desktop", "click camera"]
    assert capsys.readouterr().out.splitlines() == [
        f"{hand_mouse.ACTION} {action}" for action in done
    ]


def test_a_program_without_a_name_does_not_end_the_tracking(monkeypatch):
    import psutil

    def refuse(process):
        raise OSError("Invalid parameter")

    assert hand_mouse._program(os.getpid()) == psutil.Process().name()
    assert hand_mouse._program(0) == ""
    monkeypatch.setattr(psutil, "Process", refuse)
    assert hand_mouse._program(5) == ""


def test_a_long_pinch_still_opens_an_icon(button, monkeypatch):
    monkeypatch.setattr(hand_mouse, "_DOUBLE_CLICK_SECONDS", 0)
    button.classes = ("SysListView32", "Progman")
    button.button.press(1, 2)
    button.button.release()
    assert button.events == [2, 4] * 3


@pytest.mark.parametrize("lost", [False, True])
def test_a_dragged_icon_is_not_opened(button, lost):
    button.classes = ("SysListView32", "Progman")
    button.button.press(1, 2)
    if not lost:
        button.button.drag(50, 60)
    button.button.release(lost=lost)
    assert button.events == [2, 4]


def test_the_cameras_own_window_is_moved_without_the_button(button):
    button.own = 7, 100, 200
    button.button.press(110, 205)
    button.button.drag(160, 185)
    button.button.release()
    assert button.moved == [(7, 0, 150, 180)] and button.events == []
    button.button.press(110, 205)  # for example on its close button
    button.button.release()
    assert button.events == [2, 4]


def test_a_held_pinch_drags_until_the_fingers_open():
    mouse = HandMouse()
    start = _feed(mouse, [_hand(300, 200)] * 10)[-1]
    resting = _feed(mouse, [_hand(300, 200, 0.2)] * 15, 1.0)
    assert resting[-1].pressed and not resting[-1].dragging
    assert resting[-1].x == start.x
    moving = _feed(mouse, [_hand(300 + 8 * i, 200, 0.2) for i in range(20)], 1.5)
    assert all(p.pressed for p in moving) and moving[-1].dragging
    steps = [b.x - a.x for a, b in zip(moving, moving[1:])]
    assert max(steps) < 0.06 and moving[-1].x - start.x > 0.3
    # Neither a single misread picture nor something like a fist drops it.
    odd = [_hand(452, 200, 0.6), _hand(452, 200, 0.2), _hand(452, 200, 0.2, fist=True)]
    assert all(p.pressed for p in _feed(mouse, odd * 3, 2.2))
    held = _feed(mouse, [_hand(452, 200, 0.2)] * 20, 2.6)[-1]
    opening = [_hand(452 + 5 * i, 200, 0.5 + i / 10) for i in range(4)]
    dropped = _feed(mouse, opening, 3.3)
    assert not dropped[-1].pressed and not any(p.click for p in dropped)
    assert dropped[1].x == pytest.approx(held.x, abs=0.01)


def test_a_quick_pinch_of_a_moving_hand_is_a_click():
    mouse = HandMouse()
    _feed(mouse, [_hand(300, 200)] * 10)
    pinch = [_hand(300 + 6 * i, 200, 0.2) for i in range(5)]
    pointers = _feed(mouse, [*pinch, *[_hand(330, 200)] * 3], 1.0)
    assert sum(p.click for p in pointers) == 1
    assert not any(p.dragging for p in pointers) and not pointers[-1].pressed


def test_only_the_expected_model_is_used(monkeypatch, tmp_path):
    import httpx

    def get(*args, **kwargs):
        return SimpleNamespace(
            raise_for_status=lambda: SimpleNamespace(content=b"model")
        )

    monkeypatch.setattr(httpx, "get", get)
    monkeypatch.setattr(hand_mouse, "_MODEL_FILE", tmp_path / "new" / "hand.task")
    with pytest.raises(RuntimeError):
        hand_mouse._model()
    assert not hand_mouse._MODEL_FILE.exists()
    monkeypatch.setattr(
        hand_mouse, "_MODEL_SHA256", hashlib.sha256(b"model").hexdigest()
    )
    assert hand_mouse._model() == b"model"
    monkeypatch.setattr(httpx, "get", None)  # not downloaded again
    assert hand_mouse._model() == b"model"


def test_the_camera_process_gets_clicks_and_sound_and_starts_again(
    monkeypatch, tmp_path
):
    echo = """if True:
        import sys
        from openjarvis.speech.hand_mouse import _MESSAGE
        for _ in range(2):
            kind, length = _MESSAGE.unpack(sys.stdin.buffer.read(_MESSAGE.size))
            print(kind.decode(), sys.stdin.buffer.read(length).decode(), flush=True)
    """
    monkeypatch.setattr(character, "DEFAULT_CONFIG_DIR", tmp_path)
    monkeypatch.setattr(hand_mouse, "command", lambda: [sys.executable, "-c", echo])
    camera = character._CameraProcess()
    camera.hear(b"noise")
    camera.toggle()
    deadline = time.monotonic() + 10
    while camera._process is None or camera._process.poll() is None:
        assert time.monotonic() < deadline
        time.sleep(0.01)
    assert (tmp_path / "camera.log").read_text().split() == ["s", "noise", "t"]
    ended = camera._process
    camera.hear(b"noise")  # not a reason to start it again
    camera.toggle()
    while camera._process is ended:
        assert time.monotonic() < deadline
        time.sleep(0.01)
    camera._process.stdin.close()  # as when the assistant ends
    assert camera._process.wait(timeout=10) is not None


def _requests(monkeypatch, busy=False):
    """Requests from a pipe, with a clap for each message that has a sound in it."""

    class Detector:
        def __init__(self, classify, *, twice):
            self.needed, self.heard = (b"two" if twice else b"one"), 0

        def feed_pcm(self, pcm):
            return pcm == self.needed

    monkeypatch.setattr(clap, "ClapDetector", Detector)
    monkeypatch.setattr(clap, "hands_are_busy", lambda: busy)
    read, write = os.pipe()
    requests = hand_mouse._Requests(os.fdopen(read, "rb"), lambda window: {})
    return requests, os.fdopen(write, "wb", buffering=0)


def _until(condition):
    deadline = time.monotonic() + 5
    while not condition():
        assert time.monotonic() < deadline
        time.sleep(0.005)


def test_clicks_and_claps_turn_the_camera_on_and_off(monkeypatch):
    requests, pipe = _requests(monkeypatch)
    send = lambda *parts: pipe.write(hand_mouse.message(*parts))  # noqa: E731
    send(hand_mouse.SOUND, b"one")
    send(hand_mouse.TOGGLE)
    assert requests.wait() is False
    assert not requests.ended() and not requests.clapped()
    send(hand_mouse.SOUND, b"one")
    _until(requests.clapped)
    assert not requests.clapped(), "each clap counts once"
    send(hand_mouse.TOGGLE)
    _until(requests.ended)
    send(hand_mouse.SOUND, b"nothing")
    threading.Timer(0.1, send, (hand_mouse.SOUND, b"two")).start()
    assert requests.wait() is True
    pipe.close()  # the assistant ended
    _until(requests.ended)
    assert requests.wait() is None


def test_claps_do_not_count_while_typing(monkeypatch):
    requests, pipe = _requests(monkeypatch, busy=True)
    pipe.write(hand_mouse.message(hand_mouse.SOUND, b"two"))
    pipe.close()
    assert requests.wait() is None


def test_a_camera_that_fails_is_explained_when_it_is_asked_for(monkeypatch):
    explained, tries = [], []

    def camera():
        tries.append(True)
        raise ImportError("mediapipe")

    monkeypatch.setattr(hand_mouse, "HandCamera", camera)
    monkeypatch.setattr(hand_mouse, "_explain", explained.append)
    read, write = os.pipe()
    with os.fdopen(write, "wb") as pipe:
        pipe.write(hand_mouse.message(hand_mouse.TOGGLE))
        pipe.flush()
        threading.Timer(0.3, pipe.close).start()
        hand_mouse.serve(os.fdopen(read, "rb"))
    assert len(tries) == 2 and len(explained) == 1


def test_a_palm_that_leans_towards_the_camera_still_clicks():
    mouse = HandMouse()

    def leaning(gap):
        points = _hand(300, 200, gap)
        points[0], points[17] = (300, 290), (380, 250)  # short, but as wide
        return points

    _feed(mouse, [leaning(1.0)] * 5)
    assert any(p.click for p in _feed(mouse, [leaning(0.3)] * 3, 1.0))


def test_the_second_hand_does_not_take_over_the_pointer():
    left, right = (100.0, 300.0), (500.0, 300.0)
    assert hand_mouse.leading_hand([left, right], None) == 0
    assert hand_mouse.leading_hand([left, right], (480.0, 310.0)) == 1
    assert hand_mouse.leading_hand([right, left], (480.0, 310.0)) == 0
