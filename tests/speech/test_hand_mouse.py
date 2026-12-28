"""The hand pointer: movement, pinch clicks, and turning the camera on and off."""

from __future__ import annotations

import hashlib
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


@pytest.mark.parametrize(
    ("classes", "clicks"),
    [
        (("SysListView32", "Progman"), 2),
        (("DirectUIHWND", "CabinetWClass"), 2),
        (("Shell_TrayWnd", "Shell_TrayWnd"), 1),
        (("Chrome_RenderWidgetHostHWND", "Chrome_WidgetWin_1"), 1),
    ],
)
def test_icons_are_opened_and_buttons_are_clicked(monkeypatch, classes, clicks):
    events = []
    api = SimpleNamespace(mouse_event=lambda *event: events.append(event[0]))
    monkeypatch.setitem(hand_mouse.sys.modules, "win32api", api)
    monkeypatch.setattr(hand_mouse, "_classes_at", lambda x, y: classes)
    hand_mouse._click(1, 2)
    assert events == [2, 4] * clicks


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
