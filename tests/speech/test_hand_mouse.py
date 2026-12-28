"""The hand pointer: movement, pinch clicks, and turning the camera on and off."""

from __future__ import annotations

import hashlib
import time
from types import SimpleNamespace

import pytest

from openjarvis.speech import character, hand_mouse
from openjarvis.speech.hand_mouse import HandMouse


def _hand(x, y, gap=1.0, fist=False):
    """A hand whose index finger is at *x*, *y*; *gap* is relative to the palm."""
    points = [(x, y + 150.0)] * 21
    points[5] = (x, y + 50)  # the palm is 100 long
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
    monkeypatch.setattr(hand_mouse, "root_class_at", lambda x, y: classes)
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


@pytest.mark.parametrize(
    ("place", "window", "expected"),
    [
        ((95, 90), "WorkerW", True),
        ((95, 90), "Chrome_WidgetWin_1", False),
        ((50, 50), "Progman", False),
    ],
)
def test_a_click_must_be_on_the_visible_character(monkeypatch, place, window, expected):
    monkeypatch.setattr(character, "_spot", (90, 80, 100, 100))
    monkeypatch.setattr(hand_mouse, "root_class_at", lambda x, y: ("", window))
    assert character._is_on_character(*place) == expected


def test_the_character_turns_the_camera_on_and_off(monkeypatch, tmp_path):
    monkeypatch.setattr(character, "DEFAULT_CONFIG_DIR", tmp_path)
    monkeypatch.setattr(character, "_camera", None)
    sleeper = [hand_mouse.sys.executable, "-c", "import time; time.sleep(60)"]
    monkeypatch.setattr(hand_mouse, "command", lambda parent, full: sleeper)
    character.toggle_camera()
    process = character._camera
    assert process.poll() is None
    character.toggle_camera()
    assert process.wait(timeout=5) is not None
    assert character._camera is None


def test_the_second_hand_does_not_take_over_the_pointer():
    left, right = (100.0, 300.0), (500.0, 300.0)
    assert hand_mouse.leading_hand([left, right], None) == 0
    assert hand_mouse.leading_hand([left, right], (480.0, 310.0)) == 1
    assert hand_mouse.leading_hand([right, left], (480.0, 310.0)) == 0
