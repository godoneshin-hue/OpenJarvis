"""KakaoTalk: only the confirmed chat may ever receive the message."""

from __future__ import annotations

import json

import pytest

from openjarvis.core.types import ToolCall
from openjarvis.tools import kakaotalk
from openjarvis.tools._stubs import ToolExecutor


class FakeWindows:
    """A KakaoTalk whose search opens the first chat containing the text."""

    def __init__(self, friends=("엄마", "김민수 (회사)"), logged_in=True):
        self.friends = friends
        self.sent: list[tuple[str, str]] = []
        self.accepts_text = self.sends = True
        # handle: [parent, class, text]
        self.w = {
            1: [0, "EVA_Window_Dblclk", "카카오톡"],
            9: [0, "Notepad", "엄마"],
            10: [9, "RichEdit50W", ""],
        }
        if logged_in:
            self.w |= {
                2: [1, "EVA_ChildWindow", "OnlineMainView_0x1"],
                3: [2, "EVA_Window", "ContactListView_0x1"],
                4: [3, "Edit", ""],
                5: [2, "EVA_Window", "ChatRoomListView_0x1"],
                6: [5, "Edit", ""],
            }
        else:
            self.w[7] = [1, "Edit", "me@example.com"]

    def open_chat(self, name, draft=""):
        handle = max(self.w) + 1
        self.w[handle] = [0, "EVA_Window_Dblclk", name]
        self.w[handle + 1] = [handle, "RichEdit50W", draft]

    def children(self, parent=None):
        inside = [h for h, w in self.w.items() if w[0] == (parent or 0)]
        if parent is None:
            return inside
        return inside + [h for i in inside for h in self.children(i)]

    def parent(self, handle):
        return self.w[handle][0]

    def class_name(self, handle):
        return self.w[handle][1]

    def text(self, handle):
        return self.w[handle][2]

    def set_text(self, handle, text):
        if self.accepts_text or self.w[handle][1] == "Edit":
            self.w[handle][2] = text

    def press_enter(self, handle):
        parent, class_name, text = self.w[handle]
        if class_name == "Edit":
            name = next((f for f in self.friends if text in f), None)
            if name:
                self.open_chat(name)
        elif self.sends:
            self.sent.append((self.w[parent][2], text))
            self.w[handle][2] = ""


@pytest.fixture
def windows(monkeypatch):
    fake = FakeWindows()
    monkeypatch.setattr(kakaotalk, "_Windows", lambda: fake)
    monkeypatch.setattr(kakaotalk, "_WAIT_SECONDS", 0.15)
    monkeypatch.setattr(kakaotalk.time, "sleep", lambda s: None)
    monkeypatch.setattr(kakaotalk.sys, "platform", "win32")
    return fake


def _send(name="엄마", message="곧 가요"):
    return kakaotalk.SendKakaoTalkTool().execute(name=name, message=message)


def test_searches_opens_and_sends(windows):
    assert _send().success
    assert windows.sent == [("엄마", "곧 가요")]
    assert windows.text(6) == ""  # the search is cleared again


def test_uses_a_chat_that_is_already_open(windows):
    windows.friends = ()
    windows.open_chat("엄마")
    assert _send().success
    assert windows.sent == [("엄마", "곧 가요")]


def test_never_sends_to_a_similar_name(windows):
    result = _send("김민수")
    assert not result.success
    assert "'김민수 (회사)'" in result.content
    assert windows.sent == []


def test_unknown_name_two_same_chats_and_unsent_draft(windows):
    assert "was found" in _send("없는사람").content
    windows.open_chat("민지", draft="쓰던 글")
    assert "unsent text" in _send("민지").content
    windows.open_chat("민지")
    assert "Several" in _send("민지").content
    assert windows.sent == []


def test_never_types_into_the_login_window(windows, monkeypatch):
    fake = FakeWindows(logged_in=False)
    monkeypatch.setattr(kakaotalk, "_Windows", lambda: fake)
    assert "not logged in" in _send().content
    assert fake.text(7) == "me@example.com"


def test_reports_what_did_not_happen(windows):
    windows.accepts_text = False
    assert "did not accept" in _send().content
    windows.accepts_text, windows.sends = True, False
    result = _send()
    assert not result.success and "not sent" in result.content


@pytest.mark.parametrize("answer", [True, False])
def test_asks_with_the_name_and_text_first(windows, answer):
    asked = []
    executor = ToolExecutor(
        [kakaotalk.SendKakaoTalkTool()],
        interactive=True,
        confirm_callback=lambda prompt: asked.append(prompt) or answer,
    )
    arguments = json.dumps({"name": "엄마", "message": "곧 가요"})
    result = executor.execute(ToolCall("1", "send_kakaotalk", arguments))
    assert asked == ["엄마에게 카톡을 이렇게 보낼까요? 곧 가요"]
    assert result.success is answer
    assert bool(windows.sent) is answer


def test_cannot_send_without_someone_to_ask(windows):
    executor = ToolExecutor([kakaotalk.SendKakaoTalkTool()])
    arguments = json.dumps({"name": "엄마", "message": "곧 가요"})
    assert not executor.execute(ToolCall("1", "send_kakaotalk", arguments)).success
    assert windows.sent == []
