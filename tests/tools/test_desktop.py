"""Desktop tools: what they open, and what they refuse to."""

from __future__ import annotations

from pathlib import Path

import pytest

from openjarvis.tools import desktop


@pytest.fixture
def opened(monkeypatch):
    targets: list[str] = []
    monkeypatch.setattr(desktop, "_start", targets.append)
    monkeypatch.setattr(desktop.sys, "platform", "win32")
    return targets


@pytest.fixture
def start_menu(tmp_path, monkeypatch):
    menu = tmp_path / "Microsoft" / "Windows" / "Start Menu" / "Programs"
    (menu / "Extra").mkdir(parents=True)
    for name in (
        "Google Chrome.lnk",
        "Chrome Remote Desktop.lnk",
        "카카오톡.lnk",
        "Extra/Uninstall Zoom.lnk",
        "Extra/readme.txt",
    ):
        (menu / name).touch()
    monkeypatch.setenv("PROGRAMDATA", str(tmp_path))
    monkeypatch.delenv("APPDATA", raising=False)
    return menu


@pytest.mark.parametrize(
    ("name", "target"),
    [
        ("chrome", "Google Chrome.lnk"),
        ("Chrome Remote Desktop", "Chrome Remote Desktop.lnk"),
        ("카카오 톡", "카카오톡.lnk"),
    ],
)
def test_opens_installed_app(opened, start_menu, name, target):
    assert desktop.OpenAppTool().execute(name=name).success
    assert opened == [str(start_menu / target)]


def test_opens_windows_app(opened, start_menu):
    assert desktop.OpenAppTool().execute(name="메모장").success
    assert opened == ["notepad.exe"]


@pytest.mark.parametrize("name", ["zoom", "readme", "", "cmd.exe /c del x", "../x"])
def test_unknown_app_lists_installed_ones(opened, start_menu, name):
    result = desktop.OpenAppTool().execute(name=name)
    assert not result.success
    assert "Google Chrome" in result.content
    assert "Uninstall" not in result.content
    assert opened == []


@pytest.mark.parametrize(
    ("url", "ok"),
    [
        ("https://www.youtube.com/results?search_query=비", True),
        ("file:///C:/Windows/System32/calc.exe", False),
        ("javascript:alert(1)", False),
        ("ms-settings:", False),
        ("C:\\Windows\\System32\\calc.exe", False),
        ("https://google.com@evil.example/", False),
        ("https://", False),
        ("https://[", False),
    ],
)
def test_only_web_addresses_open(monkeypatch, url, ok):
    seen: list[str] = []
    monkeypatch.setattr(desktop.webbrowser, "open", lambda u: seen.append(u) or True)
    assert desktop.OpenWebsiteTool().execute(url=url).success is ok
    assert seen == ([url] if ok else [])


@pytest.mark.parametrize(
    ("params", "expected"),
    [
        ({"action": "volume_up"}, (0xAF, 5)),
        ({"action": "volume_down", "percent": 30}, (0xAE, 15)),
        ({"action": "volume_down", "percent": 9999}, (0xAE, 50)),
        ({"action": "play_or_pause", "percent": 30}, (0xB3, 1)),
        ({"action": "shutdown"}, None),
    ],
)
def test_media_keys(opened, monkeypatch, params, expected):
    pressed: list[tuple[int, int]] = []
    monkeypatch.setattr(
        desktop.MediaControlTool,
        "_press",
        staticmethod(lambda key, times: pressed.append((key, times))),
    )
    assert desktop.MediaControlTool().execute(**params).success is bool(expected)
    assert pressed == ([expected] if expected else [])


def test_notes_stay_in_their_folder_and_never_overwrite(opened, tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    tool = desktop.WriteNoteTool()
    for content in ("우유", "빵"):
        assert tool.execute(title="..\\../장보기:*?", content=content).success
    folder = tmp_path / "OpenJarvis Notes"
    texts = {p.name: p.read_text("utf-8-sig") for p in folder.iterdir()}
    assert texts == {"Note - 장보기.txt": "우유", "Note - 장보기 (2).txt": "빵"}
    assert sorted(opened) == sorted(str(p) for p in folder.iterdir())
    assert not tool.execute(title="x", content=" ").success


def test_opens_store_app(opened, start_menu, monkeypatch):
    target = "shell:AppsFolder\\Spotify!Spotify"
    monkeypatch.setattr(desktop, "_apps_folder", lambda: {"Spotify": target})
    assert desktop.OpenAppTool().execute(name="spotify").success
    assert opened == [target]


@pytest.fixture
def browser(monkeypatch):
    seen: list[str] = []
    monkeypatch.setattr(desktop.webbrowser, "open", lambda u: seen.append(u) or True)
    return seen


@pytest.mark.parametrize(
    ("page", "url", "content"),
    [
        (
            '"adRenderer":{"videoId":"AAAAAAAAAAA"},"videoRenderer":{"videoId":'
            '"abc-DEF_123","x":1,"title":{"runs":[{"text":"\\"좋은 날\\" MV"}]}}',
            "https://www.youtube.com/watch?v=abc-DEF_123",
            'Playing: "좋은 날" MV',
        ),
        ("consent page", "https://www.youtube.com/results?search_query=a%26b", "Could"),
    ],
)
def test_youtube(browser, monkeypatch, page, url, content):
    response = desktop.httpx.Response(200, text=page)
    monkeypatch.setattr(desktop.httpx, "get", lambda *a, **k: response)
    result = desktop.PlayYouTubeTool().execute(query="a&b")
    assert result.success and result.content.startswith(content)
    assert browser == [url]


def test_email_is_only_a_draft(browser):
    tool = desktop.DraftEmailTool()
    result = tool.execute(to="선생님", subject="숙제 & 질문", body="안녕\n#1")
    assert result.success and "not sent" in result.content
    assert browser == [
        "https://mail.google.com/mail/?view=cm&fs=1&to="
        "&su=숙제%20%26%20질문&body=안녕%0A%231"
    ]
    assert not tool.execute(subject="x", body="가" * 3000).success
    assert len(browser) == 1
