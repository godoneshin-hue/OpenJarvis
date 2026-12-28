"""Wallpaper that follows the state of the hands-free assistant."""

from __future__ import annotations

import json
import sys
import time
import zipfile
from types import SimpleNamespace

import pytest
from click.testing import CliRunner
from PIL import Image

from openjarvis.cli import listen_cmd
from openjarvis.speech import character

# Size, corner above the taskbar, scaling, pixels for each unit of the mouse.
_SCREEN = (1000, 900), (1000, 840), 2.0, 2.0


@pytest.fixture
def desktop(tmp_path, monkeypatch):
    """A desktop whose wallpaper changes are recorded."""
    shown = [str(tmp_path / "mine.jpg")]
    (tmp_path / "mine.jpg").write_bytes(b"mine")
    directory = tmp_path / "character"
    monkeypatch.setattr(character, "_DIRECTORY", directory)
    monkeypatch.setattr(character, "_ORIGINAL_FILE", directory / "original.json")
    monkeypatch.setattr(character, "_get_wallpaper", lambda: shown[-1])
    monkeypatch.setattr(character, "_set_wallpaper", shown.append)
    monkeypatch.setattr(character, "_wanted", None)
    monkeypatch.setattr(character, "_screen", lambda: _SCREEN)
    monkeypatch.setattr(character, "_desktop_color", lambda: (0, 0, 255))
    monkeypatch.setattr(character, "_clicked_at", lambda: None)
    monkeypatch.setattr("openjarvis.speech.clap.watch", lambda *args: None)
    monkeypatch.setattr(character, "_spot", None)
    monkeypatch.setattr(character, "_camera", None)
    monkeypatch.setattr(character.atexit, "register", lambda function: None)
    windows = SimpleNamespace(platform="win32")
    monkeypatch.setattr(character, "sys", windows)
    monkeypatch.setattr(listen_cmd, "sys", windows)
    return shown


def _choose(tmp_path, *states):
    for state in states:
        picture = tmp_path / f"my {state}.PNG"
        Image.new("RGB", (2, 2)).save(picture)
        character.choose(state, picture)


def _show(desktop, state, count):
    character.show(state)
    deadline = time.monotonic() + 5
    while len(desktop) < count and time.monotonic() < deadline:
        time.sleep(0.01)
    time.sleep(0.05)
    assert len(desktop) == count
    return desktop[-1].replace("\\", "/").rsplit("/", 1)[-1]


def test_wallpaper_follows_the_state_and_comes_back(desktop, tmp_path):
    _choose(tmp_path, "listening", "speaking")
    character.start()
    assert _show(desktop, "idle", 2) == "mine.jpg"
    assert _show(desktop, "listening", 3) == "listening.png"
    assert _show(desktop, "thinking", 3) == "listening.png"
    assert _show(desktop, "speaking", 4) == "speaking.png"
    character.restore()
    assert desktop[-1] == desktop[0]
    character.restore()
    assert len(desktop) == 5


def test_nothing_changes_without_pictures(desktop):
    character.start()
    _show(desktop, "listening", 1)
    character.restore()
    assert len(desktop) == 1


def test_windows_working_copy_is_saved_before_it_is_overwritten(desktop, tmp_path):
    working_copy = tmp_path / "TranscodedWallpaper"
    working_copy.write_bytes(b"theme picture")
    desktop.append(str(working_copy))
    _choose(tmp_path, "idle")
    original = character._original()
    working_copy.write_bytes(b"ours")
    assert open(original, "rb").read() == b"theme picture"


def test_choosing_again_replaces_a_picture_of_another_type(desktop, tmp_path):
    _choose(tmp_path, "idle")
    (tmp_path / "new.jpg").write_bytes(b"new")
    character.choose("idle", tmp_path / "new.jpg")
    assert character._chosen("idle").read_bytes() == b"new"
    with pytest.raises(ValueError):
        character.choose("idle", tmp_path / "movie.gif")
    assert character._chosen("idle").read_bytes() == b"new"


def test_pictures_command(desktop, tmp_path, monkeypatch):
    picture = tmp_path / "캐릭터.png"
    picture.write_bytes(b"hello")
    picks = iter(["", str(picture), "", "", ""])
    monkeypatch.setattr(listen_cmd, "_pick_picture", lambda title: next(picks))
    result = CliRunner().invoke(listen_cmd.listen, ["pictures"])
    assert result.exit_code == 0, result.output
    assert "Saved 1 picture" in result.output
    assert character._chosen("listening").read_bytes() == b"hello"
    assert CliRunner().invoke(listen_cmd.listen, ["pictures", "--off"]).exit_code == 0
    assert character._chosen("listening") is None


@pytest.mark.parametrize("cancelled", [False, True])
def test_file_dialog(monkeypatch, cancelled):
    class Error(Exception):
        winerror = 0

    def dialog(**options):
        assert "*.png;*.jpg" in options["Filter"]
        if cancelled:
            raise Error
        return "C:\\그림.png", None, 0

    flags = dict(OFN_FILEMUSTEXIST=1, OFN_NOCHANGEDIR=2, OFN_EXPLORER=4)
    gui = SimpleNamespace(
        GetOpenFileNameW=dialog, GetForegroundWindow=lambda: 1, error=Error
    )
    monkeypatch.setitem(sys.modules, "win32con", SimpleNamespace(**flags))
    monkeypatch.setitem(sys.modules, "win32gui", gui)
    expected = "" if cancelled else "C:\\그림.png"
    assert listen_cmd._pick_picture("1/4") == expected


@pytest.mark.parametrize("wallpaper", [(0, 255, 0), None])
def test_cutout_is_drawn_on_the_users_wallpaper(desktop, tmp_path, wallpaper):
    if wallpaper:
        Image.new("RGB", (400, 400), wallpaper).save(tmp_path / "mine.jpg")
    else:
        desktop.append("")  # a plain color
    cutout = tmp_path / "cutout.png"
    image = Image.new("RGBA", (100, 100), (255, 0, 0, 255))
    image.paste((0, 0, 0, 0), (0, 0, 100, 50))
    image.save(cutout)
    character.choose("listening", cutout)
    character.start()
    name = _show(desktop, "listening", len(desktop) + 1)
    assert name.startswith("listening-drawn-")
    with Image.open(desktop[-1]) as shown:
        assert shown.size == _SCREEN[0]
        below, above, taskbar = (
            shown.getpixel(place) for place in ((800, 790), (800, 690), (800, 860))
        )
    assert below[0] > 240
    for pixel in (above, taskbar):
        assert pixel[1 if wallpaper else 2] > 240 and pixel[0] < 15


def test_saved_copy_of_the_original_is_not_taken_for_one_of_ours(desktop, tmp_path):
    _choose(tmp_path, "idle")
    copy = character._DIRECTORY / "original.jpg"
    copy.write_bytes(b"theme picture")
    desktop.append(str(copy))
    assert character._original() == str(copy)


@pytest.mark.parametrize("changed_by_user", [False, True])
def test_working_copy_of_ours_is_not_taken_for_the_original(
    desktop, tmp_path, changed_by_user
):
    """The PC was turned off while the character was shown."""
    cutout = tmp_path / "cutout.png"
    Image.new("RGBA", (100, 100), (255, 0, 0, 255)).save(cutout)
    character.choose("idle", cutout)
    saved = character._DIRECTORY / "original.jpg"
    Image.new("RGB", (400, 400), (0, 255, 0)).save(saved)
    ours = character._draw(character._chosen("idle"), str(saved))
    character._ORIGINAL_FILE.write_text(json.dumps({"path": str(saved)}))
    working_copy = tmp_path / "TranscodedWallpaper"
    if changed_by_user:
        Image.new("RGB", (400, 400), (0, 0, 255)).save(working_copy, "JPEG")
    else:
        working_copy.write_bytes(ours.read_bytes())
    desktop.append(str(working_copy))
    character.start()
    _show(desktop, "idle", 3)
    with Image.open(character._original()) as original:
        pixel = original.getpixel((390, 390))
    assert pixel[2 if changed_by_user else 1] > 240 and pixel[0] < 15


def test_pictures_from_a_zip(desktop, tmp_path):
    archive = tmp_path / "character.zip"
    with zipfile.ZipFile(archive, "w") as files:
        files.writestr("idle.png", b"a")
        files.writestr("folder/confused.png", b"b")
        files.writestr("../../evil.png", b"c")
        files.writestr("readme.txt", b"d")
    result = CliRunner().invoke(listen_cmd.listen, ["pictures", "--zip", str(archive)])
    assert result.exit_code == 0, result.output
    assert "idle, confused" in result.output
    names = {path.name for path in character._DIRECTORY.iterdir()}
    assert names == {"idle.png", "confused.png"}
