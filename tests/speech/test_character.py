"""The character that follows the state of the hands-free assistant."""

from __future__ import annotations

import json
import sys
import threading
import time
import zipfile
from types import SimpleNamespace

import pytest
from click.testing import CliRunner
from PIL import Image

from openjarvis.cli import listen_cmd
from openjarvis.speech import character, character_window, voice_io


class _NoCamera:
    def hear(self, sound):
        pass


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
    monkeypatch.setattr(character, "_PLACE_FILE", directory / "place.json")
    monkeypatch.setattr(character, "_HIDDEN_FILE", directory / "hidden")
    monkeypatch.setattr(character, "_HIDDEN_CHECK_SECONDS", 0.01)
    monkeypatch.setattr(character, "_camera", None)
    monkeypatch.setattr(character, "_CameraProcess", _NoCamera)
    monkeypatch.setattr(voice_io.Microphone, "on_audio", lambda self, data: None)
    monkeypatch.setattr(character.atexit, "register", lambda function: None)
    windows = SimpleNamespace(platform="win32")
    monkeypatch.setattr(character, "sys", windows)
    monkeypatch.setattr(listen_cmd, "sys", windows)
    before = set(threading.enumerate())
    yield shown
    if character._wanted is not None:
        character._wanted.put(None)
        for thread in set(threading.enumerate()) - before:
            if thread.name == "character":
                thread.join(5)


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
    assert _show(desktop, "idle", 1) == "mine.jpg"
    assert _show(desktop, "listening", 2) == "listening.png"
    assert _show(desktop, "thinking", 2) == "listening.png"
    assert _show(desktop, "speaking", 3) == "speaking.png"
    character.restore()
    assert desktop[-1] == desktop[0]
    character.restore()
    assert len(desktop) == 4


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


def test_a_cutout_is_shown_in_a_window_and_the_wallpaper_stays(
    desktop, tmp_path, monkeypatch
):
    pictures = []

    class Window:
        def __init__(self, place_file, on_click, greeting):
            assert on_click is character.toggle_camera and greeting

        def show(self, picture):
            pictures.append(picture and picture.name)

    monkeypatch.setattr(character_window, "CharacterWindow", Window)
    cutout = tmp_path / "cutout.png"
    Image.new("RGBA", (10, 10), (255, 0, 0, 128)).save(cutout)
    for state in ("idle", "listening"):
        character.choose(state, cutout)
    _choose(tmp_path, "speaking")  # not transparent
    character.start()
    for state in ("idle", "listening", "idle"):
        _show(desktop, state, 1)
    assert pictures == ["idle.png", "listening.png", "idle.png"]
    assert _show(desktop, "speaking", 2) == "speaking.png"
    assert _show(desktop, "idle", 3) == "mine.jpg"
    assert pictures[3:] == [None, "idle.png"]


def test_the_character_can_be_hidden_and_shown_again(desktop, tmp_path, monkeypatch):
    pictures = []

    class Window:
        def __init__(self, place_file, on_click, greeting):
            pass

        def show(self, picture):
            pictures.append(picture and picture.name)

    def pictures_become(expected):
        deadline = time.monotonic() + 5
        while pictures != expected and time.monotonic() < deadline:
            time.sleep(0.01)
        time.sleep(0.05)
        assert pictures == expected

    def run(option):
        result = CliRunner().invoke(listen_cmd.listen, ["pictures", option])
        assert result.exit_code == 0, result.output

    monkeypatch.setattr(character_window, "CharacterWindow", Window)
    cutout = tmp_path / "cutout.png"
    Image.new("RGBA", (10, 10), (255, 0, 0, 128)).save(cutout)
    character.choose("idle", cutout)
    character.start()
    character.show("idle")
    pictures_become(["idle.png"])
    run("--hide")  # at once, not only when it is called
    pictures_become(["idle.png", None])
    character.show("listening")
    pictures_become(["idle.png", None, None])
    with character.starting():
        pictures_become(["idle.png", None, None])
    run("--show")
    pictures_become(["idle.png", None, None, "idle.png"])


def test_the_character_is_there_while_the_listener_starts(
    desktop, tmp_path, monkeypatch
):
    did = []

    class Window:
        def __init__(self, place_file, on_click, greeting):
            did.append(greeting)

        def show(self, picture):
            did.append(picture.name)

        def greet(self, *, for_good=False):
            did.append(for_good)

        def close(self):
            did.append("closed")

    monkeypatch.setattr(character_window, "CharacterWindow", Window)
    with character.starting():
        assert not did  # no picture chosen
    cutout = tmp_path / "cutout.png"
    Image.new("RGBA", (10, 10), (255, 0, 0, 128)).save(cutout)
    character.choose("idle", cutout)
    with pytest.raises(ValueError), character.starting():
        assert did == [character.greeting("starting"), "idle.png", True]
        raise ValueError
    assert did[-1] == "closed"


@pytest.mark.parametrize("left, right", [(20, 900), (500, 500), (900, 20)])
def test_the_speech_bubble_stays_on_the_screen(left, right):
    cutout = Image.new("RGBA", (40, 100), "red")
    image, middle, bubble = character_window._speaking(
        cutout, "I'm on! Just say 'computer'", 1.0, (left, right)
    )
    assert image.width > 100 and image.height > 100 + bubble
    assert middle <= left and image.width - middle <= right
    assert image.getpixel((middle, image.height - 1)) == (255, 0, 0, 255)


def test_pixels_for_windows(tmp_path):
    image = Image.new("RGBA", (40, 20), (255, 100, 0, 128))
    image.save(tmp_path / "a.png")
    image = character_window._scaled(tmp_path / "a.png", 10)
    pixels, size = character_window._pixels(image), image.size
    assert size == (20, 10) and len(pixels) == 20 * 10 * 4
    # Blue, green, and red, each already multiplied by the transparency.
    assert list(pixels[:4]) == pytest.approx([0, 50, 128, 128], abs=1)


def test_saved_copy_of_the_original_is_not_taken_for_one_of_ours(desktop, tmp_path):
    _choose(tmp_path, "idle")
    copy = character._DIRECTORY / "original.jpg"
    copy.write_bytes(b"theme picture")
    desktop.append(str(copy))
    assert character._original() == str(copy)


@pytest.mark.parametrize("changed_by_user", [False, True])
def test_wallpaper_of_an_earlier_version_is_removed(desktop, tmp_path, changed_by_user):
    """That version drew the character on it, and the PC was turned off meanwhile."""
    directory = character._DIRECTORY
    directory.mkdir()
    drawn = directory / "idle-drawn-1.jpg"
    Image.new("RGB", (400, 400), (0, 255, 0)).save(drawn)
    (directory / "original.jpg").write_bytes(b"theme picture")
    saved = str(directory / "original.jpg")
    character._ORIGINAL_FILE.write_text(json.dumps({"path": saved}))
    working_copy = tmp_path / "TranscodedWallpaper"
    if changed_by_user:
        Image.new("RGB", (400, 400), (0, 0, 255)).save(working_copy, "JPEG")
    else:
        working_copy.write_bytes(drawn.read_bytes())
    desktop.append(str(working_copy))
    character.start()
    _show(desktop, "idle", 2 if changed_by_user else 3)
    assert desktop[-1] == (str(working_copy) if changed_by_user else saved)
    assert not drawn.exists() and not character._ORIGINAL_FILE.exists()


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


def test_the_character_is_put_above_other_windows(monkeypatch):
    placed = []
    gui = SimpleNamespace(
        error=OSError,
        FindWindow=lambda name, title: 7,
        SetWindowPos=lambda *args: placed.append(args),
    )
    monkeypatch.setitem(sys.modules, "win32gui", gui)
    monkeypatch.setattr(sys, "platform", "win32")
    character_window.bring_to_front()
    topmost, not_moved_resized_or_activated = -1, 0x13
    assert placed == [(7, topmost, 0, 0, 0, 0, not_moved_resized_or_activated)]
    gui.FindWindow = lambda name, title: 0  # there is no character
    character_window.bring_to_front()
    assert len(placed) == 1
