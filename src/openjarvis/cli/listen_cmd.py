"""``jarvis listen`` — hands-free voice chat that runs without a terminal."""

from __future__ import annotations

import codecs
import json
import os
import re
import subprocess
import sys
import time
import zipfile
from pathlib import Path
from typing import Any

import click
import psutil
from rich.console import Console
from rich.markup import escape

from openjarvis.cli._tool_names import resolve_tool_names
from openjarvis.core.config import DEFAULT_CONFIG_DIR, load_config

_STATE_FILE = DEFAULT_CONFIG_DIR / "listener.json"
_LOG_FILE = DEFAULT_CONFIG_DIR / "listener.log"
_CAMERA_LOG_FILE = DEFAULT_CONFIG_DIR / "camera.log"
# How to show what the hand in front of the camera does; first the hand itself.
_HAND_WORDS = {
    "ko": {
        "hand": "손",
        "click": "클릭",
        "double-click": "두 번 클릭",
        "drag": "끌어서 옮기기",
        "on": "카메라 켜짐",
        "full": "카메라 크게 보기",
        "small": "카메라 작게 보기",
        "off": "카메라 꺼짐",
        "desktop": "바탕화면",
        "camera": "카메라 창",
        "explorer": "탐색기/작업 표시줄",
    },
    "ja": {
        "hand": "手",
        "click": "クリック",
        "double-click": "ダブルクリック",
        "drag": "ドラッグ",
        "on": "カメラ オン",
        "full": "カメラ 全画面",
        "small": "カメラ 小さい画面",
        "off": "カメラ オフ",
        "desktop": "デスクトップ",
        "camera": "カメラの画面",
        "explorer": "エクスプローラー",
    },
    "en": {
        "on": "camera on",
        "full": "camera, whole screen",
        "small": "camera, small window",
        "off": "camera off",
        "camera": "camera window",
    },
}
_OPTIONS_FILE = DEFAULT_CONFIG_DIR / "listener_options.json"
_STARTING_FILE = DEFAULT_CONFIG_DIR / "listener_starting.json"
_LISTENER_ENV = "OPENJARVIS_LISTENER"
_DEFAULT_WAKE_WORD = "computer"
_GEMINI_VARIABLE = "GEMINI_API_KEY"
_GEMINI_KEY = re.compile(r"(?:AQ\.|AIza)[\w.\-]{20,}")
_SHORTEST_SENTENCE_SECONDS = 1.8
# The first start downloads the speech recognition model.
_START_TIMEOUT_SECONDS = 300
# None of these runs a command or deletes anything. Sending a message asks first.
_DEFAULT_TOOLS = (
    "web_search,open_app,open_website,play_youtube,media_control,alarm,planner,"
    "send_kakaotalk,draft_email,write_note,calculator"
)


def mark_ready() -> None:
    """Record this process as the background listener, if it is one."""
    if os.environ.get(_LISTENER_ENV) != "1":
        return
    process = psutil.Process()
    _STATE_FILE.write_text(
        json.dumps({"pid": process.pid, "created": process.create_time()}),
        encoding="utf-8",
    )


def last_options() -> list[str]:
    """Return the options of the last ``jarvis listen start`` that worked."""
    try:
        options = json.loads(_OPTIONS_FILE.read_text(encoding="utf-8"))
        return [str(option) for option in options]
    except (OSError, ValueError, TypeError):
        return []


def _running() -> psutil.Process | None:
    """Return the background listener if it is ready."""
    return _registered(_STATE_FILE)


def _getting_ready() -> bool:
    return _registered(_STARTING_FILE) is not None


def _registered(file: Path) -> psutil.Process | None:
    """Return the process registered in *file* if exactly that one is alive."""
    try:
        state = json.loads(file.read_text(encoding="utf-8"))
        process = psutil.Process(state["pid"])
        # A reused PID belongs to some other program, which must not be stopped.
        if abs(process.create_time() - state["created"]) < 1:
            return process
    except (OSError, ValueError, KeyError, TypeError, psutil.Error):
        pass
    return None


def _environment_key(write: bool = False) -> Any:
    """Open the Windows registry key that holds the user's variables."""
    import winreg

    access = winreg.KEY_READ | (winreg.KEY_WRITE if write else 0)
    return winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment", 0, access)


def _saved_gemini_key() -> str:
    """Return the saved key, which this terminal may be too old to have."""
    if sys.platform != "win32":
        return ""
    import winreg

    try:
        with _environment_key() as environment:
            return str(winreg.QueryValueEx(environment, _GEMINI_VARIABLE)[0])
    except OSError:
        return ""


def _save_gemini_key(key: str) -> int:
    """Save *key*; return how many variables named after a key were removed.

    Such a variable is a key that was typed in place of the variable's name.
    """
    import winreg

    with _environment_key(write=True) as environment:
        winreg.SetValueEx(environment, _GEMINI_VARIABLE, 0, winreg.REG_SZ, key)
        count = winreg.QueryInfoKey(environment)[1]
        names = [winreg.EnumValue(environment, i)[0] for i in range(count)]
        misnamed = [name for name in names if _GEMINI_KEY.fullmatch(name)]
        for name in misnamed:
            winreg.DeleteValue(environment, name)
    return len(misnamed)


def _clipboard_text() -> str:
    import win32clipboard

    win32clipboard.OpenClipboard()
    try:
        return str(win32clipboard.GetClipboardData(win32clipboard.CF_UNICODETEXT))
    finally:
        win32clipboard.CloseClipboard()


@click.group()
def listen() -> None:
    """Talk hands-free: say the wake word from anywhere, no terminal needed."""


@listen.command()
@click.option("--wake-word", default=_DEFAULT_WAKE_WORD, show_default=True)
@click.option(
    "-e",
    "--engine",
    default="ollama",
    show_default=True,
    help="Engine backend. There is no fallback to another one.",
)
@click.option("-m", "--model", default=None, help="Model id.")
@click.option("--num-ctx", type=int, default=None, help="Context window (tokens).")
@click.option("--num-gpu", type=int, default=None, help="GPU layers (0=CPU).")
@click.option(
    "--tools",
    default=None,
    help=(
        "Comma-separated tools it may use; 'none' only talks. The tools in your "
        f"config are not used here. Default: {_DEFAULT_TOOLS}."
    ),
)
def start(
    wake_word: str,
    engine: str,
    model: str | None,
    num_ctx: int | None,
    num_gpu: int | None,
    tools: str | None,
) -> None:
    """Start listening in the background."""
    console = Console(stderr=True)
    if _running() is not None:
        console.print("[yellow]Already listening.[/yellow] Stop: jarvis listen stop")
        _follow(from_start=True)
        return
    # Loading takes a while, in which its icon may be clicked again.
    if _getting_ready():
        console.print("[yellow]It is already getting ready.[/yellow]")
        return

    python = Path(sys.executable)
    if python.name.lower() == "pythonw.exe":
        # Without a console, each program the listener starts would open its own.
        python = python.with_name("python.exe")
    cmd = [str(python), "-m", "openjarvis.cli", "chat"]
    cmd += ["--wake-word", wake_word, "--engine", engine, "--skip-runtime-panel"]
    for flag, value in (
        ("--model", model),
        ("--num-ctx", num_ctx),
        ("--num-gpu", num_gpu),
    ):
        if value is not None:
            cmd += [flag, str(value)]

    if tools != "none":
        # Not the config's tools: a generated config lists ones that run commands
        # and code, which must not follow from a misheard sentence.
        names = resolve_tool_names(tools, _DEFAULT_TOOLS)
        agent = load_config().agent.default_agent
        # The default "simple" agent cannot use tools.
        agent = "orchestrator" if agent in ("", "none", "simple") else agent
        cmd += ["--agent", agent, "--tools", ",".join(names)]

    environment = {**os.environ, _LISTENER_ENV: "1", "PYTHONIOENCODING": "utf-8"}
    if saved_key := _saved_gemini_key():
        environment[_GEMINI_VARIABLE] = saved_key

    spawn_kwargs: dict = {}
    if sys.platform == "win32":
        # A hidden console of its own; see `jarvis start` for why not DETACHED.
        spawn_kwargs["creationflags"] = (
            subprocess.CREATE_NO_WINDOW
            | subprocess.CREATE_NEW_PROCESS_GROUP
            # Survive a launcher that kills its job when the terminal closes.
            | subprocess.CREATE_BREAKAWAY_FROM_JOB
        )
    else:
        spawn_kwargs["start_new_session"] = True

    DEFAULT_CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    _STATE_FILE.unlink(missing_ok=True)
    this = psutil.Process()
    _STARTING_FILE.write_text(
        json.dumps({"pid": this.pid, "created": this.create_time()}), encoding="utf-8"
    )
    with open(_LOG_FILE, "w", encoding="utf-8") as log:
        spawn_kwargs.update(
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=log,
            env=environment,
        )
        try:
            process = subprocess.Popen(cmd, **spawn_kwargs)
        except PermissionError:
            if sys.platform != "win32":
                raise
            # The terminal's job object does not allow breaking away from it.
            spawn_kwargs["creationflags"] &= ~subprocess.CREATE_BREAKAWAY_FROM_JOB
            process = subprocess.Popen(cmd, **spawn_kwargs)

    console.print("Getting ready… (the first time can take a few minutes)")
    deadline = time.monotonic() + _START_TIMEOUT_SECONDS
    while _running() is None:
        exited = process.poll() is not None
        if exited or time.monotonic() > deadline:
            if not exited:
                process.terminate()
            _STARTING_FILE.unlink(missing_ok=True)
            console.print("[red]Could not start listening.[/red]")
            tail = _LOG_FILE.read_text(encoding="utf-8", errors="replace")
            console.print(escape("\n".join(tail.splitlines()[-15:])))
            sys.exit(1)
        time.sleep(0.2)
    _STARTING_FILE.unlink(missing_ok=True)
    options = ["--wake-word", wake_word, "--engine", engine]
    for flag, value in (
        ("--model", model),
        ("--num-ctx", num_ctx),
        ("--num-gpu", num_gpu),
        ("--tools", tools),
    ):
        if value is not None:
            options += [flag, str(value)]
    _OPTIONS_FILE.write_text(json.dumps(options), encoding="utf-8")
    console.print(
        f"[green]Listening.[/green] Say {escape(repr(wake_word))}. "
        "You can close this window. Stop: jarvis listen stop"
    )
    _follow(from_start=False)


def _follow(*, from_start: bool) -> None:
    """Keep showing the conversation if a person is looking at the terminal."""
    if sys.stdout.isatty():
        _show_conversation(from_start=from_start)


class _HandActions:
    """What the hand in front of the camera does from now on, from its log."""

    def __init__(self) -> None:
        language = (load_config().speech.language or "en").split(",")[0].strip()
        self._words = _HAND_WORDS.get(language, _HAND_WORDS["en"])
        self._place = self._size()

    @staticmethod
    def _size() -> int:
        try:
            return _CAMERA_LOG_FILE.stat().st_size
        except OSError:  # there is no camera
            return 0

    def news(self) -> str:
        """Return a line for each new action."""
        from openjarvis.speech.hand_mouse import ACTION

        size = self._size()
        if size < self._place:
            self._place = 0  # the camera's process started again
        if size == self._place:
            return ""
        with open(_CAMERA_LOG_FILE, "rb") as log:
            log.seek(self._place)
            new = log.read()
        new = new[: new.rfind(b"\n") + 1]  # the last line may not be complete
        self._place += len(new)
        shown = ""
        for line in new.decode("utf-8", errors="replace").splitlines():
            if not line.startswith(ACTION):
                continue
            action, _, where = line.removeprefix(ACTION).strip().partition(" ")
            words = [self._words.get(word, word) for word in (action, where) if word]
            shown += f"[{self._words.get('hand', 'hand')}] {': '.join(words)}\n"
        return shown


def _show_conversation(*, from_start: bool) -> None:
    """Print the conversation and what the hand does, until it stops or Ctrl+C."""
    listener = _running()
    if listener is None:
        click.echo("Not listening.")
        return
    decode = codecs.getincrementaldecoder("utf-8")(errors="replace").decode
    hand, line_ended = _HandActions(), True
    try:
        with open(_LOG_FILE, "rb") as log:
            if not from_start:
                log.seek(0, os.SEEK_END)
            while True:
                alive = listener.is_running()  # before reading, to miss nothing
                text = decode(log.read())
                if actions := hand.news():
                    # After the conversation, but not within one of its lines.
                    ended = text.endswith("\n") if text else line_ended
                    text += actions if ended else f"\n{actions}"
                # Replies may quote web pages, so no terminal control codes.
                shown = "".join(c for c in text if c in "\n\t" or c.isprintable())
                if shown:
                    click.echo(shown, nl=False)
                    line_ended = shown.endswith("\n")
                if not alive:
                    click.echo("Stopped listening.")
                    return
                time.sleep(0.2)
    except KeyboardInterrupt:
        click.echo("\nStill listening in the background. Stop: jarvis listen stop")


@listen.command()
def watch() -> None:
    """Show what you say, the replies, and what your hand clicks, as it happens."""
    _show_conversation(from_start=True)


@listen.command()
@click.option("-m", "--model", default="gemini-3.5-flash-lite", show_default=True)
def gemini(model: str) -> None:
    """Save a Gemini API key from the clipboard, after trying it (Windows)."""
    console = Console(stderr=True)
    if sys.platform != "win32":
        raise click.ClickException(f"Set {_GEMINI_VARIABLE} in your shell instead.")
    try:
        from google import genai
    except ImportError as exc:
        raise click.ClickException(
            f"Google's library does not load: {exc}\n"
            "Install it with: uv sync --extra desktop --extra inference-google"
        ) from None

    # Never shown or typed, so it cannot end up in the terminal's history.
    console.print("1. Copy your Gemini API key in the browser.")
    console.print("2. Come back here and press Enter. Do not paste anything.")
    input()
    try:
        key = _clipboard_text().strip()
    except Exception:  # pywin32 raises its own types; empty or busy clipboard
        key = ""
    if not _GEMINI_KEY.fullmatch(key):
        raise click.ClickException(
            "The copied text is not a Gemini API key. Copy the key and try again."
        )
    console.print("Trying the key…")
    try:
        client = genai.Client(api_key=key)  # it closes once unreferenced
        client.models.generate_content(model=model, contents="Hi")
    except Exception as exc:
        reason = str(exc).replace(key, "***")
        raise click.ClickException(f"Google did not accept it: {reason}") from None
    removed = _save_gemini_key(key)
    if removed:
        console.print(f"Removed {removed} variable(s) that had a key as their name.")
    console.print(
        "[green]The key works and is saved.[/green] Start with: "
        f"jarvis listen start --engine cloud --model {escape(model)}"
    )


@listen.command()
def stop() -> None:
    """Stop listening and release the microphone."""
    from openjarvis.speech import character

    console = Console(stderr=True)
    process = _running()
    if process is None:
        if _getting_ready():
            console.print("It is still getting ready. Try again in a minute.")
        else:
            console.print("Not listening.")
        return
    process.terminate()
    try:
        process.wait(timeout=10)
    except psutil.TimeoutExpired:
        process.kill()
    _STATE_FILE.unlink(missing_ok=True)
    character.restore()  # the stopped process had no chance to
    console.print("[green]Stopped listening.[/green]")


# Sentences with many different sounds, about 3 seconds each.
_SENTENCES = {
    "ko": (
        "오늘 저녁에는 가족이랑 맛있는 떡볶이를 먹고 싶어.",
        "내일 아침 일곱 시에 나를 꼭 깨워 줘.",
        "요즘 재미있는 노래가 있으면 하나 틀어 줘.",
        "학교 끝나고 친구랑 도서관에서 숙제할 거야.",
    ),
    "ja": (
        "今日の夜は家族と美味しいご飯を食べたいです。",
        "明日の朝七時に必ず起こしてください。",
        "最近人気の面白い曲を一つかけてください。",
        "学校のあと友達と図書館で宿題をします。",
    ),
    "en": (
        "Tonight I would like to have a good dinner with my family.",
        "Please wake me up at seven o'clock tomorrow morning.",
        "Play me one of the songs that everybody likes these days.",
        "After school I will do my homework at the library.",
    ),
}
_MAX_TRIES = 12


@listen.command()
@click.option("--off", is_flag=True, help="Forget your voice; listen to everybody.")
def voice(off: bool) -> None:
    """Learn your voice, so that a television or others are not taken for you."""
    from openjarvis.cli._voice_chat import VoiceSession
    from openjarvis.speech.own_voice import PROFILE_FILE, Learner
    from openjarvis.speech.voice_io import Microphone, speech_detector

    if off:
        PROFILE_FILE.unlink(missing_ok=True)
        click.echo("Forgotten. It listens to everybody again.")
        return
    language = (VoiceSession().get_stt_language() or "en").split(",")[0].strip()
    sentences = _SENTENCES.get(language, _SENTENCES["en"])
    try:
        click.echo("Getting ready… (the first time it downloads 28 MB)")
        learner = Learner()
        click.echo("Turn off the television and music. Read each sentence aloud:")
        with Microphone(detect_speech=speech_detector()) as mic:
            mic.record(1)  # what the room sounds like
            wanted = list(range(len(sentences)))
            for _ in range(_MAX_TRIES):
                click.echo(f"\n   {sentences[wanted[0]]}")
                mic.clear()
                heard = mic.utterance(
                    silence_seconds=1.0, start_timeout=10, max_seconds=10
                )
                seconds = (len(heard) - 44) / 32000 if heard else 0.0
                if heard is None or seconds < _SHORTEST_SENTENCE_SECONDS:
                    click.echo("   That was too short or too soft. Once more:")
                    continue
                learner.learn(wanted.pop(0), heard)
                click.echo("   OK")
                if not wanted:
                    odd = learner.odd_one()
                    if odd is None:
                        break
                    click.echo("   One did not sound like the others. Once more:")
                    wanted.append(odd)
            else:
                raise RuntimeError(
                    "the recordings differ too much. Is it quiet, and only you speak?"
                )
        learner.save()
    except Exception as exc:
        raise click.ClickException(f"Could not learn your voice: {exc}") from exc
    click.echo(
        "\nDone. Requests are only taken from your voice now. No recording was kept.\n"
        "To undo: jarvis listen voice --off"
    )


@listen.command()
@click.option("--off", is_flag=True, help="Remove the icon; do not start by itself.")
@click.option("--name", default="OpenJarvis", show_default=True, help="Of the icon.")
def autostart(off: bool, name: str) -> None:
    """Start listening when you sign in, and by an icon on the desktop (Windows).

    It uses the options of the last `jarvis listen start`.
    """
    from openjarvis.cli import _autostart

    if sys.platform != "win32":
        raise click.ClickException("This only works on Windows.")
    if off:
        removed = _autostart.remove()
        click.echo("It no longer starts by itself." if removed else "It was not on.")
        return
    if not last_options():
        raise click.ClickException("Start it once first: jarvis listen start")
    name = " ".join(re.sub(r"[^\w \-]+", " ", name).split())[:40]
    if not name:
        raise click.ClickException("Choose a name with letters.")
    try:
        _autostart.install(name)
    except Exception as exc:
        raise click.ClickException(f"Could not make the icon: {exc}") from exc
    click.echo(
        f"Done. It starts when you sign in to Windows, and the icon {name!r} on the "
        "desktop starts it, too. To undo: jarvis listen autostart --off"
    )


@listen.command()
def hand() -> None:
    """Use your hand as the mouse, in front of the camera (Windows).

    Point with the index finger; touch it with the thumb to click. Clicking the
    character on the desktop does the same while the assistant is listening.
    """
    from openjarvis.speech import hand_mouse

    if sys.platform != "win32":
        raise click.ClickException("The hand pointer only works on Windows.")
    click.echo("Camera on. Press Esc in its window to turn it off.")
    try:
        hand_mouse.run()
    except ImportError as exc:
        raise click.ClickException(
            f"{exc}. Install it with: uv sync --inexact --extra hand"
        ) from None
    except Exception as exc:
        raise click.ClickException(str(exc)) from exc


@listen.command()
@click.option("--seconds", default=20, show_default=True)
def clap(seconds: int) -> None:
    """Show how the microphone hears claps, to find out why they do nothing."""
    import sounddevice as sd

    from openjarvis.speech.clap import ClapListener
    from openjarvis.speech.hand_mouse import sound_model

    try:
        click.echo(f"Microphone: {sd.query_devices(kind='input')['name']}")
        listener = ClapListener(
            sound_model, twice=True, report=lambda text: click.echo(f"   {text}")
        )
    except Exception as exc:
        raise click.ClickException(f"Cannot listen for claps: {exc}") from exc
    click.echo(f"Clap twice, wait 3 seconds, and repeat. This takes {seconds} seconds.")
    try:
        claps = 0
        for second in range(1, seconds + 1):
            time.sleep(1)
            if listener.clapped():
                claps += 1
                click.echo("   OK: TWO CLAPS")
            if second % 2 == 0:
                click.echo(f"{second:3} s: loudest {listener.loudest:.3f}")
                listener.loudest = 0.0
        click.echo(f"Done. Two claps were heard {claps} times.")
    finally:
        listener.close()


_PICTURE_TITLES = {
    "idle": "while it waits to be called",
    "listening": "when you call it and it listens",
    "thinking": "while it thinks",
    "speaking": "while it speaks",
    "confused": "when it did not understand",
}


def _pick_picture(title: str) -> str:
    """Return the file chosen in a dialog, or an empty string."""
    import win32con
    import win32gui

    from openjarvis.speech import character

    types = ";".join(f"*{suffix}" for suffix in character.PICTURE_TYPES)
    try:
        path, _, _ = win32gui.GetOpenFileNameW(
            # Owned by the terminal, so it does not open behind it.
            hwndOwner=win32gui.GetForegroundWindow(),
            Filter=f"Pictures\0{types}\0",
            Title=title,
            Flags=win32con.OFN_FILEMUSTEXIST
            | win32con.OFN_NOCHANGEDIR
            | win32con.OFN_EXPLORER,
        )
    except win32gui.error as exc:
        if exc.winerror == 0:  # cancelled
            return ""
        raise click.ClickException(f"Could not open the window: {exc}") from None
    return path


@listen.command()
@click.option("--off", is_flag=True, help="Forget the pictures.")
@click.option(
    "--hide/--show",
    "hidden",
    default=None,
    help="Keep the pictures but do not show them, or show them again.",
)
@click.option(
    "--zip",
    "archive",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="Take idle.png, listening.png, and so on from this file.",
)
def pictures(off: bool, hidden: bool | None, archive: Path | None) -> None:
    """Choose wallpapers that show what the assistant is doing (Windows)."""
    from openjarvis.speech import character

    if sys.platform != "win32":
        raise click.ClickException("This works on Windows only.")
    if hidden is not None:
        character.hide(hidden)
        click.echo(
            "Hidden. It still listens. To undo: jarvis listen pictures --show"
            if hidden
            else "The pictures show while it is listening."
        )
        return
    if off:
        for state in character.STATES:
            character.forget(state)
        character.restore()
        click.echo("Your own wallpaper is back.")
        return
    if archive is not None:
        try:
            names = character.choose_from_zip(archive)
        except (OSError, ValueError, zipfile.BadZipFile) as exc:
            raise click.ClickException(str(exc)) from None
        if not names:
            raise click.ClickException("No picture in it is named after a state.")
        click.echo(f"Saved {len(names)} picture(s): {', '.join(names)}")
        return
    click.echo("Choose a picture in each window. Cancel to skip one.")
    chosen = 0
    for number, (state, when) in enumerate(_PICTURE_TITLES.items(), 1):
        title = f"{number}/{len(_PICTURE_TITLES)}: Picture {when}"
        click.echo(title)
        if not (path := _pick_picture(title)):
            click.echo("   skipped")
            continue
        try:
            character.choose(state, Path(path))
        except (OSError, ValueError) as exc:
            raise click.ClickException(str(exc)) from None
        chosen += 1
        click.echo(f"   {Path(path).name}")
    click.echo(f"Saved {chosen} picture(s). They show while it is listening.")


@listen.command()
def status() -> None:
    """Show whether the background listener is running."""
    process = _running()
    click.echo(f"Listening (PID {process.pid})." if process else "Not listening.")


def _check_claps(wav: bytes) -> None:
    """Print what the loud sounds of a recording were taken for."""
    from openjarvis.speech import clap, hand_mouse

    try:
        found = clap.claps_in(
            wav[44:],
            hand_mouse.sound_model,
            lambda message: click.echo(f"      {message}"),
        )
    except Exception as exc:  # an optional package, or no network the first time
        click.echo(f"      not available: {exc}")
        return
    click.echo(f"      {'OK: two claps' if found else 'NO: not heard as two claps'}")


@listen.command()
@click.option("--wake-word", default=_DEFAULT_WAKE_WORD, show_default=True)
def test(wake_word: str) -> None:
    """Check the listener, the microphone, and how the wake word is heard."""
    import sounddevice as sd

    from openjarvis.cli._voice_chat import VoiceSession, transcribe_wake_word
    from openjarvis.speech.own_voice import own_voice
    from openjarvis.speech.voice_io import Microphone, speech_detector
    from openjarvis.speech.wake_word import _WAKE_SILENCE_SECONDS, match_wake_word

    process = _running()
    click.echo(f"1. Background listener: {'running' if process else 'NOT RUNNING'}")
    if _LOG_FILE.exists():
        log = _LOG_FILE.read_text(encoding="utf-8", errors="replace")
        # Only errors: the rest of the log is the user's conversation.
        for line in [ln for ln in log.splitlines() if "rror" in ln][-5:]:
            click.echo(f"   log: {line}")

    session = VoiceSession()
    backend = session.get_stt_backend()
    if getattr(backend, "backend_id", "") != "faster-whisper":
        raise click.ClickException("Local speech recognition is not available")
    backend.health()  # load the model before asking the user to speak
    known = own_voice()

    try:
        click.echo(f"2. Microphone: {sd.query_devices(kind='input')['name']}")
        with Microphone(detect_speech=speech_detector()) as mic:
            click.echo("   Stay quiet for 2 seconds…")
            _, quiet = mic.record(2)
            noise = sorted(quiet)[len(quiet) // 2]
            click.echo(
                f"3. Background noise: {noise:.0f}. "
                f"A voice must be louder than {mic.threshold:.0f}."
            )
            if max(quiet) < 1:
                click.echo(
                    "   It sends only silence: it is muted, or Windows blocks it "
                    "(Settings > Privacy & security > Microphone)."
                )
            click.echo(f"4. Say {wake_word!r} each time you are asked, five times.")
            for number in range(1, 6):
                click.echo(f"   {number}) say it now")
                heard = mic.utterance(
                    silence_seconds=_WAKE_SILENCE_SECONDS, start_timeout=6
                )
                if heard is None:
                    click.echo(f"      nothing heard (loudest: {mic.loudest:.0f})")
                    continue
                hinted = transcribe_wake_word(
                    backend, heard, wake_word, session.get_stt_language()
                )
                plain = backend.transcribe(heard, format="wav", language="en").text
                called = match_wake_word(hinted, wake_word, anywhere=mic.busy)
                verdict = "NO" if called is None else "OK"
                click.echo(
                    f"      {verdict}: {hinted!r}  plain: {plain.strip()!r}  "
                    f"{len(heard) / 32000:.1f}s"
                    + (f"  your voice: {known.alike(heard[44:]):.2f}" if known else "")
                )
                mic.clear()
            click.echo("5. Clap twice within the next 5 seconds.")
            mic.clear()
            recorded, _ = mic.record(5)
            _check_claps(recorded)
            speaker = sd.query_devices(kind="output")["name"]
            click.echo(f"6. Answering on: {speaker}")
            session.acknowledge_wake()
    except Exception as exc:
        raise click.ClickException(f"Audio: {exc}") from exc


__all__ = ["listen", "mark_ready"]
