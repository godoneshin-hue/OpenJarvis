"""``jarvis listen`` — hands-free voice chat that runs without a terminal."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time

import click
import psutil
from rich.console import Console
from rich.markup import escape

from openjarvis.cli._tool_names import resolve_tool_names
from openjarvis.core.config import DEFAULT_CONFIG_DIR, load_config

_STATE_FILE = DEFAULT_CONFIG_DIR / "listener.json"
_LOG_FILE = DEFAULT_CONFIG_DIR / "listener.log"
_LISTENER_ENV = "OPENJARVIS_LISTENER"
# The first start downloads the speech recognition model.
_START_TIMEOUT_SECONDS = 300
# None of these runs a command or deletes anything. Sending a message asks first.
_DEFAULT_TOOLS = (
    "web_search,open_app,open_website,play_youtube,media_control,alarm,"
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


def _running() -> psutil.Process | None:
    """Return the registered listener if that exact process is still alive."""
    try:
        state = json.loads(_STATE_FILE.read_text(encoding="utf-8"))
        process = psutil.Process(state["pid"])
        # A reused PID belongs to some other program, which must not be stopped.
        if abs(process.create_time() - state["created"]) < 1:
            return process
    except (OSError, ValueError, KeyError, TypeError, psutil.Error):
        pass
    return None


@click.group()
def listen() -> None:
    """Talk hands-free: say the wake word from anywhere, no terminal needed."""


@listen.command()
@click.option("--wake-word", default="hey", show_default=True)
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
        "Comma-separated tools it may use; 'none' only talks. Default: the tools in "
        f"your config, else {_DEFAULT_TOOLS}."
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
        return

    cmd = [sys.executable, "-m", "openjarvis.cli", "chat"]
    cmd += ["--wake-word", wake_word, "--engine", engine, "--skip-runtime-panel"]
    for flag, value in (
        ("--model", model),
        ("--num-ctx", num_ctx),
        ("--num-gpu", num_gpu),
    ):
        if value is not None:
            cmd += [flag, str(value)]

    if tools != "none":
        config = load_config()
        names = resolve_tool_names(
            tools, config.tools.enabled, config.agent.tools, _DEFAULT_TOOLS
        )
        agent = config.agent.default_agent
        # The default "simple" agent cannot use tools.
        agent = "orchestrator" if agent in ("", "none", "simple") else agent
        cmd += ["--agent", agent, "--tools", ",".join(names)]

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
    with open(_LOG_FILE, "w", encoding="utf-8") as log:
        spawn_kwargs.update(
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=log,
            env={**os.environ, _LISTENER_ENV: "1", "PYTHONIOENCODING": "utf-8"},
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
            console.print("[red]Could not start listening.[/red]")
            tail = _LOG_FILE.read_text(encoding="utf-8", errors="replace")
            console.print(escape("\n".join(tail.splitlines()[-15:])))
            sys.exit(1)
        time.sleep(0.2)
    console.print(
        f"[green]Listening.[/green] Say {escape(repr(wake_word))}. "
        "You can close this window. Stop: jarvis listen stop"
    )


@listen.command()
def stop() -> None:
    """Stop listening and release the microphone."""
    console = Console(stderr=True)
    process = _running()
    if process is None:
        console.print("Not listening.")
        return
    process.terminate()
    try:
        process.wait(timeout=10)
    except psutil.TimeoutExpired:
        process.kill()
    _STATE_FILE.unlink(missing_ok=True)
    console.print("[green]Stopped listening.[/green]")


@listen.command()
def status() -> None:
    """Show whether the background listener is running."""
    process = _running()
    click.echo(f"Listening (PID {process.pid})." if process else "Not listening.")


@listen.command()
@click.option("--wake-word", default="hey", show_default=True)
def test(wake_word: str) -> None:
    """Check the listener, the microphone, and how the wake word is heard."""
    import sounddevice as sd

    from openjarvis.cli._voice_chat import VoiceSession, transcribe_wake_word
    from openjarvis.speech.voice_io import _SILENCE_THRESHOLD, Microphone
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

    try:
        click.echo(f"2. Microphone: {sd.query_devices(kind='input')['name']}")
        with Microphone() as mic:
            click.echo("   Stay quiet for 2 seconds…")
            _, quiet = mic.record(2)
            noise = sorted(quiet)[len(quiet) // 2]
            click.echo(
                f"3. Background noise: {noise:.0f} (must be below {_SILENCE_THRESHOLD})"
            )
            click.echo(f"4. Say {wake_word!r} each time you are asked, five times.")
            for number in range(1, 6):
                click.echo(f"   {number}) say it now")
                heard = mic.utterance(
                    silence_seconds=_WAKE_SILENCE_SECONDS, start_timeout=6
                )
                if heard is None:
                    click.echo("      nothing loud enough was heard")
                    continue
                hinted = transcribe_wake_word(backend, heard, wake_word)
                plain = backend.transcribe(heard, format="wav", language="en").text
                verdict = "NO" if match_wake_word(hinted, wake_word) is None else "OK"
                click.echo(
                    f"      {verdict}: {hinted!r}  plain: {plain.strip()!r}  "
                    f"{len(heard) / 32000:.1f}s"
                )
                mic.clear()
            speaker = sd.query_devices(kind="output")["name"]
            click.echo(f"5. Answering on: {speaker}")
            session.acknowledge_wake()
    except Exception as exc:
        raise click.ClickException(f"Audio: {exc}") from exc


__all__ = ["listen", "mark_ready"]
