"""``jarvis listen``: start, readiness, and stopping the right process."""

from __future__ import annotations

import json
import subprocess
import sys
from contextlib import nullcontext
from types import ModuleType
from unittest.mock import MagicMock

import psutil
import pytest
from click.testing import CliRunner

from openjarvis.cli import listen_cmd
from openjarvis.cli.listen_cmd import listen
from openjarvis.core.config import JarvisConfig

READY = (
    "import json, os, psutil, sys, time\n"
    "p = psutil.Process()\n"
    "open(sys.argv[1], 'w').write("
    "json.dumps({'pid': p.pid, 'created': p.create_time()}))\n"
    "time.sleep(60)\n"
)


@pytest.fixture
def state(tmp_path, monkeypatch):
    monkeypatch.setattr(listen_cmd, "DEFAULT_CONFIG_DIR", tmp_path)
    monkeypatch.setattr(listen_cmd, "_STATE_FILE", tmp_path / "listener.json")
    monkeypatch.setattr(listen_cmd, "_LOG_FILE", tmp_path / "listener.log")
    monkeypatch.setattr(listen_cmd, "_CAMERA_LOG_FILE", tmp_path / "camera.log")
    monkeypatch.setattr(listen_cmd, "_OPTIONS_FILE", tmp_path / "options.json")
    monkeypatch.setattr(listen_cmd, "_STARTING_FILE", tmp_path / "starting.json")
    return tmp_path / "listener.json"


@pytest.fixture(autouse=True)
def config(monkeypatch):
    config = JarvisConfig()
    monkeypatch.setattr(listen_cmd, "load_config", lambda: config)
    return config


def _fake_listener(monkeypatch, *argv):
    commands = []
    popen = subprocess.Popen

    def spawn(cmd, **kwargs):
        commands.append(cmd)
        return popen([sys.executable, "-c", *argv], **kwargs)

    monkeypatch.setattr(listen_cmd.subprocess, "Popen", spawn)
    return commands


def test_start_status_stop(state, monkeypatch):
    commands = _fake_listener(monkeypatch, READY, str(state))
    run = CliRunner().invoke
    result = run(listen, ["start", "--num-gpu", "0"])
    assert result.exit_code == 0, result.output
    process = psutil.Process(json.loads(state.read_text())["pid"])
    try:
        assert commands[0][3:] == [
            *("chat", "--wake-word", "computer", "--engine", "ollama"),
            *("--skip-runtime-panel", "--num-gpu", "0"),
            *("--agent", "orchestrator", "--tools", listen_cmd._DEFAULT_TOOLS),
        ]
        assert str(process.pid) in run(listen, ["status"]).output
        assert listen_cmd.last_options() == [
            *("--wake-word", "computer", "--engine", "ollama", "--num-gpu", "0")
        ]
        assert not listen_cmd._STARTING_FILE.exists()
        shown = []
        monkeypatch.setattr(listen_cmd, "_follow", lambda **kw: shown.append(kw))
        assert "Already listening" in run(listen, ["start"]).output
        assert shown == [{"from_start": True}]
        assert len(commands) == 1
        assert run(listen, ["stop"]).exit_code == 0
        assert "Not listening" in run(listen, ["status"]).output
    finally:
        if process.is_running():
            process.kill()


def test_start_reports_why_the_listener_exited(state, monkeypatch):
    _fake_listener(monkeypatch, "raise SystemExit('no engine')")
    result = CliRunner().invoke(listen, ["start"])
    assert result.exit_code == 1
    assert "no engine" in result.output


def test_a_second_start_while_it_gets_ready_does_nothing(state, monkeypatch):
    commands = _fake_listener(monkeypatch, READY, str(state))
    this = psutil.Process()
    listen_cmd._STARTING_FILE.write_text(
        json.dumps({"pid": this.pid, "created": this.create_time()})
    )
    result = CliRunner().invoke(listen, ["start"])
    assert "already getting ready" in result.output and not commands
    assert "getting ready" in CliRunner().invoke(listen, ["stop"]).output


def test_the_icon_starts_it_with_the_last_options(state, monkeypatch, tmp_path):
    from openjarvis.cli import _autostart

    commands = _fake_listener(monkeypatch, READY, str(state))
    monkeypatch.setattr(_autostart, "_LOG_FILE", tmp_path / "autostart.log")
    monkeypatch.setattr(sys, "stdout", None)  # as in pythonw.exe
    monkeypatch.setattr(sys, "stderr", None)
    real = sys.executable
    monkeypatch.setattr(sys, "executable", str(tmp_path / "pythonw.exe"))
    listen_cmd._OPTIONS_FILE.write_text('["--engine", "cloud", "--model", "m"]')
    popen = listen_cmd.subprocess.Popen
    monkeypatch.setattr(
        listen_cmd.subprocess,
        "Popen",
        lambda cmd, **kw: setattr(sys, "executable", real) or popen(cmd, **kw),
    )
    from openjarvis.speech import character_window

    greeted = []
    monkeypatch.setattr(
        character_window, "greet", lambda: greeted.append(len(commands)) or True
    )
    _autostart.main()
    try:
        assert greeted == [1]  # shows that it is on
        assert commands[0][0] == str(tmp_path / "python.exe")
        assert commands[0][commands[0].index("--engine") + 1] == "cloud"
        assert commands[0][commands[0].index("--model") + 1] == "m"
        _autostart.main()  # clicked again
        assert len(commands) == 1 and greeted == [1, 1]
    finally:
        listen_cmd._running().kill()


def test_stop_leaves_a_process_with_a_reused_pid_alone(state):
    process = psutil.Process()
    state.write_text(json.dumps({"pid": process.pid, "created": 1.0}))
    assert "Not listening" in CliRunner().invoke(listen, ["stop"]).output


def test_only_the_background_listener_registers_itself(state, monkeypatch):
    monkeypatch.delenv(listen_cmd._LISTENER_ENV, raising=False)
    listen_cmd.mark_ready()
    assert not state.exists()
    monkeypatch.setenv(listen_cmd._LISTENER_ENV, "1")
    listen_cmd.mark_ready()
    assert listen_cmd._running() is not None


def test_microphone_check_reports_levels_and_only_log_errors(state, monkeypatch):
    from types import SimpleNamespace

    from openjarvis.cli._voice_chat import VoiceSession
    from openjarvis.speech import voice_io

    class Mic:
        threshold = 120.0
        loudest = 80.0
        busy = False

        def __init__(self, **kwargs):
            return None

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return None

        def record(self, seconds):
            return b"wav", [20.0, 30.0, 40.0]

        def utterance(self, **kwargs):
            return next(clips)

        def clear(self):
            return None

    clips = iter([b"a", None, b"b", b"c", b"d"])

    backend = SimpleNamespace(
        backend_id="faster-whisper",
        health=lambda: True,
        transcribe=lambda *a, **k: SimpleNamespace(text=" Hey."),
    )
    chimes = []
    monkeypatch.setattr(voice_io, "Microphone", Mic)
    monkeypatch.setattr(
        "openjarvis.speech.clap.classifier", lambda model: lambda window: {}
    )
    monkeypatch.setattr(voice_io, "play_chime", lambda: chimes.append(1))
    monkeypatch.setattr(VoiceSession, "get_stt_backend", lambda self: backend)
    monkeypatch.setitem(
        sys.modules,
        "sounddevice",
        SimpleNamespace(query_devices=lambda kind: {"name": "Mic A"}),
    )
    listen_cmd._LOG_FILE.write_text("You (voice): secret\nVoice input error: gone\n")

    result = CliRunner().invoke(listen, ["test", "--wake-word", "hey"])

    assert result.exit_code == 0, result.output
    assert "NOT RUNNING" in result.output
    assert "Voice input error: gone" in result.output
    assert "secret" not in result.output
    assert "Mic A" in result.output
    assert "Background noise: 30. A voice must be louder than 120." in result.output
    assert result.output.count("OK: 'Hey.'") == 4
    assert "nothing heard (loudest: 80)" in result.output
    assert "NO: not heard as two claps" in result.output
    assert chimes == [1]


@pytest.mark.parametrize(
    ("args", "enabled", "agent", "expected"),
    [
        (["--tools", "none"], "", "simple", []),
        (
            [],
            ["code_interpreter", "shell_exec"],
            "simple",
            ["--agent", "orchestrator", "--tools", listen_cmd._DEFAULT_TOOLS],
        ),
        (
            ["--tools", "calculator"],
            "think",
            "native_react",
            ["--agent", "native_react", "--tools", "calculator"],
        ),
    ],
)
def test_start_picks_tools(state, monkeypatch, config, args, enabled, agent, expected):
    config.tools.enabled = enabled
    config.agent.default_agent = agent
    commands = _fake_listener(monkeypatch, "raise SystemExit(1)")
    CliRunner().invoke(listen, ["start", *args])
    assert commands[0][9:] == expected


def test_default_tools_exist():
    from openjarvis.tools import alarm, calculator, desktop, kakaotalk, planner
    from openjarvis.tools import web_search as search

    defined = {
        cls.tool_id
        for module in (alarm, calculator, desktop, kakaotalk, planner, search)
        for cls in vars(module).values()
        if isinstance(cls, type) and hasattr(cls, "tool_id")
    }
    assert set(listen_cmd._DEFAULT_TOOLS.split(",")) <= defined


KEY = "AQ." + "a1_-" * 12


class FakeRegistry(ModuleType):
    HKEY_CURRENT_USER = KEY_READ = KEY_WRITE = REG_SZ = 1

    def __init__(self, values):
        super().__init__("winreg")
        self.values = values

    def OpenKey(self, *args):
        return nullcontext(self.values)

    def QueryValueEx(self, values, name):
        if name not in values:
            raise FileNotFoundError(name)
        return values[name], 1

    def SetValueEx(self, values, name, _, kind, value):
        values[name] = value

    def QueryInfoKey(self, values):
        return 0, len(values), 0

    def EnumValue(self, values, index):
        return list(values.items())[index]

    def DeleteValue(self, values, name):
        del values[name]


@pytest.fixture
def registry(monkeypatch):
    registry = FakeRegistry({"Path": "C:\\x", KEY: KEY})
    monkeypatch.setitem(sys.modules, "winreg", registry)
    monkeypatch.setattr(listen_cmd.sys, "platform", "win32")
    return registry.values


def _gemini(monkeypatch, copied, error=None):
    client = MagicMock()
    client.return_value.models.generate_content.side_effect = error
    genai = ModuleType("google.genai")
    genai.Client = client
    google = ModuleType("google")
    google.genai = genai
    monkeypatch.setitem(sys.modules, "google", google)
    monkeypatch.setitem(sys.modules, "google.genai", genai)
    monkeypatch.setattr(listen_cmd, "_clipboard_text", lambda: copied)
    return CliRunner().invoke(listen, ["gemini"], input="\n")


def test_gemini_saves_a_working_key_and_cleans_up(registry, monkeypatch):
    result = _gemini(monkeypatch, f" {KEY}\r\n")
    assert result.exit_code == 0, result.output
    assert registry == {"Path": "C:\\x", "GEMINI_API_KEY": KEY}
    assert KEY not in result.output
    assert listen_cmd._saved_gemini_key() == KEY


@pytest.mark.parametrize(
    ("copied", "error"),
    [("jarvis listen gemini", None), (KEY, RuntimeError(f"bad key {KEY}"))],
)
def test_gemini_does_not_save_a_bad_key(registry, monkeypatch, copied, error):
    before = dict(registry)
    result = _gemini(monkeypatch, copied, error)
    assert result.exit_code == 1
    assert KEY not in result.output
    assert registry == before


def test_gemini_says_why_the_library_does_not_load(registry, monkeypatch):
    monkeypatch.setitem(sys.modules, "google", None)
    result = CliRunner().invoke(listen, ["gemini"])
    assert result.exit_code == 1
    assert "does not load" in result.output


def test_start_uses_the_saved_key(state, monkeypatch):
    monkeypatch.setattr(listen_cmd, "_saved_gemini_key", lambda: KEY)
    script = "import os; print(len(os.environ['GEMINI_API_KEY'])); raise SystemExit(1)"
    _fake_listener(monkeypatch, script)
    assert str(len(KEY)) in CliRunner().invoke(listen, ["start"]).output


def test_watch_shows_the_conversation_until_the_listener_stops(state, monkeypatch):
    log = listen_cmd._LOG_FILE
    log.write_bytes("You (voice): 안녕\x1b]0;x\x07\n".encode())
    alive = iter([True, False])

    class Listener:
        def is_running(self):
            return next(alive)

    def sleep(seconds):
        with open(log, "ab") as file:
            file.write("Computer: 네\n".encode())

    monkeypatch.setattr(listen_cmd, "_running", Listener)
    monkeypatch.setattr(listen_cmd.time, "sleep", sleep)
    output = CliRunner().invoke(listen, ["watch"]).output
    assert output == "You (voice): 안녕]0;x\nComputer: 네\nStopped listening.\n"


def test_watch_shows_what_the_hand_does(state, monkeypatch, config):
    from openjarvis.speech.hand_mouse import ACTION

    config.speech.language = "ko,en"
    camera = listen_cmd._CAMERA_LOG_FILE
    camera.write_text(f"Ready.\n{ACTION} click before\n")
    listen_cmd._LOG_FILE.write_bytes("You (voice): 안".encode())
    steps = iter(
        [
            ("a", f"{ACTION} on \nHand: 640x480\n{ACTION} click chr"),
            ("a", f"ome\n{ACTION} double-click desktop\n"),
            ("w", f"{ACTION} off \n"),  # the process started again
        ]
    )
    alive = iter([True, True, True, False])

    class Listener:
        def is_running(self):
            return next(alive)

    def sleep(seconds):
        mode, text = next(steps)
        with open(camera, mode) as file:
            file.write(text)

    monkeypatch.setattr(listen_cmd, "_running", Listener)
    monkeypatch.setattr(listen_cmd.time, "sleep", sleep)
    output = CliRunner().invoke(listen, ["watch"]).output
    assert output.splitlines() == [
        "You (voice): 안",
        "[손] 카메라 켜짐",
        "[손] 클릭: chrome",
        "[손] 두 번 클릭: 바탕화면",
        "[손] 카메라 꺼짐",
        "Stopped listening.",
    ]
