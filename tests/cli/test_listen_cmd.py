"""``jarvis listen``: start, readiness, and stopping the right process."""

from __future__ import annotations

import json
import subprocess
import sys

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
            *("chat", "--wake-word", "hey", "--engine", "ollama"),
            *("--skip-runtime-panel", "--num-gpu", "0"),
            *("--agent", "orchestrator", "--tools", listen_cmd._DEFAULT_TOOLS),
        ]
        assert str(process.pid) in run(listen, ["status"]).output
        assert "Already listening" in run(listen, ["start"]).output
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
    monkeypatch.setattr(voice_io, "play_chime", lambda: chimes.append(1))
    monkeypatch.setattr(VoiceSession, "get_stt_backend", lambda self: backend)
    monkeypatch.setitem(
        sys.modules,
        "sounddevice",
        SimpleNamespace(query_devices=lambda kind: {"name": "Mic A"}),
    )
    listen_cmd._LOG_FILE.write_text("You (voice): secret\nVoice input error: gone\n")

    result = CliRunner().invoke(listen, ["test"])

    assert result.exit_code == 0, result.output
    assert "NOT RUNNING" in result.output
    assert "Voice input error: gone" in result.output
    assert "secret" not in result.output
    assert "Mic A" in result.output
    assert "Background noise: 30" in result.output
    assert result.output.count("OK: 'Hey.'") == 4
    assert "nothing loud enough" in result.output
    assert chimes == [1]


@pytest.mark.parametrize(
    ("args", "enabled", "agent", "expected"),
    [
        (["--tools", "none"], "", "simple", []),
        ([], "think", "simple", ["--agent", "orchestrator", "--tools", "think"]),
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
    from openjarvis.tools import alarm, calculator, desktop, kakaotalk, web_search

    defined = {
        cls.tool_id
        for module in (alarm, calculator, desktop, kakaotalk, web_search)
        for cls in vars(module).values()
        if isinstance(cls, type) and hasattr(cls, "tool_id")
    }
    assert set(listen_cmd._DEFAULT_TOOLS.split(",")) <= defined
