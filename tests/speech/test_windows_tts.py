"""Tests for the Windows built-in TTS backend."""

from __future__ import annotations

import io
import subprocess
import sys
import wave
from pathlib import Path
from types import SimpleNamespace

import pytest

from openjarvis.cli._voice_chat import VoiceSession
from openjarvis.speech import windows_tts
from openjarvis.speech.windows_tts import WindowsTTSBackend, detect_language


@pytest.mark.parametrize(
    ("text", "language"),
    [
        ("안녕하세요, OpenJarvis입니다.", "ko"),
        ("大韓民國은 한국입니다.", "ko"),
        ("こんにちは、Jarvisです。", "ja"),
        ("東京", "ja"),
        ("Hello there.", "en"),
        ("123", "en"),
    ],
)
def test_detect_language(text, language):
    assert detect_language(text) == language


def _fake_run(monkeypatch, returncode=0, audio=b"RIFF", stderr=b""):
    calls = []

    def run(argv, *, env, **kwargs):
        text = Path(env["OJ_TTS_TEXT"]).read_text(encoding="utf-8")
        calls.append(SimpleNamespace(argv=argv, env=env, text=text))
        if returncode == 0:
            Path(env["OJ_TTS_OUT"]).write_bytes(audio)
        return subprocess.CompletedProcess(argv, returncode, b"Some Voice", stderr)

    monkeypatch.setattr(windows_tts, "_powershell", lambda: "powershell.exe")
    monkeypatch.setattr(windows_tts.subprocess, "run", run)
    return calls


def test_synthesize_passes_text_out_of_band(monkeypatch):
    calls = _fake_run(monkeypatch)
    text = "안녕'; Remove-Item x; $(whoami)"

    result = WindowsTTSBackend().synthesize(text, speed=1.5)

    assert result.audio == b"RIFF"
    assert result.format == "wav"
    assert result.voice_id == "Some Voice"
    assert calls[0].text == text
    assert calls[0].env["OJ_TTS_LANG"] == "ko"
    assert calls[0].env["OJ_TTS_SPEED"] == "1.5"
    assert not any("whoami" in arg for arg in calls[0].argv)


def test_markdown_and_emoji_are_not_spoken(monkeypatch):
    calls = _fake_run(monkeypatch)
    backend = WindowsTTSBackend()

    backend.synthesize("## **안녕**하세요 😊")
    assert calls[0].text == "안녕 하세요"

    assert backend.synthesize("😊 ---").audio == b""
    assert len(calls) == 1


def test_missing_voice_is_silent_and_warns_once(monkeypatch, caplog):
    _fake_run(monkeypatch, returncode=3)
    backend = WindowsTTSBackend()

    assert backend.synthesize("こんにちは").audio == b""
    assert backend.synthesize("さようなら").audio == b""
    assert sum("No Windows voice" in r.message for r in caplog.records) == 1


def test_synthesis_failure_raises(monkeypatch):
    _fake_run(monkeypatch, returncode=1, stderr=b"boom")
    with pytest.raises(RuntimeError, match="boom"):
        WindowsTTSBackend().synthesize("Hello")


def test_scripts_have_no_double_quotes():
    assert '"' not in windows_tts._SYNTH_SCRIPT + windows_tts._LIST_SCRIPT


def test_unhealthy_off_windows(monkeypatch):
    monkeypatch.setattr(windows_tts.sys, "platform", "linux")
    assert WindowsTTSBackend().health() is False
    assert WindowsTTSBackend().available_voices() == []


@pytest.mark.parametrize(
    ("configured", "expected"), [("", None), ("auto", None), ("ko", "ko")]
)
def test_stt_language_auto(configured, expected):
    config = SimpleNamespace(speech=SimpleNamespace(language=configured))
    assert VoiceSession(config).get_stt_language() == expected


@pytest.mark.skipif(sys.platform != "win32", reason="needs Windows voices")
def test_real_english_synthesis():
    result = WindowsTTSBackend().synthesize("Hello from Jarvis.")
    with wave.open(io.BytesIO(result.audio)) as wav:
        assert wav.getnframes() > 0
