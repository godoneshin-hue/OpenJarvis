"""Tests for the built-in Windows TTS backend (PowerShell is mocked)."""

from __future__ import annotations

import base64
import io
import json
import subprocess
import wave

import pytest

from openjarvis.speech import windows_tts
from openjarvis.speech.windows_tts import WindowsTTSBackend, detect_language

VOICES = [
    ("id-en-gb", "Microsoft Hazel", "en-GB"),
    ("id-en", "Microsoft Zira", "en-US"),
    ("id-en2", "Microsoft Mark", "en-US"),
    ("id-ko", "Microsoft Heami", "ko-KR"),
    ("id-ja", "Microsoft Haruka", "ja-JP"),
    ("id-tw", "Microsoft Hanhan", "zh-TW"),
    ("id-zh", "Microsoft Huihui", "zh-CN"),
]


def _wav() -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(16000)
        wav.writeframes(b"\0\0" * 8000)
    return buf.getvalue()


@pytest.fixture
def requests(monkeypatch):
    seen = []

    def fake_run(argv, *, input, **kwargs):
        request = json.loads(base64.b64decode(input))
        seen.append(request)
        if request["action"] == "voices":
            lines = ["\t".join(voice).encode() for voice in VOICES]
        else:
            lines = [_wav()]
        out = b"\r\n".join(base64.b64encode(line) for line in lines)
        return subprocess.CompletedProcess(argv, 0, out, b"")

    monkeypatch.setattr(windows_tts.subprocess, "run", fake_run)
    return seen


@pytest.mark.parametrize(
    ("text", "language"),
    [
        ("안녕하세요, 반갑습니다.", "ko"),
        ("OpenAI API는 유료 서비스입니다.", "ko"),
        ("こんにちは、元気ですか。", "ja"),
        ("東京都の人口は多い。", "ja"),
        ("你好，很高兴认识你。", "zh"),
        ("Hello, nice to meet you.", "en"),
        ("123 !?", "en"),
        ("", "en"),
    ],
)
def test_detect_language(text, language):
    assert detect_language(text) == language


@pytest.mark.parametrize(
    ("text", "voice"),
    [
        ("안녕하세요", "id-ko"),
        ("こんにちは", "id-ja"),
        ("你好", "id-zh"),
        ("Hello", "id-en"),
    ],
)
def test_voice_follows_language_with_default_kokoro_voice_id(requests, text, voice):
    result = WindowsTTSBackend().synthesize(text, voice_id="bm_george")
    assert requests[-1]["voice"] == voice
    assert requests[-1]["text"] == text
    assert result.sample_rate == 16000
    assert result.duration_seconds == 0.5


def test_requested_voice_applies_only_to_its_language(requests):
    backend = WindowsTTSBackend()
    backend.synthesize("Hello", voice_id="mark")
    assert requests[-1]["voice"] == "id-en2"
    backend.synthesize("안녕", voice_id="mark")
    assert requests[-1]["voice"] == "id-ko"
    assert [r["action"] for r in requests].count("voices") == 1


def test_missing_language_falls_back_and_warns(requests, monkeypatch, caplog):
    monkeypatch.setitem(globals(), "VOICES", VOICES[:2])
    WindowsTTSBackend().synthesize("안녕")
    assert requests[-1]["voice"] == "id-en-gb"
    assert "No Windows voice for 'ko'" in caplog.text


def test_failure_reports_stderr(monkeypatch):
    monkeypatch.setattr(
        windows_tts.subprocess,
        "run",
        lambda argv, **kw: subprocess.CompletedProcess(argv, 1, b"", b"boom"),
    )
    with pytest.raises(RuntimeError, match="boom"):
        WindowsTTSBackend().synthesize("Hello")


def test_script_is_safe_as_a_command_argument():
    assert '"' not in windows_tts._SCRIPT


def test_unhealthy_off_windows(monkeypatch):
    monkeypatch.setattr(windows_tts.sys, "platform", "linux")
    assert WindowsTTSBackend().health() is False
