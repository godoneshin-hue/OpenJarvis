"""Tests for the built-in Windows TTS backend (WinRT is mocked)."""

from __future__ import annotations

import io
import sys
import types
import wave
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from types import SimpleNamespace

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


class _Op:
    def __init__(self, value):
        self._value = value

    def get(self):
        return self._value


@pytest.fixture
def requests(monkeypatch):
    """Fake the PyWinRT modules and record each utterance."""
    seen = []

    class Synth:
        all_voices = [
            SimpleNamespace(id=i, display_name=n, language=lang)
            for i, n, lang in VOICES
        ]

        def __init__(self):
            self.voice = None
            self.options = SimpleNamespace(speaking_rate=1.0)

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return None

        def synthesize_text_to_stream_async(self, text):
            seen.append(
                {
                    "voice": self.voice.id,
                    "text": text,
                    "speed": self.options.speaking_rate,
                }
            )
            stream = SimpleNamespace(
                size=len(_wav()), get_input_stream_at=lambda pos: _wav()[pos:]
            )
            return _Op(nullcontext(stream))

    class Reader:
        def __init__(self, data):
            self._data = data

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return None

        def load_async(self, count):
            return _Op(count)

        def read_bytes(self, buffer):
            buffer[:] = self._data

    speech = types.ModuleType("winrt.windows.media.speechsynthesis")
    speech.SpeechSynthesizer = Synth
    speech.SpeechAppendedSilence = SimpleNamespace(DEFAULT=0, MIN=1)
    streams = types.ModuleType("winrt.windows.storage.streams")
    streams.DataReader = Reader
    for name in ("winrt", "winrt.windows", "winrt.windows.media"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(
        sys.modules, "winrt.windows.storage", types.ModuleType("winrt.windows.storage")
    )
    monkeypatch.setitem(sys.modules, speech.__name__, speech)
    monkeypatch.setitem(sys.modules, streams.__name__, streams)
    with ThreadPoolExecutor(max_workers=1) as worker:
        monkeypatch.setattr(windows_tts, "_worker", worker)
        yield seen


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


def test_missing_language_falls_back_and_warns(requests, caplog):
    backend = WindowsTTSBackend()
    backend._voices = backend._list_voices()[:2]
    backend.synthesize("안녕")
    assert requests[-1]["voice"] == "id-en-gb"
    assert "No Windows voice for 'ko'" in caplog.text


def test_speed_is_clamped_to_the_supported_range(requests):
    WindowsTTSBackend().synthesize("Hello", speed=99)
    assert requests[-1]["speed"] == 6.0


def test_unhealthy_off_windows(monkeypatch):
    monkeypatch.setattr(windows_tts.sys, "platform", "linux")
    assert WindowsTTSBackend().health() is False
