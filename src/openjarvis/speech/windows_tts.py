"""Windows built-in TTS backend: free, offline, and multilingual.

Uses the ``Windows.Media.SpeechSynthesis`` voices that ship with Windows
language packs, called in-process through the PyWinRT bindings. No API key is
needed. Synthesis must not shell out to PowerShell: antivirus software treats a
Python process feeding a script to PowerShell as malware and blocks it.

The language is detected per utterance from its script, so one session can
speak Korean, Japanese, Chinese, and English. Each language needs a voice from
Settings > Time & language > Speech > Manage voices.
"""

from __future__ import annotations

import importlib.util
import io
import logging
import re
import sys
import wave
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List, Optional

from openjarvis.core.registry import TTSRegistry
from openjarvis.speech.tts import TTSBackend, TTSResult

logger = logging.getLogger(__name__)

# Preferred locale per detected language when several voices are installed.
_PREFERRED_LOCALE = {"ko": "ko-KR", "ja": "ja-JP", "zh": "zh-CN", "en": "en-US"}

_HANGUL = re.compile(r"[\u1100-\u11ff\u3130-\u318f\uac00-\ud7af]")
_KANA = re.compile(r"[\u3041-\u309f\u30a1-\u30fa\u30fc-\u30ff\uff66-\uff9f]")
_HAN = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")
_LATIN_WORD = re.compile(r"[A-Za-z\u00c0-\u024f]+")


def detect_language(text: str) -> str:
    """Return the dominant language of *text*: ``ko``, ``ja``, ``zh`` or ``en``."""
    han = len(_HAN.findall(text))
    kana = len(_KANA.findall(text))
    scores = {
        "ko": len(_HANGUL.findall(text)),
        # Kanji and hanzi share code points; kana is what marks Japanese.
        "ja": kana + han if kana else 0,
        "zh": 0 if kana else han,
        "en": len(_LATIN_WORD.findall(text)),
    }
    best = max(scores, key=lambda lang: scores[lang])
    return best if scores[best] else "en"


def _init_worker() -> None:
    from winrt.runtime import ApartmentType, init_apartment

    init_apartment(ApartmentType.MULTI_THREADED)


# WinRT cannot block on async calls in a single-threaded COM apartment, and audio
# libraries may put the calling thread in one, so all calls use this MTA thread.
_worker = ThreadPoolExecutor(
    max_workers=1, thread_name_prefix="windows-tts", initializer=_init_worker
)


def _winrt_voices() -> List[Dict[str, str]]:
    from winrt.windows.media.speechsynthesis import SpeechSynthesizer

    return [
        {"id": v.id, "name": v.display_name, "language": v.language}
        for v in SpeechSynthesizer.all_voices
    ]


def _winrt_speak(text: str, voice_id: str, speed: float) -> bytes:
    from winrt.windows.media.speechsynthesis import (
        SpeechAppendedSilence,
        SpeechSynthesizer,
    )
    from winrt.windows.storage.streams import DataReader

    with SpeechSynthesizer() as synth:
        for voice in SpeechSynthesizer.all_voices:
            if voice.id == voice_id:
                synth.voice = voice
                break
        synth.options.speaking_rate = speed
        # Replies are spoken sentence by sentence; the default trailing silence
        # would add a long pause after each one.
        synth.options.appended_silence = SpeechAppendedSilence.MIN
        with synth.synthesize_text_to_stream_async(text).get() as stream:
            size = stream.size
            with DataReader(stream.get_input_stream_at(0)) as reader:
                reader.load_async(size).get()
                audio = bytearray(size)
                reader.read_bytes(audio)
    return bytes(audio)


@TTSRegistry.register("windows")
class WindowsTTSBackend(TTSBackend):
    """Built-in Windows voices, picked per utterance by detected language."""

    backend_id = "windows"

    def __init__(self) -> None:
        self._voices: Optional[List[Dict[str, str]]] = None
        self._warned: set[str] = set()

    def _list_voices(self) -> List[Dict[str, str]]:
        if self._voices is None:
            self._voices = _worker.submit(_winrt_voices).result()
        return self._voices

    def _select_voice(self, language: str, requested: str) -> Dict[str, str]:
        """Pick a voice for *language*, honoring *requested* when it speaks it."""
        voices = self._list_voices()
        if not voices:
            raise RuntimeError("No Windows speech voices are installed")

        matching = [
            voice
            for voice in voices
            if voice["language"].lower().split("-")[0] == language
        ]
        if not matching:
            if language not in self._warned:
                self._warned.add(language)
                logger.warning(
                    "No Windows voice for %r. Add one in Settings > Time & "
                    "language > Speech > Manage voices.",
                    language,
                )
            return voices[0]

        # ``speech.voice_id`` defaults to a Kokoro ID, so an unknown name means
        # "choose automatically" rather than an error.
        wanted = requested.strip().lower()
        for voice in matching:
            if wanted and wanted in voice["name"].lower():
                return voice
        locale = _PREFERRED_LOCALE.get(language, "").lower()
        for voice in matching:
            if voice["language"].lower() == locale:
                return voice
        return matching[0]

    def synthesize(
        self,
        text: str,
        *,
        voice_id: str = "",
        speed: float = 1.0,
        output_format: str = "wav",
    ) -> TTSResult:
        if output_format != "wav":
            raise ValueError("The Windows TTS backend only produces wav audio")

        language = detect_language(text)
        voice = self._select_voice(language, voice_id)
        # Range accepted by SpeechSynthesizerOptions.speaking_rate.
        rate = min(6.0, max(0.5, speed))
        audio = _worker.submit(_winrt_speak, text, voice["id"], rate).result()
        if not audio:
            raise RuntimeError("Windows speech synthesis returned no audio")

        with wave.open(io.BytesIO(audio)) as wav:
            sample_rate = wav.getframerate()
            duration = wav.getnframes() / sample_rate
        return TTSResult(
            audio=audio,
            format="wav",
            voice_id=voice["name"],
            sample_rate=sample_rate,
            duration_seconds=duration,
            metadata={"backend": "windows", "language": language},
        )

    def available_voices(self) -> List[str]:
        return [f"{v['name']} ({v['language']})" for v in self._list_voices()]

    def health(self) -> bool:
        return (
            sys.platform == "win32"
            and importlib.util.find_spec("winrt") is not None
            and importlib.util.find_spec("winrt.windows.media.speechsynthesis")
            is not None
        )


__all__ = ["WindowsTTSBackend", "detect_language"]
