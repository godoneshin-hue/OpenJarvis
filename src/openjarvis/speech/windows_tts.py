"""Windows built-in TTS backend: free, offline, and multilingual.

Uses the ``Windows.Media.SpeechSynthesis`` voices that ship with Windows
language packs, through the PowerShell 5.1 included in every Windows install,
so it needs no extra Python packages and no API key.

The language is detected per utterance from its script, so one session can
speak Korean, Japanese, Chinese, and English. Each language needs a voice from
Settings > Time & language > Speech > Manage voices.
"""

from __future__ import annotations

import base64
import io
import json
import logging
import os
import re
import subprocess
import sys
import wave
from pathlib import Path
from typing import Any, Dict, List, Optional

from openjarvis.core.registry import TTSRegistry
from openjarvis.speech.tts import TTSBackend, TTSResult

logger = logging.getLogger(__name__)

_TIMEOUT_SECONDS = 120

# Preferred locale per detected language when several voices are installed.
_PREFERRED_LOCALE = {"ko": "ko-KR", "ja": "ja-JP", "zh": "zh-CN", "en": "en-US"}

_HANGUL = re.compile(r"[\u1100-\u11ff\u3130-\u318f\uac00-\ud7af]")
_KANA = re.compile(r"[\u3041-\u309f\u30a1-\u30fa\u30fc-\u30ff\uff66-\uff9f]")
_HAN = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")
_LATIN_WORD = re.compile(r"[A-Za-z\u00c0-\u024f]+")

# Passed as a ``-Command`` argument, so it must not contain double quotes.
# The request arrives on stdin as base64 JSON: text is never interpolated into
# the script, and the console code page cannot corrupt non-ASCII characters.
_SCRIPT = r"""
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
Add-Type -AssemblyName System.Runtime.WindowsRuntime
$synthType = [Windows.Media.SpeechSynthesis.SpeechSynthesizer, Windows.Media.SpeechSynthesis, ContentType=WindowsRuntime]
$streamType = [Windows.Media.SpeechSynthesis.SpeechSynthesisStream, Windows.Media.SpeechSynthesis, ContentType=WindowsRuntime]
$utf8 = [Text.Encoding]::UTF8
$request = $utf8.GetString([Convert]::FromBase64String([Console]::In.ReadLine())) | ConvertFrom-Json
if ($request.action -eq 'voices') {
    foreach ($voice in $synthType::AllVoices) {
        $fields = @($voice.Id, $voice.DisplayName, $voice.Language) -join [char]9
        [Console]::Out.WriteLine([Convert]::ToBase64String($utf8.GetBytes($fields)))
    }
    exit 0
}
$synth = New-Object Windows.Media.SpeechSynthesis.SpeechSynthesizer
foreach ($voice in $synthType::AllVoices) {
    if ($voice.Id -eq $request.voice) { $synth.Voice = $voice }
}
$synth.Options.SpeakingRate = [double]$request.speed
$asTask = @([System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {
    $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and
    $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1'
})[0]
$operation = $synth.SynthesizeTextToStreamAsync([string]$request.text)
$task = $asTask.MakeGenericMethod($streamType).Invoke($null, @($operation))
$task.Wait()
$reader = [System.IO.WindowsRuntimeStreamExtensions]::AsStreamForRead($task.Result)
$buffer = New-Object System.IO.MemoryStream
$reader.CopyTo($buffer)
[Console]::Out.WriteLine([Convert]::ToBase64String($buffer.ToArray()))
"""  # noqa: E501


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


def _powershell_path() -> Path:
    root = os.environ.get("SystemRoot", r"C:\Windows")
    return Path(root, "System32", "WindowsPowerShell", "v1.0", "powershell.exe")


def _run_powershell(request: Dict[str, Any]) -> List[bytes]:
    """Run the synthesis script and return its base64-decoded output lines."""
    payload = base64.b64encode(json.dumps(request).encode("utf-8")).decode("ascii")
    try:
        proc = subprocess.run(
            [
                str(_powershell_path()),
                "-NoProfile",
                "-NonInteractive",
                "-Command",
                _SCRIPT,
            ],
            input=(payload + "\n").encode("ascii"),
            capture_output=True,
            timeout=_TIMEOUT_SECONDS,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise RuntimeError(f"Windows speech synthesis failed to run: {exc}") from exc
    if proc.returncode != 0:
        detail = proc.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"Windows speech synthesis failed: {detail[:500]}")
    return [base64.b64decode(line) for line in proc.stdout.split()]


@TTSRegistry.register("windows")
class WindowsTTSBackend(TTSBackend):
    """Built-in Windows voices, picked per utterance by detected language."""

    backend_id = "windows"

    def __init__(self) -> None:
        self._voices: Optional[List[Dict[str, str]]] = None
        self._warned: set[str] = set()

    def _list_voices(self) -> List[Dict[str, str]]:
        if self._voices is None:
            voices = []
            for line in _run_powershell({"action": "voices"}):
                voice_id, name, language = line.decode("utf-8").split("\t")
                voices.append({"id": voice_id, "name": name, "language": language})
            self._voices = voices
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
        output = _run_powershell(
            {
                "action": "speak",
                "text": text,
                "voice": voice["id"],
                # Range accepted by SpeechSynthesizerOptions.SpeakingRate.
                "speed": min(6.0, max(0.5, speed)),
            }
        )
        if not output or not output[0]:
            raise RuntimeError("Windows speech synthesis returned no audio")

        audio = output[0]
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
        return sys.platform == "win32" and _powershell_path().is_file()


__all__ = ["WindowsTTSBackend", "detect_language"]
