"""Windows built-in TTS backend: free, offline, no API key.

Drives the voices that ship with Windows through Windows PowerShell 5.1, so it
adds no Python dependency. The voice is chosen per call from the script of the
text (Korean, Japanese, otherwise English), which lets one conversation switch
languages. Missing voices can be added in Settings > Time & language > Speech.
"""

from __future__ import annotations

import logging
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unicodedata
from pathlib import Path
from typing import Dict, List

from openjarvis.core.registry import TTSRegistry
from openjarvis.speech.tts import TTSBackend, TTSResult

logger = logging.getLogger(__name__)

_TIMEOUT_SECONDS = 60
_EXIT_NO_VOICE = 3

_HANGUL = re.compile(r"[\u1100-\u11ff\u3130-\u318f\uac00-\ud7af]")
_KANA_OR_KANJI = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff]")
_MARKDOWN = re.compile(r"[*_`#~|>]+")

# Passed as a single -Command argument, so it must not contain double quotes.
# Inputs arrive through environment variables and a UTF-8 file, never by
# interpolation: the text being spoken is model output.
#
# WinRT is tried first because it sees every installed voice; the older
# System.Speech API only sees "Desktop" voices but works where WinRT does not.
_PRELUDE = r"""
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
[Console]::OutputEncoding = New-Object System.Text.UTF8Encoding $false
function Open-WinRT {
  Add-Type -AssemblyName System.Runtime.WindowsRuntime
  $null = [Windows.Media.SpeechSynthesis.SpeechSynthesizer, Windows.Media.SpeechSynthesis, ContentType=WindowsRuntime]
  $null = [Windows.Media.SpeechSynthesis.SpeechSynthesisStream, Windows.Media.SpeechSynthesis, ContentType=WindowsRuntime]
  $null = [Windows.Storage.Streams.DataReader, Windows.Storage.Streams, ContentType=WindowsRuntime]
}
function Open-Sapi {
  Add-Type -AssemblyName System.Speech
  New-Object System.Speech.Synthesis.SpeechSynthesizer
}
"""  # noqa: E501

_SYNTH_SCRIPT = (
    _PRELUDE
    + r"""
$text = [System.IO.File]::ReadAllText($env:OJ_TTS_TEXT, [System.Text.Encoding]::UTF8)
$out = $env:OJ_TTS_OUT
$lang = $env:OJ_TTS_LANG
$want = $env:OJ_TTS_VOICE
$speed = [double]::Parse($env:OJ_TTS_SPEED, [Globalization.CultureInfo]::InvariantCulture)
$winrtError = $null

function Await($operation, $type) {
  $method = [System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {
    $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and
    $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1'
  } | Select-Object -First 1
  $task = $method.MakeGenericMethod($type).Invoke($null, @($operation))
  $task.GetAwaiter().GetResult()
}
function Select-Voice($voices, $nameOf, $langOf) {
  $matching = @($voices | Where-Object { (& $langOf $_) -like ($lang + '-*') })
  if ($want) {
    $named = @($matching | Where-Object {
      (& $nameOf $_).IndexOf($want, [StringComparison]::OrdinalIgnoreCase) -ge 0
    })
    if ($named.Count) { return $named[0] }
  }
  if ($matching.Count) { return $matching[0] }
}

try {
  Open-WinRT
  $all = [Windows.Media.SpeechSynthesis.SpeechSynthesizer]::AllVoices
  $voice = Select-Voice $all { $args[0].DisplayName } { $args[0].Language }
  if ($voice) {
    $synth = New-Object Windows.Media.SpeechSynthesis.SpeechSynthesizer
    $synth.Voice = $voice
    $synth.Options.SpeakingRate = [Math]::Min(6.0, [Math]::Max(0.5, $speed))
    $stream = Await ($synth.SynthesizeTextToStreamAsync($text)) ([Windows.Media.SpeechSynthesis.SpeechSynthesisStream])
    $reader = New-Object Windows.Storage.Streams.DataReader ($stream.GetInputStreamAt(0))
    $null = Await ($reader.LoadAsync([uint32]$stream.Size)) ([uint32])
    $bytes = New-Object byte[] ([int]$stream.Size)
    $reader.ReadBytes($bytes)
    [System.IO.File]::WriteAllBytes($out, $bytes)
    [Console]::Out.Write($voice.DisplayName)
    exit 0
  }
} catch { $winrtError = $_ }

$sapi = Open-Sapi
$all = @($sapi.GetInstalledVoices() | Where-Object { $_.Enabled } | ForEach-Object { $_.VoiceInfo })
$voice = Select-Voice $all { $args[0].Name } { $args[0].Culture.Name }
if (-not $voice) {
  if ($winrtError) { [Console]::Error.Write($winrtError.ToString()) }
  exit 3
}
$sapi.SelectVoice($voice.Name)
# SAPI rate is logarithmic: +10 is about three times as fast as 0.
$rate = [Math]::Round(10 * [Math]::Log([Math]::Max(0.1, $speed)) / [Math]::Log(3))
$sapi.Rate = [int][Math]::Min(10, [Math]::Max(-10, $rate))
$sapi.SetOutputToWaveFile($out)
$sapi.Speak($text)
$sapi.Dispose()
[Console]::Out.Write($voice.Name)
exit 0
"""  # noqa: E501
)

_LIST_SCRIPT = (
    _PRELUDE
    + r"""
$names = @()
try {
  Open-WinRT
  $names += [Windows.Media.SpeechSynthesis.SpeechSynthesizer]::AllVoices | ForEach-Object { $_.DisplayName }
} catch { }
try {
  $names += (Open-Sapi).GetInstalledVoices() | ForEach-Object { $_.VoiceInfo.Name }
} catch { }
$names | Select-Object -Unique | ForEach-Object { [Console]::Out.WriteLine($_) }
exit 0
"""  # noqa: E501
)


def detect_language(text: str) -> str:
    """Return ``ko``, ``ja`` or ``en`` from the script used in *text*.

    Hangul wins over kanji because Korean text may quote hanja; Latin words
    inside a Korean or Japanese sentence do not change its language.
    """
    if _HANGUL.search(text):
        return "ko"
    if _KANA_OR_KANJI.search(text):
        return "ja"
    return "en"


def _speakable(text: str) -> str:
    """Drop Markdown marks and emoji, which the voices would read aloud."""
    text = _MARKDOWN.sub(" ", text)
    text = "".join(
        " " if unicodedata.category(c) in ("So", "Sk", "Cs", "Cc") else c
        for c in text
        if c not in "\u200d\ufe0f"
    )
    text = " ".join(text.split())
    return text if any(c.isalnum() for c in text) else ""


def _powershell() -> str | None:
    """Locate Windows PowerShell 5.1; PowerShell 7 cannot project WinRT types."""
    if sys.platform != "win32":
        return None
    root = os.environ.get("SystemRoot", r"C:\Windows")
    exe = Path(root) / "System32" / "WindowsPowerShell" / "v1.0" / "powershell.exe"
    return str(exe) if exe.is_file() else shutil.which("powershell")


def _run_script(
    script: str, env: Dict[str, str] | None = None
) -> subprocess.CompletedProcess[bytes]:
    exe = _powershell()
    if exe is None:
        raise RuntimeError("windows_tts requires Windows PowerShell")
    return subprocess.run(
        [exe, "-NoLogo", "-NoProfile", "-NonInteractive", "-Command", script],
        env={**os.environ, **(env or {})},
        stdin=subprocess.DEVNULL,
        capture_output=True,
        timeout=_TIMEOUT_SECONDS,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )


@TTSRegistry.register("windows_tts")
class WindowsTTSBackend(TTSBackend):
    """Voices built into Windows, selected by the language of the text."""

    backend_id = "windows_tts"

    def __init__(self) -> None:
        self._warned_languages: set[str] = set()

    def synthesize(
        self,
        text: str,
        *,
        voice_id: str = "",
        speed: float = 1.0,
        output_format: str = "wav",
    ) -> TTSResult:
        """Synthesize *text* to WAV (the only format Windows produces).

        ``voice_id`` is matched against installed voice names and used when it
        speaks the language of the text; otherwise that language's first
        installed voice is used. If none is installed the result has no audio,
        so one unsupported sentence does not disable voice for the session.
        """
        language = detect_language(text)
        spoken = _speakable(text)
        silent = TTSResult(
            audio=b"",
            format="wav",
            voice_id=voice_id,
            metadata={"backend": self.backend_id, "language": language},
        )
        if not spoken:
            return silent

        with tempfile.TemporaryDirectory(prefix="jarvis-tts-") as tmp:
            text_path = Path(tmp) / "text.txt"
            wav_path = Path(tmp) / "speech.wav"
            text_path.write_text(spoken, encoding="utf-8")
            proc = _run_script(
                _SYNTH_SCRIPT,
                {
                    "OJ_TTS_TEXT": str(text_path),
                    "OJ_TTS_OUT": str(wav_path),
                    "OJ_TTS_LANG": language,
                    "OJ_TTS_VOICE": voice_id,
                    "OJ_TTS_SPEED": str(float(speed)),
                },
            )
            error = proc.stderr.decode("utf-8", errors="replace").strip()
            if proc.returncode == _EXIT_NO_VOICE:
                if language not in self._warned_languages:
                    self._warned_languages.add(language)
                    logger.warning(
                        "No Windows voice installed for language %r; add one in "
                        "Settings > Time & language > Speech. %s",
                        language,
                        error,
                    )
                return silent
            if proc.returncode != 0 or not wav_path.is_file():
                raise RuntimeError(
                    f"Windows speech synthesis failed (exit {proc.returncode}): {error}"
                )
            audio = wav_path.read_bytes()

        return TTSResult(
            audio=audio,
            format="wav",
            voice_id=proc.stdout.decode("utf-8", errors="replace").strip(),
            metadata={"backend": self.backend_id, "language": language},
        )

    def available_voices(self) -> List[str]:
        """Return the names of the installed Windows voices."""
        if _powershell() is None:
            return []
        output = _run_script(_LIST_SCRIPT).stdout.decode("utf-8", errors="replace")
        return [line.strip() for line in output.splitlines() if line.strip()]

    def health(self) -> bool:
        """Report whether Windows PowerShell is available to drive the voices."""
        return _powershell() is not None
