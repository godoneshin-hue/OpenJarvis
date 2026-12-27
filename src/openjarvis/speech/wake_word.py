"""Hands-free input: wait for a spoken wake word, then return the request.

Every utterance is transcribed by the configured speech-to-text backend, so
callers must make sure that backend is local.
"""

from __future__ import annotations

import re
import time
from typing import Callable, Optional

from openjarvis.speech.voice_io import Microphone, play_chime

# How Whisper writes a spoken "hey", depending on the language it detects.
_SPELLINGS = {
    "hey": ("hey", "hei", "헤이", "해이", "ヘイ", "へい", "嘿"),
}
_WAKE_SILENCE_SECONDS = 0.6
# A clip this short (pre-roll and trailing silence included) may be a lone word.
_LONE_WORD_WAV_BYTES = 3 * 32000
_REQUEST_SILENCE_SECONDS = 0.9
# The longer trailing silence of a request leaves the same room for one word.
_REPEATED_WAKE_WAV_BYTES = int(2.0 * 32000)
_REQUEST_START_SECONDS = 10.0
_REQUEST_MAX_SECONDS = 20.0


def match_wake_word(text: str, wake_word: str) -> Optional[str]:
    """Return what follows *wake_word* at the start of *text*, else ``None``."""
    word = wake_word.strip().lower()
    spellings = "|".join(re.escape(s) for s in _SPELLINGS.get(word, (word,)))
    match = re.match(rf"\W*(?:(?:{spellings})(?!\w)\W*)+", text, re.IGNORECASE)
    return text[match.end() :].strip() if match else None


def wait_for_request(
    transcribe: Callable[[bytes, bool], str],
    wake_word: str,
    *,
    awake: bool = False,
    on_wake: Callable[[], None] = lambda: None,
    acknowledge: Optional[Callable[[], None]] = None,
    ask_again: Optional[Callable[[], None]] = None,
    report: Callable[[str], None] = lambda message: None,
) -> str:
    """Block until the wake word and a request are heard; return the request.

    *transcribe* takes WAV audio and whether to expect just the wake word. A plain
    transcription of a single short word is often wrong.

    *acknowledge* tells the user to speak; a tone by default.

    *ask_again* tells the user that the request was not understood; it is then
    listened for once more. *report* gets progress messages for a log.

    With *awake* the first request needs no wake word. Speech without the wake
    word is discarded.
    """
    missed = False
    with Microphone() as mic:
        while True:
            if not awake:
                missed = False
                heard = mic.utterance(silence_seconds=_WAKE_SILENCE_SECONDS)
                assert heard is not None  # only a start_timeout returns None
                maybe_lone = len(heard) <= _LONE_WORD_WAV_BYTES
                request = match_wake_word(transcribe(heard, maybe_lone), wake_word)
                if request and maybe_lone:
                    # Right about the wake word, not about the words after it.
                    text = transcribe(heard, False)
                    request = match_wake_word(text, wake_word) or ""
                if request is None:
                    continue
                if request:
                    return request
            awake = False
            on_wake()
            # Someone who kept talking while the wake word was transcribed must
            # not lose words to the answer.
            if not mic.speech_pending():
                (ask_again if missed and ask_again else acknowledge or play_chime)()
                mic.clear()
            heard = mic.utterance(
                silence_seconds=_REQUEST_SILENCE_SECONDS,
                start_timeout=_REQUEST_START_SECONDS,
                max_seconds=_REQUEST_MAX_SECONDS,
            )
            if heard is None:
                report(f"Heard nothing (loudest: {mic.loudest:.0f}).")
                awake = missed = ask_again is not None and not missed
                continue
            report(f"Heard {len(heard) / 32000:.0f} seconds. Recognizing…")
            # People call again when they did not notice a reaction. That is not
            # a request: answer with the chime instead of going back to sleep.
            if (
                len(heard) <= _REPEATED_WAKE_WAV_BYTES
                and match_wake_word(transcribe(heard, True), wake_word) == ""
            ):
                awake = True
                continue
            started = time.monotonic()
            text = transcribe(heard, False)
            report(f"Recognized in {time.monotonic() - started:.1f} s.")
            request = match_wake_word(text, wake_word)
            if request is None:
                request = text
            if request:
                return request
            if text:  # just the wake word
                awake = True
                continue
            report("No words recognized.")
            awake = missed = ask_again is not None and not missed


__all__ = ["match_wake_word", "wait_for_request"]
