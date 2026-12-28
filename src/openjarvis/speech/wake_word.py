"""Hands-free input: wait for a spoken wake word, then return the request.

Every utterance is transcribed by the configured speech-to-text backend, so
callers must make sure that backend is local.
"""

from __future__ import annotations

import re
import time
from typing import TYPE_CHECKING, Callable, Optional

from openjarvis.speech.voice_io import Microphone, play_chime

if TYPE_CHECKING:
    from openjarvis.speech.own_voice import OwnVoice

# How Whisper writes the spoken word, depending on the language it detects.
# These are regular expressions.
_SPELLINGS = {
    "hey": ("hey", "hei", "헤이", "해이", "ヘイ", "へい", "嘿"),
    "computer": (
        *(r"computer(?:y|ya)?", r"[컴캄콤껌]\s?[퓨푸피]\s?[터타더러]"),
        *("コンピューター?", "电脑", "電腦"),
    ),
}
# What Korean and Japanese add to a name to call somebody.
_CALLING = r"\s?(?:야|아|씨|님|さん)?"
_WAKE_SILENCE_SECONDS = 0.6
_SILENT_MICROPHONE_SECONDS = 20.0
# With other people talking there may be no pause, so look at pieces of this length.
_WAKE_MAX_SECONDS = 6.0
_QUIET_WAKE_MAX_SECONDS = 30.0
# A clip this short (pre-roll and trailing silence included) may be a lone word.
_LONE_WORD_WAV_BYTES = 3 * 32000
_ROOM_FOR_MORE_WAV_BYTES = 2 * 32000
_REQUEST_SILENCE_SECONDS = 0.9
# The longer trailing silence of a request leaves the same room for one word.
_REPEATED_WAKE_WAV_BYTES = int(2.0 * 32000)
_REQUEST_START_SECONDS = 10.0
_REQUEST_MAX_SECONDS = 20.0
_NOISY_REQUEST_MAX_SECONDS = 12.0


def match_wake_word(
    text: str, wake_word: str, *, anywhere: bool = False, lone: bool = False
) -> Optional[str]:
    """Return what follows *wake_word* at the start of *text*, else ``None``.

    With *anywhere*, other words may come first, as when others are talking. What
    follows is then dropped (``""``): it may be their conversation, not a request.
    With *lone*, for a short clip, up to two words may precede it: "um, computer".
    """
    word = wake_word.strip().lower()
    spellings = "|".join(_SPELLINGS.get(word, (re.escape(word),)))
    called = rf"(?:{spellings}){_CALLING}(?!\w)"
    match = re.match(rf"\W*(?:{called}\W*)+", text, re.IGNORECASE)
    if match is None and (anywhere or lone):
        pattern = rf"\W*(?:\w+\W+){{1,2}}{called}\W*$"
        if anywhere:
            pattern = rf".*(?<!\w){called}"
        found = re.match(pattern, text, re.IGNORECASE | re.DOTALL)
        return "" if found else None
    return text[match.end() :].strip() if match else None


def wait_for_request(
    transcribe: Callable[[bytes, bool], str],
    wake_word: str,
    *,
    awake: bool = False,
    on_sleep: Callable[[], None] = lambda: None,
    on_wake: Callable[[], None] = lambda: None,
    acknowledge: Optional[Callable[[], None]] = None,
    on_request: Callable[[], None] = lambda: None,
    ask_again: Optional[Callable[[], None]] = None,
    report: Callable[[str], None] = lambda message: None,
    detect_speech: Optional[Callable[[bytes], float]] = None,
    own_voice: Optional[OwnVoice] = None,
) -> str:
    """Block until the wake word and a request are heard; return the request.

    *transcribe* takes WAV audio and whether to expect just the wake word. A plain
    transcription of a single short word is often wrong.

    *on_sleep* and *on_wake* are called when it starts to wait for the wake word
    and when it hears it.

    *acknowledge* tells the user to speak; a tone by default. *on_request* is
    called when the request came in the same breath as the wake word.

    *ask_again* tells the user that the request was not understood; it is then
    listened for once more. *report* gets progress messages for a log.
    *detect_speech* tells voices from other sound; see :class:`Microphone`.

    With *own_voice*, requests of anybody else are ignored. Anybody can say the wake
    word, which is too short to tell for sure who said it.

    With *awake* the first request needs no wake word. Speech without the wake
    word is discarded, and never reported.
    """
    missed = silent = False
    with Microphone(detect_speech=detect_speech) as mic:
        while True:
            if not awake:
                missed = False
                on_sleep()
                mic.catch_up()
                heard = mic.utterance(
                    silence_seconds=_WAKE_SILENCE_SECONDS,
                    max_seconds=(
                        _WAKE_MAX_SECONDS if mic.busy else _QUIET_WAKE_MAX_SECONDS
                    ),
                    start_timeout=_SILENT_MICROPHONE_SECONDS,
                )
                if heard is None:
                    if mic.loudest < 1 and not silent:
                        silent = True
                        report(
                            "The microphone sends only silence. Is it muted, or "
                            "blocked in the privacy settings?"
                        )
                    continue
                maybe_lone = len(heard) <= _LONE_WORD_WAV_BYTES
                text = transcribe(heard, maybe_lone)
                request = match_wake_word(
                    text, wake_word, anywhere=mic.busy, lone=maybe_lone
                )
                has_more = maybe_lone and len(heard) > _ROOM_FOR_MORE_WAV_BYTES
                if (request and maybe_lone) or (request is None and has_more):
                    # The hint is right about a lone word, not about what follows
                    # it, and misses the word before a request in Korean.
                    text = transcribe(heard, False)
                    plain = match_wake_word(
                        text, wake_word, anywhere=mic.busy, lone=True
                    )
                    # Without a request, the word is one that only sounds like it.
                    request = plain or ("" if request else None)
                if request is None:
                    continue  # not even for the log: it was not for us
                # If it may have been somebody else, listen for the user's voice.
                if request and (own_voice is None or own_voice.may_say(heard[44:])):
                    on_request()
                    return request
            awake = False
            on_wake()
            # Always, even over other sound: silence looks like not being heard.
            (ask_again if missed and ask_again else acknowledge or play_chime)()
            mic.clear()  # including the answer itself
            if own_voice is None:
                heard = mic.utterance(
                    silence_seconds=_REQUEST_SILENCE_SECONDS,
                    start_timeout=_REQUEST_START_SECONDS,
                    max_seconds=(
                        _NOISY_REQUEST_MAX_SECONDS if mic.busy else _REQUEST_MAX_SECONDS
                    ),
                )
            else:
                heard = mic.utterance_by(
                    own_voice.speaks,
                    silence_seconds=_REQUEST_SILENCE_SECONDS,
                    start_timeout=_REQUEST_START_SECONDS,
                    max_seconds=_REQUEST_MAX_SECONDS,
                )
                if heard is None and mic.loudest > mic.threshold:
                    report("Heard somebody, but not your voice.")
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
