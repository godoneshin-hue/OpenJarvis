"""Voice input/output helpers for the interactive chat session."""

from __future__ import annotations

import logging
import queue
import re
import threading
import time
from typing import Any, Optional

from rich.markup import escape

logger = logging.getLogger(__name__)

VOICE_EXIT = object()

# Replies are spoken sentence by sentence so playback can start after the
# first chunk is synthesized instead of after the whole reply. Fragments
# shorter than this are merged into the next one ("Sim, senhor." alone would
# add a pause for little gain).
_SENTENCE_BREAK = re.compile(r"(?<=[.!?…])\s+")
_MIN_SPEECH_CHUNK_CHARS = 20
_MIC_RETRY_SECONDS = 5
_ALARM_REPEATS = 5

# A yes must be the whole answer: "네, 아니 잠깐만" is not one.
_YES = re.compile(
    r"(?:응|네|넵|예|그래|맞아|맞아요|좋아|좋아요|오케이|ok|okay|yes|yeah|sure|please"
    r"|はい|うん|ええ|お願いします)*"
    r"(?:(?:그렇게)?보내(?:줘|줘요|주세요|요|도돼)?|send(?:it)?|送って(?:ください)?)?"
)
_NO = re.compile(r"아니|안\s?돼|지\s?마|취소|\bno\b|cancel|don.?t|いいえ|やめ", re.I)
_CONFIRM_START_SECONDS = 8.0
_CONFIRM_SILENCE_SECONDS = 1.0
_CONFIRM_MAX_SECONDS = 6.0
_confirm_lock = threading.Lock()

# Only local backends are warmed up with a real synthesis: for API backends
# it would be a billed request the user never asked for.
_LOCAL_TTS_BACKENDS = frozenset({"kokoro", "windows"})

# Backend selection is shared with the API server and lives in
# openjarvis.speech._tts_discovery. Importing that at module level would pull
# the whole speech stack -- numpy included -- into every `jarvis` invocation,
# which tests/cli/test_cli.py guards against, so these aliases resolve lazily.
_LAZY_TTS_NAMES = {
    "_TTS_BACKEND_ORDER": "TTS_BACKEND_ORDER",
    "_BACKEND_DEFAULT_VOICE": "BACKEND_DEFAULT_VOICE",
}


def __getattr__(name: str) -> Any:
    target = _LAZY_TTS_NAMES.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from openjarvis.speech import _tts_discovery

    return getattr(_tts_discovery, target)


def _terminal_safe_text(value: object) -> str:
    """Remove terminal controls and escape Rich markup from dynamic text."""
    printable = "".join(
        char for char in str(value) if char in ("\n", "\t") or char.isprintable()
    )
    return escape(printable)


class VoiceSession:
    """Cache healthy speech backends for one interactive chat session."""

    def __init__(self, config: object | None = None) -> None:
        self._config = config
        self._stt_resolved = False
        self._stt_backend: Any = None
        self._tts_backend: Any = None
        self._tts_attempted: set[str] = set()
        self._voice_prefs: tuple[str, str, float] | None = None
        self._voice_warned: set[str] = set()
        self._wake_reply: Any = None
        self._acknowledging: threading.Thread | None = None
        # Held while a backend is resolved or warmed up, so a turn that starts
        # mid warm-up waits for the loaded model instead of loading a second copy.
        self._stt_lock = threading.RLock()
        self._tts_lock = threading.RLock()
        self._synthesis_lock = threading.Lock()

    def _synthesize(
        self,
        backend: Any,
        text: str,
        synth_kwargs: dict[str, Any],
        *,
        cancel_event: threading.Event | None = None,
    ) -> Any:
        """Serialize generation across replies and cancel work waiting for a slot."""
        while True:
            if cancel_event is not None and cancel_event.is_set():
                raise RuntimeError("Speech synthesis cancelled")
            if self._synthesis_lock.acquire(timeout=0.05):
                break
        try:
            if cancel_event is not None and cancel_event.is_set():
                raise RuntimeError("Speech synthesis cancelled")
            return backend.synthesize(text, **synth_kwargs)
        finally:
            self._synthesis_lock.release()

    def warm_up(self) -> None:
        """Load the STT and TTS models in a background thread.

        Both load lazily on first use, which on CPU adds tens of seconds to
        the first voice turn. Failures are only logged here; the real call
        reports them to the user.
        """
        threading.Thread(
            target=self.load_models, name="voice-warmup", daemon=True
        ).start()

    def load_models(self) -> None:
        """Load the STT and TTS models now, logging failures only."""
        with self._stt_lock:
            try:
                ensure_model = getattr(self.get_stt_backend(), "_ensure_model", None)
                if callable(ensure_model):
                    ensure_model()
            except Exception:
                logger.debug("STT warm-up failed", exc_info=True)
        with self._tts_lock:
            try:
                backend = self.get_tts_backend()
                if getattr(backend, "backend_id", "") in _LOCAL_TTS_BACKENDS:
                    # A short synthesis also loads the language pipeline and
                    # voice tensor, not just the shared model.
                    self._synthesize(backend, "Ok.", self.synth_kwargs_for(backend))
            except Exception:
                logger.debug("TTS warm-up failed", exc_info=True)

    def wake_reply(self) -> Any:
        """Return the synthesized ``speech.wake_reply``, or None to play a tone."""
        if self._wake_reply is None:
            from openjarvis.core.config import load_config

            config = self._config if self._config is not None else load_config()
            text = (getattr(config.speech, "wake_reply", "") or "").strip()
            backend = self.get_tts_backend() if text else None
            if backend is None:
                return None
            self._wake_reply = self._synthesize(
                backend, text, self.synth_kwargs_for(backend)
            )
        return self._wake_reply

    def acknowledge_wake(self) -> None:
        """Answer the wake word with the configured reply, or with a tone."""
        from openjarvis.speech.voice_io import play_chime, play_wav

        try:
            reply = self.wake_reply()
        except Exception:
            logger.warning("Could not speak the wake reply", exc_info=True)
            reply = None
        if reply is None:
            play_chime()
        else:
            play_wav(reply.audio, sample_rate=reply.sample_rate, lead_in=0.15)

    def acknowledge_request(self) -> None:
        """Answer the wake word while the request is already being worked on."""
        self._acknowledging = threading.Thread(
            target=self.acknowledge_wake, name="wake-reply", daemon=True
        )
        self._acknowledging.start()

    def finish_acknowledging(self) -> None:
        """Wait for that answer, which other playback would cut off."""
        if self._acknowledging is not None:
            self._acknowledging.join(timeout=5)
            self._acknowledging = None

    def ring_alarm(self, text: str, stop: threading.Event) -> None:
        """Ring and say *text* a few times, until *stop* is set."""
        from openjarvis.speech.voice_io import play_alarm

        speech = self._alarm_speech(text)
        for _ in range(_ALARM_REPEATS):
            play_alarm(speech)
            if stop.wait(1):
                return

    def announce(self, text: str) -> None:
        """Say *text* once without being asked, after two short tones."""
        from openjarvis.speech.character_window import bring_to_front
        from openjarvis.speech.voice_io import play_alarm

        speech = self._alarm_speech(text)
        bring_to_front()
        play_alarm(speech, beeps=2)

    def _alarm_speech(self, text: str) -> bytes | None:
        try:
            backend = self.get_tts_backend()
            if backend is not None:
                kwargs = self.synth_kwargs_for(backend)
                return self._synthesize(backend, text, kwargs).audio
        except Exception:
            logger.warning("Could not speak the alarm", exc_info=True)
        return None

    def get_stt_backend(self) -> Any:
        """Resolve and health-check STT once, then reuse the loaded backend."""
        with self._stt_lock:
            if not self._stt_resolved:
                from openjarvis.core.config import load_config
                from openjarvis.speech._discovery import get_speech_backend

                config = self._config if self._config is not None else load_config()
                self._stt_backend = get_speech_backend(config)
                self._stt_resolved = True
            return self._stt_backend

    def get_stt_language(self) -> Optional[str]:
        """Return the configured ``speech.language``, or None to auto-detect."""
        from openjarvis.core.config import load_config

        config = self._config if self._config is not None else load_config()
        language = (getattr(config.speech, "language", "") or "").strip()
        backend_id = getattr(self.get_stt_backend(), "backend_id", "")
        if "," in language and backend_id != "faster-whisper":
            return None  # other backends take one language or detect it
        return language or None

    def get_tts_backend(self) -> Any:
        """Return a cached healthy TTS backend, falling through once per key."""
        with self._tts_lock:
            if self._tts_backend is not None:
                return self._tts_backend

            from openjarvis.speech._tts_discovery import get_tts_backend

            preferred, _, _ = self.get_voice_preferences()
            self._tts_backend = get_tts_backend(
                preferred, attempted=self._tts_attempted
            )
            return self._tts_backend

    def synth_kwargs_for(self, backend: Any, console: Any = None) -> dict[str, Any]:
        """Keyword arguments for ``backend.synthesize`` from the voice config."""
        voice_id, speed = self.voice_for_backend(backend, console)
        synth_kwargs: dict[str, Any] = {"output_format": "wav", "speed": speed}
        if voice_id:
            synth_kwargs["voice_id"] = voice_id
        return synth_kwargs

    def get_voice_preferences(self) -> tuple[str, str, float]:
        """Resolve configured (tts_backend, voice_id, speed), cached per session."""
        if self._voice_prefs is None:
            from openjarvis.core.config import load_config
            from openjarvis.speech._tts_discovery import voice_preferences

            config = self._config if self._config is not None else load_config()
            self._voice_prefs = voice_preferences(config)
        return self._voice_prefs

    def voice_for_backend(self, backend: Any, console: Any = None) -> tuple[str, float]:
        """Return the voice ID valid for ``backend``, plus the configured speed.

        Voice IDs are not portable across backends, so the configured
        ``speech.voice_id`` is honored only when ``backend`` is the configured
        ``speech.tts_backend``. Otherwise the fallback backend's own default is
        used and the substitution is reported once per session.
        """
        want_backend, voice_id, speed = self.get_voice_preferences()
        active = getattr(backend, "backend_id", "") or ""
        if active == want_backend:
            return voice_id, speed

        from openjarvis.speech._tts_discovery import default_voice_for

        substitute = default_voice_for(active)
        if console is not None and active not in self._voice_warned:
            self._voice_warned.add(active)
            console.print(
                f"[dim yellow]Voice: {want_backend!r} unavailable — using "
                f"{active!r} with its default voice "
                f"({substitute or 'backend default'}).[/dim yellow]"
            )
        return substitute, speed

    def discard_tts_backend(self) -> None:
        """Forget a backend that failed synthesis and allow the next fallback."""
        self._tts_backend = None


_FAILURE_REPLIES = {
    "ko": "지금은 대답할 수 없어요. 잠시 후에 다시 말해 주세요.",
    "ja": "今は答えられません。少し後でもう一度話してください。",
    "en": "I can't answer right now. Please try again in a moment.",
}


def failure_reply(user_input: str) -> str:
    """Return a spoken apology in the language of *user_input*.

    Hands-free there is no screen, so an unreported error looks like being ignored.
    """
    from openjarvis.speech.windows_tts import detect_language

    return _FAILURE_REPLIES.get(detect_language(user_input), _FAILURE_REPLIES["en"])


_LANGUAGE_NAMES = {"ko": "Korean", "ja": "Japanese", "zh": "Chinese", "en": "English"}


def hands_free_prompt(wake_word: str) -> str:
    """Return instructions for an assistant that is called by *wake_word*."""
    name = wake_word.capitalize()
    return (
        f"Your name is {name}, whatever other name these instructions give you. "
        "You are spoken to, and your replies are read aloud: keep them short, "
        "without lists or links. Always reply in the language of the user's latest "
        "message, even if earlier messages, memories, or search results are in "
        "another language."
    )


def reply_language_note(user_input: str, spoken: str | None = None) -> str:
    """Tell the model which language *user_input* is in.

    *spoken* lists the languages the user speaks, as in ``speech.language``.
    """
    from openjarvis.speech.windows_tts import detect_language

    code = detect_language(user_input)
    if code == "zh" and "ja" in (spoken or "") and "zh" not in (spoken or ""):
        code = "ja"  # a short Japanese sentence can be all kanji
    language = _LANGUAGE_NAMES[code]
    return (
        f"The user's latest message is in {language}. Reply in {language}, unless "
        "they ask for another language or a translation."
    )


# The whole request must match: "turn it off" alone could mean the music, and
# stopping by mistake leaves nobody to call.
_STOP_LISTENING = re.compile(
    r"(?:이제|그럼)?(?:대화|듣기)(?:를|을|는|은)?(?:이제)?"
    r"(?:그만|종료|끝|끝내|멈춰|중지)(?:하자|할게|할래|해?(?:줘|줄래)|해|자|죠)?(?:요)?"
    r"|(?:이제)?그만들어(?:줘)?(?:요)?"
    r"|(?:please)?(?:stoplistening|end(?:the|this)?conversation)(?:please|now)?"
    r"|(?:会話|聞き取り)を?(?:終了|終わり|終わって|やめて)(?:して)?(?:ください)?"
)
_GOODBYE = {
    "ko": "네, 이제 그만 들을게요.",
    "ja": "はい、聞き取りを終了します。",
    "en": "Okay, I'll stop listening.",
}


def stop_reply(user_input: str) -> str | None:
    """Return a goodbye if *user_input* asks to stop listening, else None."""
    from openjarvis.speech.windows_tts import detect_language

    if not _STOP_LISTENING.fullmatch(re.sub(r"[\W_]+", "", user_input).lower()):
        return None
    code = detect_language(user_input)
    return _GOODBYE["ja" if code == "zh" else code]


_ASK_AGAIN = {
    "ko": "잘 못 들었어요. 다시 말해 주세요.",
    "ja": "聞き取れませんでした。もう一度お願いします。",
    "en": "I didn't catch that. Please say it again.",
}


def read_voice_input(console: Any, session: VoiceSession) -> Optional[str] | object:
    """Accept a typed command/message, or record after an empty submission."""
    try:
        typed = input("You> [type, or press Enter to speak] ")
    except (EOFError, KeyboardInterrupt):
        return VOICE_EXIT
    typed = typed.strip()
    return typed if typed else record_voice(console, session)


def record_voice(
    console: Any,
    session: VoiceSession | None = None,
) -> Optional[str] | object:
    """Record from mic, transcribe, and return text or a loop sentinel."""
    from openjarvis.speech.voice_io import record_until_silence

    active_session = session or VoiceSession()
    backend = active_session.get_stt_backend()
    if backend is None:
        console.print(
            "[red]No speech-to-text backend available. "
            "Install the voice dependencies with: "
            "pip install 'OpenJarvis[speech]', or configure a healthy "
            "OpenAI/Deepgram backend.[/red]"
        )
        return VOICE_EXIT

    console.print("[dim cyan]Listening… (speak now, stops on silence)[/dim cyan]")
    try:
        audio_bytes = record_until_silence()
    except KeyboardInterrupt:
        return VOICE_EXIT
    except Exception as exc:
        # PortAudio failures are regular Exceptions (and can surface as
        # OSError), so report them without letting terminal control sequences
        # through. SystemExit deliberately continues to propagate, while
        # Ctrl-C maps to the chat loop's graceful-exit sentinel above.
        console.print(f"[red]Mic error: {_terminal_safe_text(exc)}[/red]")
        return VOICE_EXIT

    console.print("[dim]Transcribing…[/dim]")
    try:
        result = backend.transcribe(
            audio_bytes, format="wav", language=active_session.get_stt_language()
        )
        text = result.text.strip()
        if text:
            console.print(f"[bold]You (voice):[/bold] {_terminal_safe_text(text)}")
            return text
        console.print("[dim]Nothing heard — try again.[/dim]")
        return None
    except Exception as exc:
        console.print(f"[red]Transcription error: {_terminal_safe_text(exc)}[/red]")
        return None


# Shorter wake words are often not recognized without a hint.
_CONFIRMED_LETTERS = 6


def transcribe_wake_word(
    backend: Any, audio: bytes, wake_word: str, spoken: str | None = None
) -> str:
    """Transcribe a short clip that may be just *wake_word*.

    The hint finds a lone "hey" that plain transcription hears as "Okay" or
    "Pay". The price is finding it in words that sound alike. So a longer word has
    to be recognized without the hint, too. A request after it is in the first of
    the *spoken* languages, but in Korean, "compass" alone would become "computer".
    """
    from openjarvis.speech.wake_word import match_wake_word

    language = "en" if wake_word.isascii() else None
    result = backend.transcribe(
        audio, format="wav", language=language, hotwords=wake_word, quick=True
    )
    text = result.text.strip()
    request = match_wake_word(text, wake_word, anywhere=True)
    if request is None or len(wake_word.strip()) < _CONFIRMED_LETTERS:
        return text
    main = (spoken or "en").split(",")[0].strip()
    # The same sound as before: this reuses most of the work.
    plain = backend.transcribe(
        audio,
        format="wav",
        language=main if request else language or main,
        vad_filter=True,
        quick=True,
    ).text.strip()
    confirmed = match_wake_word(plain, wake_word, anywhere=True) is not None
    return text if confirmed else plain


def read_wake_input(
    console: Any, session: VoiceSession, wake_word: str, *, awake: bool = False
) -> str | object:
    """Wait hands-free for *wake_word* and return the request spoken after it."""
    from openjarvis.speech import character
    from openjarvis.speech.own_voice import own_voice
    from openjarvis.speech.voice_io import speech_detector
    from openjarvis.speech.wake_word import wait_for_request

    backend = session.get_stt_backend()
    # Everything said near the microphone is transcribed while waiting, so it
    # must never leave the machine.
    if getattr(backend, "backend_id", "") != "faster-whisper":
        console.print(
            "[red]Wake word listening needs local speech recognition. Install it "
            "with: uv sync --extra desktop[/red]"
        )
        return VOICE_EXIT

    def transcribe(audio: bytes, expect_wake_word: bool) -> str:
        if expect_wake_word:
            return transcribe_wake_word(
                backend, audio, wake_word, session.get_stt_language()
            )
        result = backend.transcribe(
            audio, format="wav", language=session.get_stt_language(), quick=True
        )
        return result.text.strip()

    def wake() -> None:
        character.show("listening")
        console.print("[dim cyan]Listening…[/dim cyan]")

    def ask_again() -> None:
        language = (session.get_stt_language() or "en").split(",")[0].strip()
        question = _ASK_AGAIN.get(language, _ASK_AGAIN["en"])
        speak(question, console, session, state="confused")
        character.show("listening")

    if not awake:
        console.print(f"[dim cyan]Say {_terminal_safe_text(wake_word)!r}…[/dim cyan]")
    while True:
        try:
            text = wait_for_request(
                transcribe,
                wake_word,
                awake=awake,
                on_sleep=lambda: character.show("idle"),
                on_wake=wake,
                acknowledge=session.acknowledge_wake,
                on_request=session.acknowledge_request,
                ask_again=ask_again,
                report=lambda message: console.print(f"[dim]{message}[/dim]"),
                detect_speech=speech_detector(),
                own_voice=own_voice(),
            )
        except KeyboardInterrupt:
            return VOICE_EXIT
        except Exception as exc:
            # A headset being unplugged must not end a background listener.
            character.show("confused")
            console.print(
                f"[red]Voice input error: {_terminal_safe_text(exc)}. Retrying…[/red]"
            )
            try:
                time.sleep(_MIC_RETRY_SECONDS)
            except KeyboardInterrupt:
                return VOICE_EXIT
            continue
        character.show("thinking")
        console.print(f"[bold]You (voice):[/bold] {_terminal_safe_text(text)}")
        return text


def _is_yes(answer: str) -> bool:
    compact = re.sub(r"[\W_]+", "", answer).lower()
    return bool(compact) and _YES.fullmatch(compact) is not None


def confirm_by_voice(question: str, console: Any, session: VoiceSession) -> bool:
    """Ask *question* aloud; return True only for a clear spoken yes."""
    from openjarvis.speech import character
    from openjarvis.speech.own_voice import own_voice
    from openjarvis.speech.voice_io import Microphone, speech_detector
    from openjarvis.speech.windows_tts import detect_language

    hint = {
        "ko": "보내려면, 응 보내줘, 라고 말해 주세요.",
        "ja": "よければ、はい、と言ってください。",
    }.get(detect_language(question), "Say yes to go ahead.")
    # Two tool calls at once must not ask over each other.
    with _confirm_lock:
        prompt = f"{question}\n{hint}"
        for _ in range(2):
            console.print(f"[yellow]{_terminal_safe_text(prompt)}[/yellow]")
            speak(prompt, console, session)
            character.show("listening")
            # Opened after speaking, so it does not hear the question.
            with Microphone(detect_speech=speech_detector()) as mic:
                if (voice := own_voice()) is None:
                    heard = mic.utterance(
                        silence_seconds=_CONFIRM_SILENCE_SECONDS,
                        start_timeout=_CONFIRM_START_SECONDS,
                    )
                else:  # nobody else can agree for the user
                    heard = mic.utterance_by(
                        voice.may_say,
                        silence_seconds=_CONFIRM_SILENCE_SECONDS,
                        start_timeout=_CONFIRM_START_SECONDS,
                        max_seconds=_CONFIRM_MAX_SECONDS,
                    )
            character.show("thinking")
            if heard is None:
                return False
            answer = (
                session.get_stt_backend()
                .transcribe(heard, format="wav", language=session.get_stt_language())
                .text.strip()
            )
            console.print(f"[bold]You (voice):[/bold] {_terminal_safe_text(answer)}")
            if _is_yes(answer):
                return True
            if _NO.search(answer):
                return False
            prompt = hint
        return False


def speak(
    text: str,
    console: Any,
    session: VoiceSession | None = None,
    *,
    state: str = "speaking",
) -> bool:
    """Synthesize and play text, reusing a healthy backend for the session.

    *state* is what the desktop character shows meanwhile.

    Returns True when the user pressed Space to cut the reply off.
    """
    from openjarvis.speech import character
    from openjarvis.speech.interrupt_key import space_interrupt

    if session is not None:
        session.finish_acknowledging()
    character.show(state)
    with space_interrupt() as interrupt:
        _speak(text, console, session, interrupt)
        return interrupt.is_set()


def _speak(
    text: str,
    console: Any,
    session: VoiceSession | None,
    interrupt: threading.Event,
) -> None:
    from openjarvis.speech.voice_io import play_wav

    active_session = session or VoiceSession()

    # Resolved before the loop: a bad config value must surface as a config
    # error, not be swallowed by the per-backend fallback handler below.
    try:
        active_session.get_voice_preferences()
    except Exception as exc:
        console.print(f"[red]Invalid speech config: {_terminal_safe_text(exc)}[/red]")
        return

    chunks = _split_for_speech(text)
    while (backend := active_session.get_tts_backend()) is not None:
        try:
            synth_kwargs = active_session.synth_kwargs_for(backend, console)
            # Only the first chunk decides whether this backend works; once it
            # is playing, falling back would restart the reply from the top.
            first = active_session._synthesize(backend, chunks[0], synth_kwargs)
        except Exception as exc:
            console.print(
                f"[dim yellow]Voice backend "
                f"{getattr(backend, 'backend_id', '?')!r} failed: "
                f"{_terminal_safe_text(exc)}[/dim yellow]"
            )
            active_session.discard_tts_backend()
            continue
        _play_pipelined(
            backend,
            first,
            chunks[1:],
            synth_kwargs,
            console,
            play_wav,
            active_session,
            interrupt,
        )
        return

    console.print(
        "[dim yellow]No TTS backend available — install kokoro: "
        "pip install kokoro[/dim yellow]"
    )


def _split_for_speech(text: str) -> list[str]:
    """Split a reply into sentence-sized chunks for incremental playback."""
    chunks: list[str] = []
    pending = ""
    for sentence in _SENTENCE_BREAK.split(text.strip()):
        pending = f"{pending} {sentence}".strip()
        if len(pending) >= _MIN_SPEECH_CHUNK_CHARS:
            chunks.append(pending)
            pending = ""
    if pending:
        chunks.append(pending)
    return chunks or [text]


def _play_pipelined(
    backend: Any,
    first: Any,
    rest: list[str],
    synth_kwargs: dict[str, Any],
    console: Any,
    play_wav: Any,
    session: VoiceSession,
    interrupt: threading.Event,
) -> None:
    """Play ``first`` while prefetching at most one subsequent chunk.

    Cancellation prevents further synthesis. An already-running synchronous
    backend call may finish, so joining it on interruption is time-bounded.
    """
    results: queue.Queue[Any] = queue.Queue(maxsize=1)
    stop = threading.Event()
    finished = threading.Event()
    slots = threading.Semaphore(1)

    def synthesize_rest() -> None:
        try:
            for chunk in rest:
                while not stop.is_set():
                    if slots.acquire(timeout=0.05):
                        break
                else:
                    return
                if stop.is_set():
                    return
                try:
                    result = session._synthesize(
                        backend, chunk, synth_kwargs, cancel_event=stop
                    )
                except Exception as exc:
                    if not stop.is_set():
                        results.put(exc)
                    return
                if stop.is_set():
                    return
                # A slot is released only when the player consumes a result.
                results.put(result)
        finally:
            finished.set()

    producer = None
    if rest:
        producer = threading.Thread(
            target=synthesize_rest, name="voice-tts", daemon=True
        )
        producer.start()

    try:
        result = first
        for remaining in range(len(rest), -1, -1):
            if interrupt.is_set():
                return
            if isinstance(result, Exception):
                console.print(
                    f"[dim yellow]Voice playback stopped: "
                    f"{_terminal_safe_text(result)}[/dim yellow]"
                )
                return
            if result.audio:
                play_wav(result.audio, sample_rate=result.sample_rate, stop=interrupt)
            if remaining:
                while not interrupt.is_set():
                    try:
                        result = results.get(timeout=0.05)
                    except queue.Empty:
                        if finished.is_set() and results.empty():
                            raise RuntimeError(
                                "Speech synthesis ended before the next audio chunk"
                            ) from None
                    else:
                        slots.release()
                        break
    except Exception as exc:
        console.print(
            "[dim yellow]Voice playback failed: "
            f"{_terminal_safe_text(exc)}[/dim yellow]"
        )
    finally:
        stop.set()
        slots.release()
        if producer is not None:
            producer.join(timeout=0.25)


__all__ = [
    "VOICE_EXIT",
    "VoiceSession",
    "hands_free_prompt",
    "read_voice_input",
    "read_wake_input",
    "record_voice",
    "reply_language_note",
    "speak",
    "stop_reply",
]
