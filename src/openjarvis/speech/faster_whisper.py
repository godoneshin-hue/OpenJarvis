"""Faster-Whisper speech-to-text backend (local, CTranslate2-based)."""

from __future__ import annotations

import logging
import os
import tempfile
from inspect import signature
from typing import List, Optional

from openjarvis.core.registry import SpeechRegistry
from openjarvis.speech._stubs import Segment, SpeechBackend, TranscriptionResult

try:
    from faster_whisper import WhisperModel
except ImportError:
    WhisperModel = None  # type: ignore[assignment, misc]

try:
    import ctranslate2
except ImportError:
    ctranslate2 = None  # type: ignore[assignment]

logger = logging.getLogger(__name__)

# How sure detection must be to leave the first configured language. Whisper
# takes many short Korean clips for Japanese or English, but rarely this surely.
_OTHER_LANGUAGE_MIN_PROBABILITY = 0.75
# More than anyone says in the 20 s of a request; unclear sound can go on forever.
_QUICK_MAX_TOKENS = 200


def _reuse_last_encoding(model: WhisperModel) -> WhisperModel:
    """Make *model* encode the same audio only once in a row.

    Encoding takes most of the time on a CPU, and both detecting the language and
    transcribing need it.
    """
    encode = model.encode
    last: Optional[tuple] = None

    def encode_once(features):
        import numpy as np  # comes with faster-whisper; not a core dependency

        nonlocal last
        known = last
        if known is not None and np.array_equal(known[0], features):
            return known[1]
        encoded = encode(features)
        last = (features, encoded)
        return encoded

    model.encode = encode_once
    return model


def _pick_language(model: WhisperModel, path: str, languages: list[str]) -> str:
    """Choose among *languages*, favoring the first one."""
    main, *others = languages
    if not others:
        return main
    from faster_whisper import decode_audio

    # Without the last frame, as transcribe() does, so the encoding is reused.
    features = model.feature_extractor(decode_audio(path))[..., :-1]
    _, _, detected = model.detect_language(features=features)
    probability = dict(detected)
    other = max(others, key=lambda lang: probability.get(lang, 0.0))
    if probability.get(other, 0.0) >= _OTHER_LANGUAGE_MIN_PROBABILITY:
        return other
    return main


@SpeechRegistry.register("faster-whisper")
class FasterWhisperBackend(SpeechBackend):
    """Local speech-to-text using Faster-Whisper (CTranslate2)."""

    backend_id = "faster-whisper"
    supports_hotwords = True

    def __init__(
        self,
        model_size: str = "base",
        device: str = "auto",
        compute_type: str = "float16",
    ) -> None:
        self._model_size = model_size
        self._device = device
        self._compute_type = compute_type
        self._model: Optional[WhisperModel] = None
        self._last_error: Optional[str] = None

    def _resolve_compute_type(self) -> str:
        """Pick a CTranslate2 compute type supported by the configured device."""
        if ctranslate2 is None:
            return self._compute_type

        try:
            supported = set(ctranslate2.get_supported_compute_types(self._device))
        except Exception as exc:
            logger.debug(
                "Could not inspect CTranslate2 compute types for %s: %s",
                self._device,
                exc,
            )
            return self._compute_type

        if self._compute_type in supported:
            return self._compute_type

        preferences = (
            ("int8", "float32", "int8_float32", "int16")
            if self._compute_type == "float16"
            else ("float32", "int8", "int8_float32", "int16")
        )
        fallback = next((value for value in preferences if value in supported), None)
        if fallback is None:
            return self._compute_type

        logger.warning(
            "CTranslate2 compute_type=%r is not supported on device=%r; "
            "using %r instead",
            self._compute_type,
            self._device,
            fallback,
        )
        return fallback

    def _ensure_model(self) -> WhisperModel:
        """Lazy-load the Whisper model on first use."""
        if self._model is None:
            if WhisperModel is None:
                self._last_error = (
                    "faster-whisper is not installed. "
                    "Install with: uv sync --extra desktop"
                )
                raise ImportError(self._last_error)
            compute_type = self._resolve_compute_type()
            self._model = _reuse_last_encoding(
                WhisperModel(
                    self._model_size,
                    device=self._device,
                    compute_type=compute_type,
                )
            )
        self._last_error = None
        return self._model

    def transcribe(
        self,
        audio: bytes,
        *,
        format: str = "wav",
        language: Optional[str] = None,
        hotwords: Optional[str] = None,
        vad_filter: bool = False,
        quick: bool = False,
    ) -> TranscriptionResult:
        """Transcribe audio bytes using Faster-Whisper.

        *language* may list several codes, most used first: ``"ko,en,ja"``.
        *vad_filter* removes what is not speech; *hotwords* imply it. With *quick*,
        unclear speech is not transcribed up to five more times, which makes it take
        several times as long.
        """
        languages = [code.strip() for code in (language or "").split(",")]
        languages = [code for code in languages if code]
        try:
            model = self._ensure_model()

            # Write audio to a temp file (faster-whisper needs a file path).
            # delete=False + manual unlink: on Windows an open
            # NamedTemporaryFile holds an exclusive handle, so PyAV's reopen
            # of tmp.name inside model.transcribe() fails with EACCES.
            suffix = f".{format}" if not format.startswith(".") else format
            tmp = tempfile.NamedTemporaryFile(suffix=suffix, delete=False)
            try:
                with tmp:
                    tmp.write(audio)

                def transcribe_file(model):
                    kwargs: dict = {}
                    if languages:
                        kwargs["language"] = _pick_language(model, tmp.name, languages)
                    if quick:
                        kwargs["temperature"] = 0.0
                        kwargs["max_new_tokens"] = _QUICK_MAX_TOKENS
                    if vad_filter:
                        kwargs["vad_filter"] = True
                    # Older Faster-Whisper releases lack this keyword.
                    if (
                        hotwords
                        and "hotwords" in signature(model.transcribe).parameters
                    ):
                        # Hints can hallucinate words in noise; pair with VAD (#1301).
                        kwargs["hotwords"] = hotwords
                        kwargs["vad_filter"] = True
                    segments_iter, info = model.transcribe(tmp.name, **kwargs)
                    # The iterator is lazy: CUDA errors can occur during iteration.
                    return list(segments_iter), info

                try:
                    segments_list, info = transcribe_file(model)
                except RuntimeError as exc:
                    message = str(exc).lower()
                    missing_cuda_library = any(
                        lib in message for lib in ("cublas", "cudnn", "cudart")
                    ) and any(
                        reason in message
                        for reason in (
                            "not found",
                            "cannot be loaded",
                            "could not load",
                            "failed to load",
                        )
                    )
                    if self._device != "auto" or not missing_cuda_library:
                        raise
                    logger.warning(
                        "CUDA library unavailable for Faster-Whisper; "
                        "falling back to CPU (int8): %s",
                        exc,
                    )
                    # Cache the working CPU backend rather than failing on CUDA
                    # for every recording. Explicit device choices are respected.
                    self._model = _reuse_last_encoding(
                        WhisperModel(
                            self._model_size, device="cpu", compute_type="int8"
                        )
                    )
                    self._device = "cpu"
                    self._compute_type = "int8"
                    segments_list, info = transcribe_file(self._model)
            finally:
                try:
                    os.unlink(tmp.name)
                except OSError as unlink_exc:
                    logger.debug(
                        "Could not remove temp audio file %s: %s",
                        tmp.name,
                        unlink_exc,
                    )
        except Exception as exc:
            self._last_error = str(exc)
            raise

        # Build result
        text = "".join(seg.text for seg in segments_list).strip()
        segments = [
            Segment(
                text=seg.text.strip(),
                start=seg.start,
                end=seg.end,
                confidence=None,
            )
            for seg in segments_list
        ]

        self._last_error = None
        return TranscriptionResult(
            text=text,
            language=getattr(info, "language", None),
            confidence=getattr(info, "language_probability", None),
            duration_seconds=getattr(info, "duration", 0.0),
            segments=segments,
        )

    def health(self) -> bool:
        """Check if model is loaded or loadable."""
        try:
            self._ensure_model()
            return True
        except Exception as exc:
            self._last_error = str(exc)
            logger.debug("Faster-Whisper health check failed: %s", exc)
            return False

    def last_error(self) -> Optional[str]:
        """Return the last model load or transcription error, if any."""
        return self._last_error

    def supported_formats(self) -> List[str]:
        """Supported audio formats (same as ffmpeg/Whisper)."""
        return ["wav", "mp3", "m4a", "ogg", "flac", "webm"]
