"""Microphone recording with silence detection and audio playback helpers."""

from __future__ import annotations

import io
import queue
import threading
import wave
from collections import deque
from pathlib import Path
from typing import Optional

_SAMPLE_RATE = 16000
_CHANNELS = 1
_CHUNK = 1024
_SILENCE_THRESHOLD = 500  # RMS below this → silence
_SILENCE_SECONDS = 1.5  # seconds of silence before auto-stop
_STARTUP_SILENCE_SECONDS = 5.0  # give up early if speech never begins
_MAX_RECORD_SECONDS = 30  # safety ceiling
_PRE_ROLL_CHUNKS = 6  # ~0.4 s kept from before speech crosses the threshold
# Closing the output can drop what is still in the driver's buffer, so speech is
# followed by silence that may get lost instead of the last syllable.
_PLAYBACK_TAIL_SECONDS = 0.4
_QUIET_SHARE = 0.12  # of the loudest moment; softer sound does not count as speech
_QUIET_SHARE_BELOW_THRESHOLD = 0.25  # the same, for levels under the highest threshold
# In a quiet room a soft voice is far below the fixed threshold, so the hands-free
# microphone goes lower: this many times the background noise, within limits.
_NOISE_FACTOR = 4
_LOWEST_THRESHOLD = 100
_NOISE_CHUNKS = 94  # ~6 s, long enough to include pauses between words
_NOISE_MIN_CHUNKS = 8
_NOISE_QUANTILE = 0.2
_LOUD_PEAK = 16000  # softer recordings are amplified to this
_MAX_GAIN = 20
_MIC_DEAD_SECONDS = 5.0  # an open microphone delivers audio continuously


def _rms(data: bytes) -> float:
    """Compute RMS amplitude of 16-bit PCM bytes."""
    import struct

    n = len(data) // 2
    if n == 0:
        return 0.0
    shorts = struct.unpack(f"{n}h", data[: n * 2])
    return (sum(s * s for s in shorts) / n) ** 0.5


def record_until_silence(
    *,
    sample_rate: int = _SAMPLE_RATE,
    silence_threshold: int = _SILENCE_THRESHOLD,
    silence_seconds: float = _SILENCE_SECONDS,
    startup_silence_seconds: float = _STARTUP_SILENCE_SECONDS,
    max_seconds: float = _MAX_RECORD_SECONDS,
) -> bytes:
    """Record from the default microphone until silence is detected.

    Returns raw WAV bytes (16-bit mono).
    Raises RuntimeError if sounddevice is not installed.
    """
    try:
        import sounddevice as sd
    except ImportError:
        raise RuntimeError(
            "sounddevice is required for voice input. "
            "Install with: pip install sounddevice"
        )

    chunks_per_second = sample_rate / _CHUNK
    silence_chunks = int(silence_seconds * chunks_per_second)
    startup_silence_chunks = max(1, int(startup_silence_seconds * chunks_per_second))
    max_chunks = int(max_seconds * chunks_per_second)

    frames: list[bytes] = []
    silence_count = 0
    has_speech = False

    with sd.RawInputStream(
        samplerate=sample_rate,
        channels=_CHANNELS,
        dtype="int16",
        blocksize=_CHUNK,
    ) as stream:
        for _ in range(max_chunks):
            raw, _ = stream.read(_CHUNK)
            data = bytes(raw)
            frames.append(data)

            amplitude = _rms(data)
            if amplitude > silence_threshold:
                has_speech = True
                silence_count = 0
            elif not has_speech and len(frames) >= startup_silence_chunks:
                break
            elif has_speech:
                silence_count += 1
                if silence_count >= silence_chunks:
                    break

    return _frames_to_wav(frames, sample_rate)


class Microphone:
    """Keep the default microphone open and return one utterance at a time.

    Audio is queued by a callback, so speech that arrives while the caller is
    busy transcribing is not lost.

    *silence_threshold* is the most that is needed to count as speech. In a quiet
    room less is enough.
    """

    def __init__(self, *, silence_threshold: int = _SILENCE_THRESHOLD) -> None:
        self._highest_threshold = silence_threshold
        self._levels: deque[float] = deque(maxlen=_NOISE_CHUNKS)
        self._chunks: queue.Queue[bytes] = queue.Queue()
        self._stream = None
        self.loudest = 0.0  # level reached during the last utterance() call

    def __enter__(self) -> "Microphone":
        try:
            import sounddevice as sd
        except ImportError:
            raise RuntimeError(
                "sounddevice is required for voice input. "
                "Install with: pip install sounddevice"
            ) from None

        self._stream = sd.RawInputStream(
            samplerate=_SAMPLE_RATE,
            channels=_CHANNELS,
            dtype="int16",
            blocksize=_CHUNK,
            callback=lambda data, *_: self._chunks.put(bytes(data)),
        )
        self._stream.start()
        return self

    def __exit__(self, *exc_info) -> None:
        self._stream.close()

    @property
    def threshold(self) -> float:
        """The level that currently counts as speech."""
        if len(self._levels) < _NOISE_MIN_CHUNKS:
            return self._highest_threshold
        noise = sorted(self._levels)[int(len(self._levels) * _NOISE_QUANTILE)]
        wanted = max(noise * _NOISE_FACTOR, _LOWEST_THRESHOLD)
        return min(wanted, self._highest_threshold)

    def _level(self, chunk: bytes) -> float:
        level = _rms(chunk)
        self._levels.append(level)
        return level

    def clear(self) -> None:
        """Drop audio that was captured but not used yet."""
        while True:
            try:
                self._chunks.get_nowait()
            except queue.Empty:
                return

    def record(self, seconds: float) -> tuple[bytes, list[float]]:
        """Record for a fixed time; return the WAV and the level of each chunk."""
        count = int(seconds * _SAMPLE_RATE / _CHUNK)
        chunks = [self._next_chunk() for _ in range(count)]
        return _frames_to_wav(chunks, _SAMPLE_RATE), [self._level(c) for c in chunks]

    def utterance(
        self,
        *,
        silence_seconds: float,
        start_timeout: Optional[float] = None,
        max_seconds: float = _MAX_RECORD_SECONDS,
    ) -> Optional[bytes]:
        """Return the next utterance as WAV, or None if none starts in time."""
        per_second = _SAMPLE_RATE / _CHUNK
        frames: deque[bytes] = deque(maxlen=_PRE_ROLL_CHUNKS)
        waited = 0
        self.loudest = 0.0
        while True:
            chunk = self._next_chunk()
            frames.append(chunk)
            threshold = self.threshold  # before this chunk counts as noise
            level = self._level(chunk)
            self.loudest = max(self.loudest, level)
            if level > threshold:
                break
            waited += 1
            if start_timeout is not None and waited >= start_timeout * per_second:
                return None

        speech = list(frames)
        quiet = 0
        while quiet < silence_seconds * per_second:
            if len(speech) >= max_seconds * per_second:
                break
            chunk = self._next_chunk()
            speech.append(chunk)
            level = self._level(chunk)
            self.loudest = max(self.loudest, level)
            # Next to a voice, a fan or music that alone passes the threshold is
            # quiet. Otherwise the recording would not end with the sentence.
            floor = max(
                threshold,
                self.loudest * _QUIET_SHARE,
                min(
                    self.loudest * _QUIET_SHARE_BELOW_THRESHOLD,
                    self._highest_threshold,
                ),
            )
            quiet = 0 if level > floor else quiet + 1
        return _frames_to_wav([_amplified(b"".join(speech))], _SAMPLE_RATE)

    def _next_chunk(self) -> bytes:
        try:
            return self._chunks.get(timeout=_MIC_DEAD_SECONDS)
        except queue.Empty:
            raise RuntimeError("The microphone stopped sending audio") from None


def _amplified(data: bytes) -> bytes:
    """Make a soft recording louder; speech detection misses soft voices."""
    import numpy as np

    samples = np.frombuffer(data, dtype="<i2").astype("float32")
    # Not the very highest sample, which may be a click of a key.
    peak = float(np.percentile(np.abs(samples), 99.5)) if samples.size else 0.0
    gain = min(_LOUD_PEAK / max(peak, 1.0), _MAX_GAIN)
    if gain <= 1:
        return data
    return (samples * gain).clip(-32768, 32767).astype("<i2").tobytes()


def _frames_to_wav(frames: list[bytes], sample_rate: int) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(_CHANNELS)
        wf.setsampwidth(2)  # 16-bit
        wf.setframerate(sample_rate)
        wf.writeframes(b"".join(frames))
    return buf.getvalue()


def play_audio_file(path: str | Path) -> None:
    """Decode and play an audio file using its own sample rate.

    Decode errors propagate. Encoded or corrupt file bytes must never be
    interpreted as raw PCM, unlike the raw-audio fallback in ``play_wav``.
    """
    try:
        import sounddevice as sd
        import soundfile as sf
    except ImportError:
        raise RuntimeError(
            "sounddevice and soundfile are required for audio playback. "
            "Install with: pip install 'openjarvis[speech]'"
        ) from None

    data, sample_rate = sf.read(str(path), dtype="float32")
    try:
        sd.play(data, sample_rate)
        sd.wait()
    finally:
        sd.stop()


def play_chime() -> None:
    """Play a short tone that tells the user to start speaking."""
    import numpy as np
    import sounddevice as sd

    rate = 24000
    t = np.arange(int(rate * 0.2)) / rate
    fade = np.linspace(1, 0, t.size)
    notes = [0.5 * np.sin(2 * np.pi * hz * t) * fade for hz in (660, 990)]
    # Sleeping speakers swallow the first moments of playback, which used to be
    # the whole chime.
    lead_in = np.zeros(int(rate * 0.25))
    tail = np.zeros(int(rate * _PLAYBACK_TAIL_SECONDS))
    sd.play(np.concatenate([lead_in, *notes, tail]).astype("float32"), rate)
    sd.wait()


def play_alarm(speech: Optional[bytes] = None) -> None:
    """Play an alarm sound, then the WAV *speech*.

    It has a stream of its own, so it can ring while a reply is being played.
    """
    import numpy as np
    import sounddevice as sd
    import soundfile as sf

    rate = 24000
    t = np.arange(int(rate * 0.15)) / rate
    beep = 0.5 * np.sin(2 * np.pi * 880 * t) * np.linspace(1, 0.2, t.size)
    gap = np.zeros(int(rate * 0.1))
    clips = [(np.concatenate([gap, gap, gap, *[beep, gap] * 4]), rate)]
    if speech is not None:
        clips.append(sf.read(io.BytesIO(speech), dtype="float32"))
    for data, sample_rate in clips:
        data = np.asarray(data, dtype="float32")
        tail = np.zeros(
            (int(sample_rate * _PLAYBACK_TAIL_SECONDS), *data.shape[1:]), "float32"
        )
        channels = data.shape[1] if data.ndim > 1 else 1
        with sd.OutputStream(
            samplerate=sample_rate, channels=channels, dtype="float32"
        ) as stream:
            stream.write(np.concatenate([data, tail]))


def play_wav(
    audio: bytes,
    sample_rate: int = 24000,
    stop: Optional[threading.Event] = None,
    lead_in: float = 0.0,
) -> None:
    """Play raw WAV bytes through the default output device.

    If the bytes are a valid WAV file, sample rate is read from the header;
    otherwise ``sample_rate`` is used as a fallback. Setting *stop* ends playback
    early. *lead_in* seconds of silence give a sleeping speaker time to wake up.
    """
    try:
        import numpy as np
        import sounddevice as sd
        import soundfile as sf
    except ImportError:
        raise RuntimeError(
            "sounddevice, numpy, and soundfile are required for voice output. "
            "Install with: pip install sounddevice numpy soundfile"
        )

    buf = io.BytesIO(audio)
    try:
        data, sr = sf.read(buf, dtype="float32")
    except Exception:
        # Fall back: treat as raw PCM
        import struct

        n = len(audio) // 2
        data = (
            np.array(struct.unpack(f"{n}h", audio[: n * 2]), dtype="float32") / 32768.0
        )
        sr = sample_rate

    data = np.asarray(data, dtype="float32")
    before, after = (
        np.zeros((int(sr * seconds), *data.shape[1:]), dtype="float32")
        for seconds in (lead_in, _PLAYBACK_TAIL_SECONDS)
    )
    data = np.concatenate([before, data, after])
    sd.play(data, sr)
    if stop is None:
        sd.wait()
        return
    try:
        stream = sd.get_stream()
        while stream.active and not stop.wait(0.02):
            pass
    finally:
        sd.stop()


__all__ = [
    "Microphone",
    "play_alarm",
    "play_audio_file",
    "play_chime",
    "play_wav",
    "record_until_silence",
]
