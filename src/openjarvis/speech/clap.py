"""Notice when someone claps, with a sound recognition model on this computer.

The sound is neither saved nor sent. Only loud, sudden sounds are looked at.
"""

from __future__ import annotations

import logging
import queue
from collections import deque
from typing import Any, Callable, Mapping, Optional

from openjarvis.core.config import DEFAULT_CONFIG_DIR

logger = logging.getLogger(__name__)

# YAMNet, trained on AudioSet: https://ai.google.dev/edge/mediapipe/solutions/audio/audio_classifier
MODEL_FILE = DEFAULT_CONFIG_DIR / "yamnet.tflite"
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/audio_classifier/"
    "yamnet/float32/1/yamnet.tflite"
)
MODEL_SHA256 = "4d8b4a53282dc83ef04e3e7dbc4fbc98082e34e44ed798e16c3a0cdd4c584faf"

_SAMPLE_RATE = 16000
_CHUNK = 512  # 32 ms
_WINDOW = 15600  # samples the model looks at, ~1 s
_LOUD_PEAK = 0.04  # of full scale; some microphones make a clap that soft
_MODEL_PEAK = 0.25  # what the model gets, since it misses soft sounds
_NEXT_CHUNKS = 28  # ~0.9 s, in which the second clap of two has to come
_SUDDEN = 2.5  # times the peak of the moments before
_BEFORE_CHUNKS = 3
_ECHO_CHUNKS = 4  # ~0.13 s, in which another peak belongs to the same sound
_AFTER_CHUNKS = 9  # ~0.3 s, to hear how the sound ends
_PAUSE_CHUNKS = 38  # ~1.2 s without a bang, so that applause counts once
_CLAPS = ("Clapping", "Hands", "Applause", "Finger snapping")
# What the model takes a single clap for in a silent room.
_BANGS = ("Cap gun", "Gunshot, gunfire", "Explosion", "Slap, smack", "Whip")
_OTHERS = (
    *("Speech", "Knock", "Door", "Wood", "Typing", "Computer keyboard", "Mouse"),
    *("Cough", "Sneeze", "Laughter", "Animal", "Walk, footsteps", "Tap", "Glass"),
    *("Music", "Drum"),
)
_CLAP_SCORE = 0.08
_BANG_SCORE = 0.1


def is_clap(scores: Mapping[str, float]) -> bool:
    """Decide from the model's score for each kind of sound."""

    def best(names: tuple[str, ...]) -> float:
        return max(scores.get(name, 0.0) for name in names)

    clap, bang, other = best(_CLAPS), best(_BANGS), best(_OTHERS)
    return (clap >= _CLAP_SCORE and clap > other / 3) or (
        bang >= _BANG_SCORE and bang > other
    )


class ClapDetector:
    """Find claps in chunks of 512 samples (mono, 16 kHz, -1 to 1).

    With *twice*, a single one is ignored. *report* gets what each loud and sudden
    sound was taken for.
    """

    def __init__(
        self,
        classify: Callable[[Any], Mapping[str, float]],
        *,
        twice: bool = False,
        report: Callable[[str], None] = lambda message: None,
    ) -> None:
        import numpy as np

        self._np = np
        self._classify, self._twice, self._report = classify, twice, report
        self._sound: deque = deque(
            [np.zeros(_CHUNK, "float32")] * (_WINDOW // _CHUNK + 1),
            maxlen=_WINDOW // _CHUNK + 1,
        )
        self._peaks: deque[float] = deque(maxlen=_BEFORE_CHUNKS)
        self._time = 0  # in chunks, as are the times below
        self._bangs: list[int] = []  # recent loud and sudden sounds
        self._looks: list[int] = []  # when to look at them
        self._clap_at: Optional[int] = None  # the last that sounded like a clap
        self._quiet_until = 0

    def feed(self, chunk: Any) -> bool:
        """Take the next chunk; return True when a clap was heard just before."""
        self._time += 1
        now = self._time
        peak = float(self._np.abs(chunk).max())
        self._sound.append(chunk)
        before = max(self._peaks, default=0.0)
        self._peaks.append(peak)

        if peak >= max(_LOUD_PEAK, before * _SUDDEN):
            if now < self._quiet_until:
                self._quiet_until = now + _PAUSE_CHUNKS
            elif not self._bangs or now - self._bangs[-1] >= _ECHO_CHUNKS:
                self._bangs.append(now)
                self._looks.append(now + _AFTER_CHUNKS)
        self._bangs = [bang for bang in self._bangs if now - bang <= _NEXT_CHUNKS]

        if not self._looks or now < self._looks[0]:
            return False
        self._looks.pop(0)
        if self._sounds_like_clap():
            self._clap_at = now
        # Of two claps, often only one is recognized.
        if self._clap_at is None or now - self._clap_at > _NEXT_CHUNKS:
            return False
        if self._twice and len(self._bangs) < 2:
            return False
        self._clap_at = None
        self._bangs, self._looks = [], []
        self._quiet_until = now + _PAUSE_CHUNKS
        return True

    def _sounds_like_clap(self) -> bool:
        np = self._np
        window = np.concatenate(self._sound)[-_WINDOW:]
        loudest = float(np.abs(window).max())
        gain = max(_MODEL_PEAK / max(loudest, 1e-6), 1.0)
        scores = self._classify(window * gain)
        found = is_clap(scores)
        kind = max(scores, key=scores.__getitem__, default="nothing")
        self._report(f"{'Clap' if found else 'No clap'}: {kind}, level {loudest:.2f}")
        return found


def classifier(
    model: Callable[[], bytes],
) -> Callable[[Any], Mapping[str, float]]:
    """Return a function that scores every kind of sound the model knows."""
    from mediapipe.tasks.python import BaseOptions, audio
    from mediapipe.tasks.python.components.containers import AudioData

    options = audio.AudioClassifierOptions(
        base_options=BaseOptions(model_asset_buffer=model())
    )
    model_runner = audio.AudioClassifier.create_from_options(options)

    def classify(window: Any) -> Mapping[str, float]:
        data = AudioData.create_from_array(window.astype("float32"), _SAMPLE_RATE)
        categories = model_runner.classify(data)[0].classifications[0].categories
        return {c.category_name: c.score for c in categories}

    return classify


class ClapListener:
    """Listen on the default microphone while the camera is on."""

    def __init__(self, model: Callable[[], bytes]) -> None:
        import sounddevice as sd

        self._detector = ClapDetector(classifier(model))
        self._chunks: queue.Queue[bytes] = queue.Queue()
        self._stream = sd.RawInputStream(
            samplerate=_SAMPLE_RATE,
            channels=1,
            dtype="int16",
            blocksize=_CHUNK,
            callback=lambda data, *_: self._chunks.put(bytes(data)),
        )
        self._stream.start()

    def clapped(self) -> bool:
        """Return whether there was a clap since the last call."""
        found = False
        while True:
            try:
                data = self._chunks.get_nowait()
            except queue.Empty:
                return found
            found |= self._detector.feed(_samples(data))

    def close(self) -> None:
        self._stream.close()


def claps_in(
    pcm: bytes, model: Callable[[], bytes], report: Callable[[str], None]
) -> bool:
    """Return whether a recording (16 kHz, mono, 16-bit) has two claps."""
    detector = ClapDetector(classifier(model), twice=True, report=report)
    samples, found = _samples(pcm), False
    for start in range(0, len(samples) - _CHUNK + 1, _CHUNK):
        found |= detector.feed(samples[start : start + _CHUNK])
    return found


def _samples(data: bytes) -> Any:
    import numpy as np

    return np.frombuffer(data, dtype="<i2").astype("float32") / 32768


def watch(
    model: Callable[[], bytes],
    on_clap: Callable[[], None],
) -> None:
    """Call *on_clap* for two claps while the assistant's microphone is open.

    It shares that microphone, so it does not hear the assistant's own replies.
    It never returns, unless recognizing sounds is not possible.
    """
    from openjarvis.speech import voice_io

    try:
        detector = ClapDetector(classifier(model), twice=True)
    except Exception:  # an optional package, or no network the first time
        logger.warning("Cannot listen for claps", exc_info=True)
        return
    chunks: queue.Queue[bytes] = queue.Queue()
    voice_io.Microphone.on_audio = staticmethod(chunks.put)
    while True:
        samples = _samples(chunks.get())
        try:
            for start in range(0, len(samples) - _CHUNK + 1, _CHUNK):
                if detector.feed(samples[start : start + _CHUNK]):
                    on_clap()
        except Exception:
            logger.warning("Could not react to a clap", exc_info=True)


def listen(model: Callable[[], bytes]) -> Optional[ClapListener]:
    """Start listening for claps; None if that is not possible."""
    try:
        return ClapListener(model)
    except Exception:  # the camera is useful without it
        logger.warning("Cannot listen for claps", exc_info=True)
        return None


__all__ = ["ClapDetector", "ClapListener", "claps_in", "is_clap", "listen", "watch"]
