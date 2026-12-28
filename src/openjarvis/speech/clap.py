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
_LOUD_PEAK = 0.12  # of full scale; a clap near the computer is much louder
_SUDDEN = 4.0  # times the peak of the moments before
_BEFORE_CHUNKS = 5
_AFTER_CHUNKS = 9  # ~0.3 s, to hear how the sound ends
_PAUSE_CHUNKS = 38  # ~1.2 s without a bang, so that applause counts once
_CLAPS = ("Clapping", "Hands", "Applause", "Finger snapping")
# What the model takes a single clap for in a silent room.
_BANGS = ("Cap gun", "Gunshot, gunfire", "Explosion", "Slap, smack", "Whip")
_OTHERS = (
    *("Speech", "Knock", "Door", "Wood", "Typing", "Computer keyboard", "Mouse"),
    *("Cough", "Sneeze", "Laughter", "Animal", "Walk, footsteps", "Tap", "Glass"),
)
_CLAP_SCORE = 0.12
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
    """Find claps in chunks of 512 samples (mono, 16 kHz, -1 to 1)."""

    def __init__(self, classify: Callable[[Any], Mapping[str, float]]) -> None:
        import numpy as np

        self._np = np
        self._classify = classify
        self._sound: deque = deque(
            [np.zeros(_CHUNK, "float32")] * (_WINDOW // _CHUNK + 1),
            maxlen=_WINDOW // _CHUNK + 1,
        )
        self._peaks: deque[float] = deque(maxlen=_BEFORE_CHUNKS)
        self._look_in = self._pause = 0

    def feed(self, chunk: Any) -> bool:
        """Take the next chunk; return True when a clap was heard just before."""
        np = self._np
        peak = float(np.abs(chunk).max())
        self._sound.append(chunk)
        before = max(self._peaks, default=0.0)
        self._peaks.append(peak)
        self._pause = max(self._pause - 1, 0)
        if self._look_in:
            self._look_in -= 1
            if self._look_in == 0:
                window = np.concatenate(self._sound)[-_WINDOW:]
                if is_clap(self._classify(window)):
                    self._pause = _PAUSE_CHUNKS
                    return True
        elif peak >= max(_LOUD_PEAK, before * _SUDDEN):
            if self._pause:
                self._pause = _PAUSE_CHUNKS
            else:
                self._look_in = _AFTER_CHUNKS
        return False


def classifier(model: bytes) -> Callable[[Any], Mapping[str, float]]:
    """Return a function that scores every kind of sound the model knows."""
    from mediapipe.tasks.python import BaseOptions, audio
    from mediapipe.tasks.python.components.containers import AudioData

    options = audio.AudioClassifierOptions(
        base_options=BaseOptions(model_asset_buffer=model)
    )
    model_runner = audio.AudioClassifier.create_from_options(options)

    def classify(window: Any) -> Mapping[str, float]:
        data = AudioData.create_from_array(window.astype("float32"), _SAMPLE_RATE)
        categories = model_runner.classify(data)[0].classifications[0].categories
        return {c.category_name: c.score for c in categories}

    return classify


class ClapListener:
    """Listen on the default microphone while the camera is on."""

    def __init__(self, model: bytes) -> None:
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
        import numpy as np

        found = False
        while True:
            try:
                data = self._chunks.get_nowait()
            except queue.Empty:
                return found
            chunk = np.frombuffer(data, dtype="<i2").astype("float32") / 32768
            found |= self._detector.feed(chunk)

    def close(self) -> None:
        self._stream.close()


def listen(model: Callable[[], bytes]) -> Optional[ClapListener]:
    """Start listening for claps; None if that is not possible."""
    try:
        return ClapListener(model())
    except Exception:  # the camera is useful without it
        logger.warning("Cannot listen for claps", exc_info=True)
        return None


__all__ = ["ClapDetector", "ClapListener", "is_clap", "listen"]
