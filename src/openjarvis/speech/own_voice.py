"""Tell the user's voice from a television or other people, on this computer.

`jarvis listen voice` saves what the voice sounds like as a list of numbers. No
recording is kept, and the numbers never leave the computer.
"""

from __future__ import annotations

import json
import logging
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

from openjarvis.core.config import DEFAULT_CONFIG_DIR

logger = logging.getLogger(__name__)

PROFILE_FILE = DEFAULT_CONFIG_DIR / "voice.json"
_MODEL_FILE = DEFAULT_CONFIG_DIR / "models" / "campplus_zh_en.onnx"
# CAM++ of 3D-Speaker (Apache 2.0), trained on 200,000 Chinese and English speakers.
_MODEL_URL = (
    "https://huggingface.co/csukuangfj/speaker-embedding-models/resolve/"
    "7829dca2f727a909e19d85983779c16db91a8f98/"
    "3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx"
)
_MODEL_SHA256 = "53cab20ba8f2eb2f6e2d89ecc18e88ef3222169b61b4419cbc13666744a4574b"

_RATE = 16000
_FRAME, _HOP, _FFT, _BANDS = 400, 160, 512, 80
_SHORTEST = int(0.3 * _RATE)
_QUIET_SHARE = 0.12  # of the loudest moment; softer edges are not the voice
# How alike two recordings must be, from -1 to 1. A few words say less about who
# spoke than a sentence.
_ALIKE_WORDS = 0.2
_ALIKE_START = 0.4
_ALIKE_GO_ON = 0.25
# Recordings of the same person in the same room are more alike than this.
_ALIKE_LEARNING = 0.35


@lru_cache(maxsize=1)
def _filters() -> tuple[Any, Any]:
    """Return the window and the mel filters the model was trained with."""
    import numpy as np

    def mel(hertz: Any) -> Any:
        return 1127 * np.log(1 + hertz / 700)

    edges = np.linspace(mel(20), mel(_RATE / 2), _BANDS + 2)
    bins = mel(np.arange(_FFT // 2 + 1) * _RATE / _FFT)[:, None]
    rising = (bins - edges[:-2]) / (edges[1:-1] - edges[:-2])
    falling = (edges[2:] - bins) / (edges[2:] - edges[1:-1])
    window = (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(_FRAME) / (_FRAME - 1))) ** 0.85
    return window, np.maximum(0, np.minimum(rising, falling))


def _features(samples: Any) -> Any:
    import numpy as np

    window, bands = _filters()
    starts = np.arange(1 + (len(samples) - _FRAME) // _HOP) * _HOP
    frames = samples[starts[:, None] + np.arange(_FRAME)]
    frames = frames - frames.mean(1, keepdims=True)
    before = np.concatenate([frames[:, :1], frames[:, :-1]], 1)
    power = np.abs(np.fft.rfft((frames - 0.97 * before) * window, _FFT)) ** 2
    logs = np.log(np.maximum(power @ bands, 1.2e-7))
    return (logs - logs.mean(0)).astype("float32")


def _without_quiet_edges(samples: Any) -> Any:
    import numpy as np

    size = _RATE // 50
    pieces = samples[: len(samples) // size * size].reshape(-1, size)
    if not len(pieces):
        return samples
    levels = np.sqrt((pieces**2).mean(1))
    loud = np.flatnonzero(levels > _QUIET_SHARE * levels.max())
    if not loud.size:
        return samples
    return samples[max(loud[0] - 3, 0) * size : (loud[-1] + 4) * size]


@lru_cache(maxsize=1)
def _embedder() -> Callable[[bytes], Any]:
    """Return a function that turns PCM audio into numbers that describe a voice."""
    import numpy as np
    import onnxruntime

    from openjarvis.speech.hand_mouse import _downloaded
    from openjarvis.speech.voice_io import _amplified

    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = 1  # speech recognition needs the others
    session = onnxruntime.InferenceSession(
        _downloaded(_MODEL_FILE, _MODEL_URL, _MODEL_SHA256),
        options,
        providers=["CPUExecutionProvider"],
    )
    name = session.get_inputs()[0].name

    def embed(pcm: bytes) -> Any:
        samples = np.frombuffer(_amplified(pcm), dtype="<i2").astype("float64") / 32768
        samples = _without_quiet_edges(samples)
        if len(samples) < _SHORTEST:
            samples = np.pad(samples, (0, _SHORTEST - len(samples)))
        numbers = session.run(None, {name: _features(samples)[None]})[0][0]
        return numbers / max(float(np.linalg.norm(numbers)), 1e-9)

    return embed


class OwnVoice:
    """The voice of the user, as learned by :class:`Learner`."""

    def __init__(self, numbers: Sequence[float], embed: Callable[[bytes], Any]) -> None:
        import numpy as np

        self._numbers = np.asarray(numbers, dtype="float64")
        self._embed = embed

    def alike(self, pcm: bytes) -> float:
        """Return how much *pcm* sounds like the user, from -1 to 1."""
        return float(self._embed(pcm) @ self._numbers)

    def may_say(self, pcm: bytes, before: bool = False) -> bool:
        """Whether the user may have said the few words in *pcm*."""
        return self.alike(pcm) >= _ALIKE_WORDS

    def speaks(self, pcm: bytes, before: bool) -> bool:
        """Whether the user speaks in *pcm*; *before* if so a moment ago."""
        return self.alike(pcm) >= (_ALIKE_GO_ON if before else _ALIKE_START)


def _center(embeddings: Sequence[Any]) -> Any:
    import numpy as np

    center = np.mean(embeddings, 0)
    return center / np.linalg.norm(center)


class Learner:
    """Learn one voice from recordings of it."""

    def __init__(self) -> None:
        self._embed = _embedder()
        self._embeddings: dict[int, Any] = {}

    def learn(self, number: int, wav: bytes) -> None:
        """Add a recording, or replace the one with that *number*."""
        self._embeddings[number] = self._embed(wav[44:])

    def odd_one(self) -> Optional[int]:
        """Return the recording that is not like the others, if there is one."""
        alike = {}
        for number, numbers in self._embeddings.items():
            others = [v for k, v in self._embeddings.items() if k != number]
            alike[number] = float(numbers @ _center(others))
        worst = min(alike, key=alike.__getitem__)
        return worst if alike[worst] < _ALIKE_LEARNING else None

    def save(self) -> None:
        numbers = [round(float(x), 6) for x in _center(list(self._embeddings.values()))]
        PROFILE_FILE.parent.mkdir(parents=True, exist_ok=True)
        partial = PROFILE_FILE.with_suffix(".new")
        partial.write_text(
            json.dumps({"model": _MODEL_SHA256[:16], "voice": numbers}),
            encoding="utf-8",
        )
        partial.replace(PROFILE_FILE)


def own_voice(file: Optional[Path] = None) -> Optional[OwnVoice]:
    """Return the learned voice, or None to listen to everybody."""
    file = file or PROFILE_FILE
    if not file.is_file():
        return None
    try:
        saved = json.loads(file.read_text(encoding="utf-8"))
        if saved["model"] != _MODEL_SHA256[:16]:
            raise ValueError("it was learned by another version; learn it again")
        return OwnVoice(saved["voice"], _embedder())
    except Exception:  # better to listen to everybody than to nobody
        logger.warning("Cannot use the learned voice", exc_info=True)
        return None


__all__ = ["Learner", "OwnVoice", "PROFILE_FILE", "own_voice"]
