"""Claps: which sounds are looked at, and that a series counts once."""

from __future__ import annotations

import threading
import time

import numpy as np
import pytest

from openjarvis.speech import clap
from openjarvis.speech.clap import ClapDetector, is_clap


def _count(peaks, scores, twice=False):
    """Feed one chunk for each peak; return the claps and the looks taken."""
    looks = []

    def classify(window):
        looks.append(window)
        return scores

    detector = ClapDetector(classify, twice=twice)
    found = sum(detector.feed(np.full(512, p, "float32")) for p in peaks)
    assert all(len(window) == 15600 for window in looks)
    return found, len(looks)


_QUIET = [0.01] * 12


def test_only_loud_and_sudden_sounds_are_looked_at():
    scores = {"Clapping": 0.9}
    assert _count([*_QUIET, 0.6, *_QUIET], scores) == (1, 1)
    assert _count([*_QUIET, 0.03, *_QUIET], scores) == (0, 0)
    assert _count([0.3] * 5 + [0.6] + [0.3] * 12, scores)[1] == 1  # only the start


def test_clapping_several_times_counts_once():
    series = [*_QUIET, *([0.6, *[0.01] * 9] * 12), *[0.01] * 45]
    assert _count(series, {"Hands": 0.5})[0] == 1
    assert _count(series * 2, {"Hands": 0.5})[0] == 2


@pytest.mark.parametrize(
    ("scores", "expected"),
    [
        ({"Hands": 0.4, "Speech": 0.1}, True),
        ({"Cap gun": 0.3}, True),  # what a lone clap is taken for
        ({"Clapping": 0.15, "Speech": 0.8}, False),
        ({"Explosion": 0.2, "Knock": 0.6}, False),
        ({"Typing": 0.9}, False),
        ({}, False),
    ],
)
def test_is_clap(scores, expected):
    assert is_clap(scores) is expected


def test_the_camera_works_without_a_microphone(monkeypatch):
    def broken(model):
        raise OSError("no microphone")

    monkeypatch.setattr(clap, "ClapListener", broken)
    assert clap.listen(lambda: b"") is None


def test_one_of_two_claps_is_enough_to_recognize_both():
    pair = [*_QUIET, 0.6, *[0.01] * 12, 0.6, *_QUIET]
    assert _count(pair, {"Hands": 0.5}, twice=True)[0] == 1
    assert _count(pair, {"Knock": 0.5}, twice=True) == (0, 2)
    assert _count([*_QUIET, 0.6, *_QUIET * 4], {"Hands": 0.5}, twice=True)[0] == 0
    apart = [*_QUIET, 0.6, *[0.01] * 40, 0.6, *_QUIET]
    assert _count(apart, {"Hands": 0.5}, twice=True)[0] == 0


def test_the_model_gets_soft_sounds_louder():
    heard = []
    detector = ClapDetector(lambda window: heard.append(window.max()) or {})
    for peak in [0.001] * 12 + [0.05] + [0.001] * 12:
        detector.feed(np.full(512, peak, "float32"))
    assert heard == [pytest.approx(0.25)]


def test_claps_reach_the_camera_through_the_assistants_microphone(monkeypatch):
    from openjarvis.speech import voice_io

    monkeypatch.setattr(voice_io.Microphone, "on_audio", lambda self, data: None)
    monkeypatch.setattr(clap, "classifier", lambda model: lambda w: {"Hands": 0.5})
    clapped = threading.Event()
    threading.Thread(
        target=clap.watch, args=(lambda: b"", clapped.set), daemon=True
    ).start()
    deadline = time.monotonic() + 5
    while not isinstance(voice_io.Microphone.__dict__["on_audio"], staticmethod):
        assert time.monotonic() < deadline
        time.sleep(0.01)
    mic = voice_io.Microphone()
    for peak in [300] * 6 + [20000] + [300] * 6 + [20000] + [300] * 6:
        mic._received(np.full(1024, peak, "<i2").tobytes())
    assert clapped.wait(5)
    assert mic._chunks.qsize() == 20  # speech is still heard


def test_two_claps_open_the_camera_only_when_it_is_off(monkeypatch):
    from types import SimpleNamespace

    from openjarvis.speech import character

    opened = []
    monkeypatch.setattr(character, "toggle_camera", lambda **kw: opened.append(kw))
    monkeypatch.setattr(character, "_camera", SimpleNamespace(poll=lambda: None))
    character._open_camera_large()
    assert opened == []
    monkeypatch.setattr(character, "_camera", None)
    character._open_camera_large()
    assert opened == [{"full": True}]
