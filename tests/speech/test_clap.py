"""Claps: which sounds are looked at, and that a series counts once."""

from __future__ import annotations

import numpy as np
import pytest

from openjarvis.speech import clap
from openjarvis.speech.clap import ClapDetector, is_clap


def _count(peaks, scores):
    """Feed one chunk for each peak; return the claps and the looks taken."""
    looks = []

    def classify(window):
        looks.append(window)
        return scores

    detector = ClapDetector(classify)
    found = sum(detector.feed(np.full(512, p, "float32")) for p in peaks)
    assert all(len(window) == 15600 for window in looks)
    return found, len(looks)


_QUIET = [0.01] * 12


def test_only_loud_and_sudden_sounds_are_looked_at():
    scores = {"Clapping": 0.9}
    assert _count([*_QUIET, 0.6, *_QUIET], scores) == (1, 1)
    assert _count([*_QUIET, 0.1, *_QUIET], scores) == (0, 0)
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
