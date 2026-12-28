"""Telling the user's voice from others, with a pretend model."""

from __future__ import annotations

import json
import struct

import numpy as np
import pytest
from click.testing import CliRunner

from openjarvis.cli import listen_cmd
from openjarvis.speech import own_voice, voice_io, wake_word
from openjarvis.speech.own_voice import OwnVoice

ME, OTHER, QUIET = 2000, 1000, 0
SECOND = 16000 / 1024


def _chunks(level, seconds):
    return [struct.pack("<1024h", *([level] * 1024))] * round(seconds * SECOND)


def _embed(pcm):
    """The voice is the share of samples as loud as the user."""
    share = float(np.mean(np.frombuffer(pcm, dtype="<i2") == ME))
    return np.array([share, 1 - share])


@pytest.fixture
def me():
    return OwnVoice([1.0, 0.0], _embed)


@pytest.fixture
def heard(monkeypatch):
    monkeypatch.setattr(voice_io, "_MIC_DEAD_SECONDS", 0.01)
    monkeypatch.setattr(voice_io, "_amplified", lambda data: data)

    def listen(me, *parts, **kwargs):
        mic = voice_io.Microphone(detect_speech=lambda pcm: 1.0)
        for level, seconds in parts:
            for chunk in _chunks(level, seconds):
                mic._chunks.put(chunk)
        options = {"silence_seconds": 0.9, "start_timeout": 5, "max_seconds": 12}
        wav = mic.utterance_by(me.speaks, **{**options, **kwargs})
        left = mic._chunks.qsize() / SECOND
        if wav is None:
            return None, left
        samples = np.frombuffer(wav[44:], dtype="<i2")
        return tuple(
            round(float((samples == level).sum()) / 16000, 1) for level in (ME, OTHER)
        ), left

    return listen


def test_only_the_users_sentence_is_cut_out_of_other_talk(me, heard):
    (mine, others), left = heard(me, (OTHER, 3), (ME, 3), (OTHER, 20))
    assert mine == 3 and others < 3
    assert left > 16  # it did not wait for the others to finish


def test_in_a_quiet_room_it_ends_with_the_sentence(me, heard):
    (mine, others), left = heard(me, (QUIET, 1), (ME, 2), (QUIET, 5))
    assert (mine, others) == (2, 0)
    assert left == pytest.approx(4.1, abs=0.2)


def test_others_alone_are_not_a_request(me, heard):
    assert heard(me, (OTHER, 30))[0] is None
    assert heard(me, (QUIET, 30))[0] is None


def test_the_users_talk_has_a_limit(me, heard):
    (mine, _), left = heard(me, (ME, 30))
    assert mine <= 12.5 and left > 16


class _Mic:
    busy = False
    loudest, threshold = 900.0, 100.0

    def __init__(self, called, request):
        self.called, self.request, self.asked = iter(called), iter(request), 0

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return None

    def clear(self):
        pass

    catch_up = clear

    def utterance(self, **kwargs):
        return next(self.called)

    def utterance_by(self, speaks, **kwargs):
        self.asked += 1
        return next(self.request)


def _wav(level, seconds=1.0):
    return voice_io._frames_to_wav(_chunks(level, seconds), 16000)


@pytest.mark.parametrize(("level", "answer"), [(ME, "one go"), (OTHER, "mine")])
def test_a_strangers_request_is_not_carried_out(monkeypatch, me, level, answer):
    mic = _Mic([_wav(level, 4)], [_wav(ME, 3)])
    monkeypatch.setattr(wake_word, "Microphone", lambda **kwargs: mic)
    texts = {_wav(level, 4): "computer, one go", _wav(ME, 3): "mine"}
    calls = []
    assert (
        wake_word.wait_for_request(
            lambda audio, lone: texts[audio],
            "computer",
            acknowledge=lambda: calls.append("yes"),
            own_voice=me,
        )
        == answer
    )
    assert len(calls) == mic.asked == (level == OTHER)


def test_features_do_not_depend_on_loudness():
    noise = np.random.default_rng(0).normal(0, 0.05, 16000)
    features = own_voice._features(noise)
    assert features.shape == (98, 80)
    assert np.allclose(features, own_voice._features(noise * 3), atol=1e-3)


@pytest.fixture
def learning(tmp_path, monkeypatch):
    file = tmp_path / "voice.json"
    monkeypatch.setattr(own_voice, "PROFILE_FILE", file)
    monkeypatch.setattr(own_voice, "_embedder", lambda: _embed)
    monkeypatch.setattr(voice_io, "speech_detector", lambda: None)

    def learn(levels):
        clips = iter(levels)

        class Mic(_Mic):
            def __init__(self, **kwargs):
                pass

            def record(self, seconds):
                return b"", []

            def utterance(self, **kwargs):
                level = next(clips)
                return None if level is None else _wav(level, 3)

        monkeypatch.setattr(voice_io, "Microphone", Mic)
        return CliRunner().invoke(listen_cmd.listen, ["voice"])

    return file, learn


def test_learning_repeats_what_was_somebody_else(learning):
    file, learn = learning
    result = learn([ME, None, ME, OTHER, ME, ME])
    assert result.exit_code == 0, result.output
    assert "did not sound like the others" in result.output
    assert json.loads(file.read_text())["voice"] == [1.0, 0.0]
    known = own_voice.own_voice(file)
    assert known.alike(_wav(ME)[44:]) == pytest.approx(1)
    assert CliRunner().invoke(listen_cmd.listen, ["voice", "--off"]).exit_code == 0
    assert own_voice.own_voice(file) is None


def test_nothing_is_saved_when_learning_fails(learning):
    file, learn = learning
    result = learn([None] * 20)
    assert result.exit_code == 1 and not file.exists()


def test_a_damaged_profile_listens_to_everybody(tmp_path):
    file = tmp_path / "voice.json"
    file.write_text('{"model": "old", "voice": [1]}')
    assert own_voice.own_voice(file) is None
