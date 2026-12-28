"""Hands-free input: wake word matching, microphone segmentation, interruption."""

from __future__ import annotations

import io
import struct
import sys
import threading
import time
import wave
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import numpy as np
import pytest

from openjarvis.cli import _voice_chat
from openjarvis.core.config import JarvisConfig
from openjarvis.speech import voice_io, wake_word
from openjarvis.speech.wake_word import match_wake_word, wait_for_request

LOUD = struct.pack("1024h", *([2000] * 1024))
QUIET = bytes(2048)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Hey.", ""),
        ("헤이!", ""),
        ("Hey, hey.", ""),
        ("hey 오늘 날씨 어때?", "오늘 날씨 어때?"),
        ("ヘイ、今何時?", "今何時?"),
        ("They said hey", None),
        ("heyday", None),
        ("Computer, play music", None),
        ("안녕하세요", None),
        ("", None),
    ],
)
def test_match_wake_word(text, expected):
    assert match_wake_word(text, "hey") == expected


@pytest.mark.parametrize(
    "text",
    ["Computer.", "컴퓨터!", "コンピューター", "컴퓨터야!", "컴퓨터 씨", "컴 퓨더"],
)
def test_computer_is_matched_in_every_language(text):
    assert match_wake_word(text, "computer") == ""


def test_match_custom_wake_word():
    assert match_wake_word("Computer, stop", "computer") == "stop"
    assert match_wake_word("hey", "computer") is None


class _Mic:
    """Microphone whose utterances are already text."""

    def __init__(self, heard, busy=False):
        self.busy = busy
        self.heard = iter(heard)
        self.cleared = 0
        self.loudest = 0.0

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return None

    def utterance(self, **kwargs):
        return next(self.heard)

    def clear(self):
        self.cleared += 1

    def catch_up(self):
        return None


@pytest.fixture
def chime(monkeypatch):
    chime = Mock()
    monkeypatch.setattr(wake_word, "play_chime", chime)
    return chime


def _listen(monkeypatch, mic, **kwargs):
    monkeypatch.setattr(wake_word, "Microphone", lambda **_: mic)
    return wait_for_request(lambda audio, expect_wake_word: audio, "hey", **kwargs)


def test_speech_without_the_wake_word_is_ignored(monkeypatch, chime):
    mic = _Mic(["안녕", "hey", "몇 시야?"])
    assert _listen(monkeypatch, mic) == "몇 시야?"
    chime.assert_called_once()
    assert mic.cleared == 1


def test_request_in_the_same_breath_is_not_held_up(monkeypatch, chime):
    on_request = Mock()
    mic = _Mic(["hey what time is it"])
    assert _listen(monkeypatch, mic, on_request=on_request) == "what time is it"
    on_request.assert_called_once()
    chime.assert_not_called()


def test_silence_after_the_wake_word_requires_it_again(monkeypatch, chime):
    mic = _Mic(["hey", None, "무시", "hey 안녕"])
    assert _listen(monkeypatch, mic) == "안녕"


def test_awake_skips_the_wake_word_once(monkeypatch, chime):
    assert _listen(monkeypatch, _Mic(["그만"]), awake=True) == "그만"


def _scripted(monkeypatch, clips, answers):
    seen = []

    def transcribe(audio, expect_wake_word):
        seen.append(expect_wake_word)
        return answers[audio, expect_wake_word]

    monkeypatch.setattr(wake_word, "Microphone", lambda **_: _Mic(clips))
    return wait_for_request(transcribe, "hey"), seen


def test_only_short_clips_are_expected_to_be_the_wake_word(monkeypatch, chime):
    short, long = b"s" * 40000, b"l" * 120000
    answers = {(long, False): "안녕", (short, True): "hey", (b"r", False): "몇 시야?"}
    answers[b"r", True] = "me?"
    text, seen = _scripted(monkeypatch, [long, short, b"r"], answers)
    assert text == "몇 시야?"
    assert seen == [False, True, True, False]


def test_short_request_is_transcribed_again_without_the_hint(monkeypatch, chime):
    answers = {(b"a", True): "hey what see", (b"a", False): "헤이, 몇 시야?"}
    text, _ = _scripted(monkeypatch, [b"a"], answers)
    assert text == "몇 시야?"


def test_short_clip_only_the_hint_matches_asks_for_the_request(monkeypatch, chime):
    answers = {
        (b"a", True): "hey why?",
        (b"a", False): "해봐",
        (b"b", True): "on",
        (b"b", False): "안녕",
    }
    text, _ = _scripted(monkeypatch, [b"a", b"b"], answers)
    assert text == "안녕"
    chime.assert_called_once()


def test_calling_again_chimes_instead_of_falling_asleep(monkeypatch, chime):
    mic = _Mic(["hey", "hey", "몇 시야?"])
    assert _listen(monkeypatch, mic) == "몇 시야?"
    assert chime.call_count == 2


def test_chime_is_long_enough_for_sleeping_speakers(monkeypatch):
    device = SimpleNamespace(play=Mock(), wait=Mock())
    monkeypatch.setitem(sys.modules, "sounddevice", device)
    voice_io.play_chime()
    samples, rate = device.play.call_args.args
    assert not samples[: int(rate * 0.2)].any()
    assert len(samples) / rate > 0.6
    assert 0.3 < abs(samples).max() < 1


def _microphone(chunks):
    mic = voice_io.Microphone()
    for chunk in chunks:
        mic._chunks.put(chunk)
    return mic


def test_utterance_keeps_pre_roll_and_stops_on_silence():
    mic = _microphone([QUIET] * 50 + [LOUD] * 3 + [QUIET] * 20 + [LOUD] * 3)
    audio = mic.utterance(silence_seconds=0.5)
    with wave.open(io.BytesIO(audio)) as wav:
        # 5 pre-roll + 3 loud + 8 quiet chunks
        assert wav.getnframes() == 16 * 1024
    mic.clear()
    assert mic._chunks.empty()


def test_utterance_times_out_without_speech():
    mic = _microphone([QUIET] * 50)
    assert mic.utterance(silence_seconds=0.5, start_timeout=2) is None


def test_dead_microphone_is_reported(monkeypatch):
    monkeypatch.setattr(voice_io, "_MIC_DEAD_SECONDS", 0.01)
    with pytest.raises(RuntimeError, match="stopped sending"):
        _microphone([]).utterance(silence_seconds=0.5)


def test_play_wav_stops_when_interrupted(monkeypatch):
    device = SimpleNamespace(
        play=Mock(), stop=Mock(), get_stream=lambda: SimpleNamespace(active=True)
    )
    monkeypatch.setitem(sys.modules, "sounddevice", device)
    monkeypatch.setitem(
        sys.modules, "soundfile", SimpleNamespace(read=lambda *a, **k: ([0.0], 16000))
    )
    stop = threading.Event()
    threading.Timer(0.05, stop.set).start()
    voice_io.play_wav(b"", stop=stop)
    device.stop.assert_called_once()


def test_interrupted_reply_skips_remaining_sentences(monkeypatch):
    from contextlib import nullcontext

    pressed = threading.Event()
    played = []

    def play(audio, *, sample_rate, stop):
        played.append(audio)
        stop.set()

    monkeypatch.setattr(voice_io, "play_wav", play)
    monkeypatch.setattr(
        "openjarvis.speech.interrupt_key.space_interrupt", lambda: nullcontext(pressed)
    )
    backend = SimpleNamespace(
        backend_id="kokoro",
        synthesize=lambda text, **k: SimpleNamespace(audio=text, sample_rate=1),
    )
    session = _voice_chat.VoiceSession(JarvisConfig())
    monkeypatch.setattr(session, "get_tts_backend", lambda: backend)

    text = "This is the first sentence. This is the second sentence."
    assert _voice_chat.speak(text, MagicMock(), session) is True
    assert played == ["This is the first sentence."]


def test_wake_word_refuses_cloud_transcription(monkeypatch):
    session = _voice_chat.VoiceSession(JarvisConfig())
    monkeypatch.setattr(
        session, "get_stt_backend", lambda: SimpleNamespace(backend_id="openai")
    )
    result = _voice_chat.read_wake_input(MagicMock(), session, "hey")
    assert result is _voice_chat.VOICE_EXIT


def test_microphone_failure_is_retried(monkeypatch):
    session = _voice_chat.VoiceSession(JarvisConfig())
    monkeypatch.setattr(
        session, "get_stt_backend", lambda: SimpleNamespace(backend_id="faster-whisper")
    )
    monkeypatch.setattr(_voice_chat, "_MIC_RETRY_SECONDS", 0)
    wait = Mock(side_effect=[RuntimeError("unplugged"), "안녕"])
    monkeypatch.setattr(wake_word, "wait_for_request", wait)
    assert _voice_chat.read_wake_input(MagicMock(), session, "hey") == "안녕"


def test_wake_word_transcription_hints_at_the_word():
    backend = MagicMock()
    backend.transcribe.return_value = SimpleNamespace(text=" hey ")
    assert _voice_chat.transcribe_wake_word(backend, b"wav", "hey") == "hey"
    backend.transcribe.assert_called_once_with(
        b"wav", format="wav", language="en", hotwords="hey", quick=True
    )


def test_wake_reply_is_synthesized_once_and_spoken(monkeypatch):
    config = JarvisConfig()
    config.speech.wake_reply = "Yes, miss"
    session = _voice_chat.VoiceSession(config)
    backend = MagicMock(backend_id="windows")
    backend.synthesize.return_value = SimpleNamespace(audio=b"yes", sample_rate=16000)
    monkeypatch.setattr(session, "get_tts_backend", lambda: backend)
    play, chime = Mock(), Mock()
    monkeypatch.setattr(voice_io, "play_wav", play)
    monkeypatch.setattr(voice_io, "play_chime", chime)

    session.acknowledge_wake()
    session.acknowledge_wake()

    assert backend.synthesize.call_args.args == ("Yes, miss",)
    assert backend.synthesize.call_count == 1
    assert [call.args for call in play.call_args_list] == [(b"yes",)] * 2
    chime.assert_not_called()


@pytest.mark.parametrize("reply", ["", "Yes, miss"])
def test_tone_when_there_is_no_reply_or_it_fails(monkeypatch, reply):
    config = JarvisConfig()
    config.speech.wake_reply = reply
    session = _voice_chat.VoiceSession(config)
    backend = MagicMock(backend_id="windows")
    backend.synthesize.side_effect = RuntimeError("no voice")
    monkeypatch.setattr(session, "get_tts_backend", lambda: backend)
    chime = Mock()
    monkeypatch.setattr(voice_io, "play_chime", chime)
    session.acknowledge_wake()
    chime.assert_called_once()


def test_play_wav_surrounds_speech_with_silence(monkeypatch):
    import numpy as np

    device = SimpleNamespace(play=Mock(), wait=Mock())
    monkeypatch.setitem(sys.modules, "sounddevice", device)
    monkeypatch.setitem(
        sys.modules,
        "soundfile",
        SimpleNamespace(read=lambda *a, **k: (np.ones(10, dtype="float32"), 100)),
    )
    voice_io.play_wav(b"", lead_in=0.1)
    assert device.play.call_args.args[0].tolist() == (
        [0.0] * 10 + [1.0] * 10 + [0.0] * 40
    )


@pytest.mark.parametrize(
    ("backend_id", "expected"), [("faster-whisper", "ko,en"), ("openai", None)]
)
def test_language_list_only_reaches_faster_whisper(monkeypatch, backend_id, expected):
    config = JarvisConfig()
    config.speech.language = "ko,en"
    session = _voice_chat.VoiceSession(config)
    monkeypatch.setattr(
        session, "get_stt_backend", lambda: SimpleNamespace(backend_id=backend_id)
    )
    assert session.get_stt_language() == expected


@pytest.mark.parametrize(
    ("request_text", "start"),
    [("몇 시야?", "지금은"), ("今何時ですか", "今は"), ("What time is it?", "I can't")],
)
def test_failure_reply_uses_the_language_of_the_request(request_text, start):
    assert _voice_chat.failure_reply(request_text).startswith(start)


@pytest.mark.parametrize(("args", "spoken"), [(["--wake-word", "hey"], 1), ([], 0)])
def test_hands_free_chat_says_when_the_engine_fails(monkeypatch, args, spoken):
    from click.testing import CliRunner

    from openjarvis.cli import chat_cmd

    config = JarvisConfig()
    config.agent.default_agent = "none"
    config.agent.context_from_memory = False
    config.memory.enabled = False
    engine = MagicMock()
    engine.generate.side_effect = RuntimeError("429 quota [free]")
    speak = Mock(return_value=False)
    monkeypatch.setattr(chat_cmd, "load_config", lambda: config)
    monkeypatch.setattr(
        "openjarvis.engine.get_engine", lambda *a, **k: ("cloud", engine)
    )
    monkeypatch.setattr(
        "openjarvis.security.setup_security",
        lambda config, engine, bus: SimpleNamespace(
            engine=engine, capability_policy=None, rate_limiter=None
        ),
    )
    session = MagicMock()
    monkeypatch.setattr(chat_cmd, "VoiceSession", lambda config: session)
    # Nothing is read after the last request, which stops the listener.
    monkeypatch.setattr(
        chat_cmd, "read_wake_input", Mock(side_effect=["안녕", "대화 끝내죠"])
    )
    monkeypatch.setattr(chat_cmd, "speak", speak)
    result = CliRunner().invoke(
        chat_cmd.chat, [*args, "-m", "x"], input="안녕\n/quit\n"
    )
    assert result.exit_code == 0, result.output
    assert "429 quota [free]" in result.output
    assert engine.generate.call_count == 1
    assert speak.call_count == 2 * spoken  # the apology and the goodbye


@pytest.mark.parametrize(
    ("answer", "yes"),
    [
        *[(a, True) for a in ("응, 보내줘.", "네", "네 보내주세요", "Yes.", "はい")],
        *[(a, False) for a in ("", "...", "아니", "네, 아니 잠깐만", "보내지 마")],
        *[(a, False) for a in ("음", "안 보내", "Yes, but later", "뭐라고?")],
    ],
)
def test_only_a_clear_yes_counts(answer, yes):
    assert _voice_chat._is_yes(answer) is yes


@pytest.mark.parametrize(
    ("answers", "confirmed", "asked"),
    [
        (["응 보내줘"], True, 1),
        (["아니 하지 마"], False, 1),
        (["뭐라고?", "네"], True, 2),
        (["뭐라고?", "글쎄"], False, 2),
        ([None], False, 1),
    ],
)
def test_confirm_by_voice(monkeypatch, answers, confirmed, asked):
    heard = iter(answers)
    mic = MagicMock()
    mic.__enter__.return_value.utterance.side_effect = lambda **k: next(heard)
    monkeypatch.setattr("openjarvis.speech.voice_io.Microphone", lambda **_: mic)
    speak = Mock(return_value=False)
    monkeypatch.setattr(_voice_chat, "speak", speak)
    session = MagicMock()
    session.get_stt_backend().transcribe = lambda audio, **k: SimpleNamespace(
        text=audio
    )
    result = _voice_chat.confirm_by_voice("엄마에게 보낼까요?", MagicMock(), session)
    assert result is confirmed
    assert speak.call_count == asked


@pytest.mark.parametrize("miss", [None, ""])
def test_a_missed_request_is_asked_for_once_more(monkeypatch, chime, miss):
    ask_again, log = Mock(), []
    mic = _Mic(["hey", miss, "틀어줘"])
    assert _listen(monkeypatch, mic, ask_again=ask_again, report=log.append) == "틀어줘"
    ask_again.assert_called_once()
    chime.assert_called_once()
    assert any("nothing" in line or "No words" in line for line in log)

    ask_again.reset_mock()
    mic = _Mic(["hey", miss, miss, "무시", "hey 안녕"])
    assert _listen(monkeypatch, mic, ask_again=ask_again) == "안녕"
    ask_again.assert_called_once()


def test_steady_noise_does_not_keep_the_recording_going():
    mic = voice_io.Microphone()
    voice, noise = (struct.pack("1024h", *([v] * 1024)) for v in (8000, 700))
    for chunk in [voice] * 10 + [noise] * 200:
        mic._chunks.put(chunk)
    heard = mic.utterance(silence_seconds=1.2)
    assert len(heard) / 32000 < 2.5
    assert mic.loudest == 8000


def test_wake_reply_is_not_cut_off_by_the_answer(monkeypatch):
    session, order = _voice_chat.VoiceSession(JarvisConfig()), []

    def acknowledge():
        time.sleep(0.1)
        order.append("wake reply")

    monkeypatch.setattr(session, "acknowledge_wake", acknowledge)
    monkeypatch.setattr(_voice_chat, "_speak", lambda *a: order.append("answer"))
    session.acknowledge_request()
    _voice_chat.speak("답", MagicMock(), session)
    assert order == ["wake reply", "answer"]


@pytest.mark.parametrize(
    ("text", "language"),
    [("몇 시야?", "Korean"), ("What time is it?", "English"), ("今何時？", "Chinese")]
    + [("今何時ですか", "Japanese"), ("아이유 Good Day 틀어줘", "Korean")],
)
def test_reply_language_follows_the_request(text, language):
    assert f"Reply in {language}" in _voice_chat.reply_language_note(text)


def test_all_kanji_is_japanese_for_someone_who_speaks_japanese():
    assert "in Japanese" in _voice_chat.reply_language_note("今何時？", "ko,en,ja")
    assert "in Chinese" in _voice_chat.reply_language_note("现在几点", "zh,ja")


def test_short_korean_request_missed_by_the_hint_is_heard(monkeypatch, chime):
    clip = b"k" * 80000
    answers = {(clip, True): "Come to talk", (clip, False): "컴퓨터, 오늘 날씨 어때"}
    monkeypatch.setattr(wake_word, "Microphone", lambda **_: _Mic([clip]))
    text = wait_for_request(lambda audio, hint: answers[audio, hint], "computer")
    assert text == "오늘 날씨 어때"


@pytest.mark.parametrize(
    ("text", "start"),
    [
        *[(t, "네") for t in ("대화 끝내죠", "대화 끝내줘.", "대화 종료")],
        *[(t, "네") for t in ("이제 그만 들어", "듣기 그만해", "듣기 종료해 줘")],
        *[("Stop listening.", "Okay"), ("会話を終了して", "はい")],
        *[(t, None) for t in ("꺼줘", "그만", "노래 그만 들어", "대화", "stop")],
        *[(t, None) for t in ("대화 끝내는 방법 알려줘", "음악 멈춰", "대화 끝났어?")],
    ],
)
def test_only_a_clear_request_stops_the_listener(text, start):
    reply = _voice_chat.stop_reply(text)
    assert reply is None if start is None else reply.startswith(start)


def _sound(level, seconds):
    """A steady buzz of the given RMS level, in microphone chunks."""
    chunk = np.tile(np.array([level, -level], dtype="<i2"), 512).tobytes()
    return [chunk] * int(seconds * 16000 / 1024)


@pytest.mark.parametrize(
    ("noise", "voice", "heard"),
    [
        (19, 200, True),  # a soft voice in a quiet room
        (19, 60, False),
        (150, 400, False),  # a noisy room needs a normal voice, as before
        (150, 1500, True),
        (0, 200, True),  # a microphone that mutes background noise
    ],
)
def test_threshold_follows_the_background_noise(monkeypatch, noise, voice, heard):
    monkeypatch.setattr(voice_io, "_MIC_DEAD_SECONDS", 0.01)
    mic = voice_io.Microphone()
    for chunk in _sound(noise, 2) + _sound(voice, 1) + _sound(noise, 2):
        mic._chunks.put(chunk)
    audio = mic.utterance(silence_seconds=0.6, start_timeout=4)
    assert (audio is not None) == heard
    if heard:
        assert 1.5 < len(audio) / 32000 < 2.3
        samples = np.frombuffer(audio[44:], dtype="<i2")
        assert np.abs(samples.astype(int)).max() >= min(voice * 20, 16000) * 0.9


def test_breathing_after_a_normal_voice_does_not_delay_the_end():
    mic = voice_io.Microphone()
    for chunk in _sound(19, 1) + _sound(2000, 1) + _sound(400, 5):
        mic._chunks.put(chunk)
    assert len(mic.utterance(silence_seconds=0.6)) / 32000 < 2.3


@pytest.mark.parametrize(
    ("text", "found"),
    [
        ("네. 안녕. 컴퓨터. 네. 네.", ""),
        ("I told you. Computer! Yes", ""),
        ("컴퓨터 오늘 날씨 어때", "오늘 날씨 어때"),
        ("내 컴퓨터가 고장났어", None),
        ("안녕 안녕", None),
    ],
)
def test_wake_word_between_the_words_of_others(text, found):
    assert match_wake_word(text, "computer", anywhere=True) == found


def test_a_sound_before_the_lone_wake_word():
    assert match_wake_word("Um, computer!", "computer", lone=True) == ""
    assert match_wake_word("Um, computer!", "computer") is None
    assert match_wake_word("my computer is broken", "computer", lone=True) is None
    assert match_wake_word("I will buy a computer", "computer", lone=True) is None
    assert match_wake_word("컴퓨터야 노래 틀어줘", "computer") == "노래 틀어줘"


def test_speech_without_the_wake_word_is_not_logged(monkeypatch, chime):
    reports = []
    mic = _Mic([None, None, "안녕", "비밀 이야기", "hey 뭐해"])
    assert _listen(monkeypatch, mic, report=reports.append) == "뭐해"
    assert len(reports) == 1 and "only silence" in reports[0]


@pytest.mark.parametrize(
    ("hinted", "plain", "language", "expected"),
    [
        ("COMPUTER", "Computery", "en", "COMPUTER"),
        ("COMPUTER", "Come, butter.", "en", "Come, butter."),
        ("Computer, play", "컴퓨터야 틀어", "ko", "Computer, play"),
        ("Come here", None, None, "Come here"),
    ],
)
def test_computer_has_to_be_recognized_without_the_hint_too(
    hinted, plain, language, expected
):
    asked = []

    def transcribe(audio, **options):
        asked.append(options)
        return SimpleNamespace(text=hinted if "hotwords" in options else plain)

    backend = SimpleNamespace(transcribe=transcribe)
    text = _voice_chat.transcribe_wake_word(backend, b"", "computer", "ko,en,ja")
    assert text == expected
    if plain is None:
        assert len(asked) == 1, "nothing to confirm"
    else:
        confirming = {"format": "wav", "vad_filter": True, "quick": True}
        assert asked[1] == {**confirming, "language": language}


def test_a_lone_word_the_hint_does_not_find_does_not_wake(monkeypatch, chime):
    """Korean transcription turns "compass" into "computer"."""
    short, end = b"s" * 80000, b"e"
    answers = {(short, True): "Composal", (short, False): "컴퓨터"}
    answers |= {(end, True): "Computer, hi", (end, False): "컴퓨터 안녕"}
    monkeypatch.setattr(wake_word, "Microphone", lambda **_: _Mic([short, end]))
    on_wake = Mock()
    request = wait_for_request(
        lambda audio, expected: answers[audio, expected], "computer", on_wake=on_wake
    )
    assert request == "안녕"
    on_wake.assert_not_called()


@pytest.mark.parametrize("noise", [20, 100])
def test_a_quiet_room_does_not_depend_on_the_speech_detector(monkeypatch, noise):
    monkeypatch.setattr(voice_io, "_MIC_DEAD_SECONDS", 0.01)
    mic = voice_io.Microphone(detect_speech=lambda pcm: 0.0)
    for chunk in _sound(noise, 3) + _voice(noise * 8, 1) + _sound(noise, 2):
        mic._chunks.put(chunk)
    assert 1.3 < len(mic.utterance(silence_seconds=0.6)) / 32000 < 2.7


def test_talk_of_others_is_never_taken_as_the_request(monkeypatch, chime):
    heard = ["we said hey to my secret friend", "몇 시야?"]
    assert _listen(monkeypatch, _Mic(heard, busy=True)) == "몇 시야?"
    chime.assert_called_once()
    # Without such sound the word has to come first.
    assert _listen(monkeypatch, _Mic([*heard, "hey 안녕"])) == "안녕"


def _is_wave(pcm):
    """Stand-in for the speech detector: here speech is a sine, noise is not."""
    last = np.frombuffer(pcm, dtype="<i2")[-1024:].astype(float)
    return float(np.unique(np.abs(last)).size > 2)


def _voice(level, seconds):
    t = np.arange(int(seconds * 16000 / 1024) * 1024)
    wave = (level * 1.414 * np.sin(t * 0.1)).astype("<i2").tobytes()
    return [wave[i : i + 2048] for i in range(0, len(wave), 2048)]


@pytest.mark.parametrize("noise", [700, 1500])
def test_a_voice_is_cut_out_of_loud_noise(monkeypatch, noise):
    monkeypatch.setattr(voice_io, "_MIC_DEAD_SECONDS", 0.01)
    chunks = _sound(noise, 4) + _voice(noise * 3, 1) + _sound(noise, 4)
    without = voice_io.Microphone()
    mic = voice_io.Microphone(detect_speech=_is_wave)
    for chunk in chunks:
        without._chunks.put(chunk)
        mic._chunks.put(chunk)
    assert 1.5 < len(mic.utterance(silence_seconds=0.6)) / 32000 < 2.7
    assert mic.noisy and mic.busy
    # Loudness alone takes the noise for a voice that never ends.
    with pytest.raises(RuntimeError):
        without.utterance(silence_seconds=0.6)
        without.utterance(silence_seconds=0.6)


def test_a_cut_does_not_lose_the_word_in_the_middle(monkeypatch):
    monkeypatch.setattr(voice_io, "_MIC_DEAD_SECONDS", 0.01)
    mic = voice_io.Microphone(detect_speech=_is_wave)
    chunks = _voice(2000, 10)
    for chunk in chunks:
        mic._chunks.put(chunk)
    first = mic.utterance(silence_seconds=0.6, max_seconds=6)
    assert 5.9 < len(first) / 32000 < 6.1
    left = len(chunks) - mic._chunks.qsize()
    assert mic._carry == chunks[left - voice_io._CARRY_CHUNKS : left]


def test_old_audio_is_dropped_when_too_slow():
    mic = voice_io.Microphone()
    chunks = [bytes([i % 256, 0]) for i in range(voice_io._MAX_BACKLOG_CHUNKS + 1)]
    for chunk in chunks[:-1]:
        mic._chunks.put(chunk)
    mic.catch_up()
    assert mic._chunks.qsize() == voice_io._MAX_BACKLOG_CHUNKS
    mic._chunks.put(chunks[-1])
    mic.catch_up()
    assert mic._chunks.qsize() == voice_io._MAX_BACKLOG_CHUNKS // 3
    assert list(mic._chunks.queue)[-1] == chunks[-1]
