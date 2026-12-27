"""Alarms: when they ring, and cancelling them."""

from __future__ import annotations

import threading
from datetime import datetime

import pytest

from openjarvis.tools import alarm

NOW = datetime(2026, 5, 1, 22, 0)


@pytest.fixture
def alarms(monkeypatch):
    alarms = alarm._Alarms()
    monkeypatch.setattr(alarm, "_ALARMS", alarms)
    yield alarms
    alarms.cancel_all()


@pytest.mark.parametrize(
    ("minutes", "at", "expected"),
    [
        (3, None, datetime(2026, 5, 1, 22, 3)),
        ("0.5", None, datetime(2026, 5, 1, 22, 0, 30)),
        (None, "23:15", datetime(2026, 5, 1, 23, 15)),
        (None, "07:30", datetime(2026, 5, 2, 7, 30)),
        (None, "22:00", datetime(2026, 5, 2, 22, 0)),
        (0, None, None),
        (-1, None, None),
        (5000, None, None),
        ("nan", None, None),
        (None, "25:00", None),
        (None, None, None),
    ],
)
def test_due(minutes, at, expected):
    assert alarm._due(minutes, at, NOW) == expected


def test_rings_and_is_gone(alarms):
    rang = threading.Event()
    texts = []
    alarm.set_ringer(lambda text, stop: (texts.append(text), rang.set()))
    assert alarm.AlarmTool().execute(action="set", minutes=0.001, text="라면").success
    assert rang.wait(5)
    assert texts == ["라면"]


def test_list_and_cancel(alarms):
    texts = []
    alarm.set_ringer(lambda text, stop: texts.append(text))
    tool = alarm.AlarmTool()
    tool.execute(action="set", minutes=60, text="약 먹기")
    assert "약 먹기" in tool.execute(action="list").content
    assert "1" in tool.execute(action="cancel_all").content
    assert tool.execute(action="list").content == "No alarms."
    assert not tool.execute(action="set").success
    assert texts == []
