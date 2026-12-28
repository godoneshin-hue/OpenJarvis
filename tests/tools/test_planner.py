"""The plan: reading a timetable, reminders, and what the user adds."""

from __future__ import annotations

import json
from datetime import datetime, timedelta

import pytest

from openjarvis.tools import planner

NOW = datetime(2026, 12, 30, 9, 0)
TIMETABLE = """
Likes tea.
## Timetable (2026-12-28 ~ 2027-01-01)
Every day: 1교시 10:30-12:00, lunch, 2교시 13:30-15:00
- 12/30 수: 1교시 Math / 2교시 C1 Art, C2 Music / 5교시 Nothing
- 12/31 목: 13:30-14:10 Reading / 14:15-15:00 Speaking
- 1/1 금: 수업 없음
시험:
- 12/30 수, 1/2 토 10:30-12:00 Biology, written, chapters 1-3
- 13/45 what
"""


@pytest.fixture
def plan(tmp_path, monkeypatch):
    memory = tmp_path / "MEMORY.md"
    memory.write_text(TIMETABLE, encoding="utf-8")
    plan = planner.Plan(tmp_path / "plan.json", memory)
    monkeypatch.setattr(planner, "_PLAN", plan)
    return plan


class _Now(datetime):
    @classmethod
    def now(cls, tz=None):
        return NOW


@pytest.fixture
def tool(plan, monkeypatch):
    monkeypatch.setattr(planner, "datetime", _Now)
    return planner.PlannerTool()


def test_timetable_in_the_notes():
    events = planner.timetable_events(TIMETABLE, NOW.date())
    assert [(f"{e.start:%Y-%m-%d %H:%M}", e.title, e.test) for e in events] == [
        ("2026-12-30 10:30", "Math", False),
        ("2026-12-30 13:30", "C1 Art, C2 Music", False),
        ("2026-12-31 13:30", "Reading", False),
        ("2026-12-31 14:15", "Speaking", False),
        ("2027-01-02 10:30", "Biology", True),
        ("2026-12-30 10:30", "Biology", True),
    ]
    assert planner.timetable_events("- 3/2 cups of tea\n- 1/2 half", NOW.date()) == []


def test_reminds_once_and_late_rather_than_never(plan):
    reminders = planner.Reminders(plan, lambda text: None, "en")
    at = NOW.replace(hour=10, minute=19)
    assert reminders.due(at) == []
    assert reminders.due(at + timedelta(minutes=1)) == [
        "In 10 minutes: test, Biology, Math."
    ]
    assert reminders.due(at + timedelta(minutes=2)) == []
    # The computer was turned on after the reminder was due.
    late = planner.Reminders(plan, lambda text: None, "ko")
    assert late.due(at + timedelta(minutes=7)) == [
        "4분 뒤에 일정이 있어요. 시험, Biology, Math."
    ]
    over = planner.Reminders(plan, lambda text: None, "ko")
    assert over.due(at + timedelta(minutes=20)) == []


def test_homework_the_evening_before(plan, tool):
    assert tool.execute(
        action="add_homework", title="수학 숙제", date="2027-01-01"
    ).success
    reminders = planner.Reminders(plan, lambda text: None, "ko")
    assert reminders.due(datetime(2026, 12, 30, 19, 0)) == []
    assert reminders.due(datetime(2026, 12, 31, 17, 59)) == []
    evening = datetime(2026, 12, 31, 18, 0)
    assert reminders.due(evening) == ["내일까지 할 게 있어요. 수학 숙제."]
    assert reminders.due(evening + timedelta(minutes=1)) == []


def test_event_every_week_and_at_another_time(plan, tool):
    result = tool.execute(
        action="add_event",
        title="Piano",
        weekdays=["wed", "Friday"],
        time="17:00",
        remind_minutes=60,
    )
    assert result.success, result.content
    reminders = planner.Reminders(plan, lambda text: None, "en")
    for day in (30, 32):
        at = datetime(2026, 12, 1) + timedelta(days=day - 1, hours=16)
        assert reminders.due(at) == ["In 1 hours: Piano."]
    listed = tool.execute(action="list").content
    assert "Piano" in listed and "Biology (test)" in listed
    assert tool.execute(action="remove", title="piano").success
    assert "Piano" not in tool.execute(action="list").content


@pytest.mark.parametrize(
    "arguments",
    [
        {"action": "add_event", "title": "x", "date": "2026-12-31"},
        {"action": "add_event", "title": "x", "time": "10:00"},
        {"action": "add_event", "title": "x", "date": "2026-12-30", "time": "08:00"},
        {"action": "add_event", "title": "x", "date": "2025-12-30", "time": "08:00"},
        {"action": "add_event", "title": "x", "weekdays": ["someday"], "time": "8:00"},
        {"action": "add_homework", "title": "x"},
        {"action": "add_homework", "title": "x", "date": "tomorrow"},
        {"action": "add_event", "date": "2026-12-31", "time": "10:00"},
        {"action": "remove", "title": "Math"},
        {"action": "explode", "title": "x"},
    ],
)
def test_what_does_not_make_sense_is_not_saved(plan, tool, arguments):
    assert not tool.execute(**arguments).success
    assert plan.entries() == []


def test_a_damaged_file_is_kept(plan, tool, tmp_path):
    (tmp_path / "plan.json").write_text("{broken", encoding="utf-8")
    assert plan.events(NOW)  # the timetable still works
    tool.execute(action="add_homework", title="Essay", date="2027-01-04")
    assert (tmp_path / "plan.bak").read_text(encoding="utf-8") == "{broken"
    saved = json.loads((tmp_path / "plan.json").read_text(encoding="utf-8"))
    assert [one["title"] for one in saved] == ["Essay"]
