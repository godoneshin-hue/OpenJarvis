"""The user's events and homework, and reminders of them before they are due.

Events come from what the user tells the assistant, and from a timetable in the
notes of the assistant (``MEMORY.md``): lines such as ``- 3/2 Mon: 1교시 Math`` or
``- 3/2 Mon 15:10-16:40 English test``.
"""

from __future__ import annotations

import json
import logging
import re
import threading
import time
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Callable, Optional

from openjarvis.core.config import DEFAULT_CONFIG_DIR
from openjarvis.core.registry import ToolRegistry
from openjarvis.core.types import ToolResult
from openjarvis.tools._stubs import BaseTool, ToolSpec

logger = logging.getLogger(__name__)

_PLAN_FILE = DEFAULT_CONFIG_DIR / "plan.json"
_MEMORY_FILE = DEFAULT_CONFIG_DIR / "MEMORY.md"
_REMIND_MINUTES = 10
_MAX_REMIND_MINUTES = 24 * 60
# Homework is remembered the evening before, while there is time to do it.
_EVENING, _LATEST = 18, 23
_CHECK_SECONDS = 15
_WEEKDAYS = ("mon", "tue", "wed", "thu", "fri", "sat", "sun")

_DAY = r"(\d{1,2})/(\d{1,2})\s*[^\W\d]*"
_CLOCK = r"(\d{1,2}:\d{2})(?:\s*[-~]\s*\d{1,2}:\d{2})?"
_WHEN = re.compile(rf"\s*,?\s*{_DAY}(?:\s+{_CLOCK})?")
_PERIOD = re.compile(rf"(\d+)\s*교시\s*{_CLOCK}")
_RANGE = re.compile(r"\((\d{4}-\d{2}-\d{2})\s*~\s*(\d{4}-\d{2}-\d{2})\)")
_TESTS = re.compile(r"\s*(?:시험|tests?|exams?|試験|テスト)\s*:?\s*$", re.I)

_PHRASES = {
    "ko": {
        "minutes": "{n}분 뒤에 일정이 있어요. {what}.",
        "hours": "{n}시간 뒤에 일정이 있어요. {what}.",
        "now": "지금 일정이 있어요. {what}.",
        "homework": "내일까지 할 게 있어요. {what}.",
        "test": "시험, {what}",
    },
    "ja": {
        "minutes": "{n}分後に予定があります。{what}。",
        "hours": "{n}時間後に予定があります。{what}。",
        "now": "予定の時間です。{what}。",
        "homework": "明日までにやることがあります。{what}。",
        "test": "テスト、{what}",
    },
    "en": {
        "minutes": "In {n} minutes: {what}.",
        "hours": "In {n} hours: {what}.",
        "now": "It is time for: {what}.",
        "homework": "Due tomorrow: {what}.",
        "test": "test, {what}",
    },
}


@dataclass(frozen=True, slots=True)
class Event:
    """Something that starts at a certain time."""

    start: datetime
    title: str
    remind_minutes: int = _REMIND_MINUTES
    test: bool = False


def _date(month: str, day: str, near: date) -> Optional[date]:
    """Return the date without a year that is closest to *near*."""
    found = []
    for year in (near.year - 1, near.year, near.year + 1):
        try:
            found.append(date(year, int(month), int(day)))
        except ValueError:
            continue
    return min(found, key=lambda one: abs(one - near), default=None)


def _at(day: date, clock: str) -> Optional[datetime]:
    try:
        return datetime.combine(day, datetime.strptime(clock, "%H:%M").time())
    except ValueError:
        return None


def timetable_events(text: str, today: date) -> list[Event]:
    """Read the dated lines of a timetable; anything else is skipped."""
    events: list[Event] = []
    periods = {number: clock for number, clock in _PERIOD.findall(text)}
    near, tests = today, False
    for line in text.splitlines():
        if in_range := _RANGE.search(line):
            near = date.fromisoformat(in_range[1])
        if line.startswith("#"):
            tests = False
        if _TESTS.match(line):
            tests = True
        if not (item := re.match(r"\s*[-*]\s+(?=\d)", line)):
            continue
        rest = line[item.end() :]
        days: list[tuple[date, Optional[str]]] = []
        while when := _WHEN.match(rest):
            day = _date(when[1], when[2], near)
            if day is None:
                break
            days.append((day, when[3]))
            rest = rest[when.end() :]
        if not days:
            continue
        rest = rest.lstrip(" :")
        if days[-1][1] is None:  # "3/2 Mon: 1교시 Math / 13:30-14:10 Reading"
            for part in re.split(r"\s+/\s+", rest):
                if period := re.match(r"(\d+)\s*교시\s*(.+)", part):
                    clock, title = periods.get(period[1]), period[2]
                elif timed := re.match(rf"{_CLOCK}\s*(.+)", part):
                    clock, title = timed[1], timed[2]
                else:
                    continue
                for day, _ in days:
                    if clock and (start := _at(day, clock)):
                        events.append(Event(start, title.strip()))
            continue
        # "3/2 Mon, 3/3 Tue 10:30-12:00 Math, written": the first has that time too.
        clock = None
        title = rest.split(",")[0].strip() if tests else rest.strip()
        for day, own_clock in reversed(days):
            clock = own_clock or clock
            if title and clock and (start := _at(day, clock)):
                events.append(Event(start, title, test=tests))
    return events


class Plan:
    """What the user asked to remember, in a file on this computer."""

    def __init__(self, file: Path, memory: Path) -> None:
        self._file = file
        self._memory = memory
        self._lock = threading.Lock()

    def entries(self) -> list[dict[str, Any]]:
        try:
            entries = json.loads(self._file.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return []
        except (OSError, ValueError):
            logger.warning("Cannot read %s", self._file, exc_info=True)
            return []
        return [one for one in entries if isinstance(one, dict) and one.get("title")]

    def _save(self, entries: list[dict[str, Any]]) -> None:
        self._file.parent.mkdir(parents=True, exist_ok=True)
        partial = self._file.with_suffix(".new")
        partial.write_text(
            json.dumps(entries, ensure_ascii=False, indent=1), encoding="utf-8"
        )
        partial.replace(self._file)

    def add(self, entry: dict[str, Any]) -> None:
        with self._lock:
            if self._file.exists() and not self.entries():
                # Unreadable or empty: keep what is there before writing anew.
                self._file.replace(self._file.with_suffix(".bak"))
            self._save([*self.entries(), entry])

    def remove(self, title: str) -> list[str]:
        """Remove the entries whose title contains *title*; return their titles."""
        wanted = "".join(title.lower().split())
        with self._lock:
            entries = self.entries()
            gone = [
                one
                for one in entries
                if wanted and wanted in "".join(str(one["title"]).lower().split())
            ]
            if gone:
                self._save([one for one in entries if one not in gone])
        return [str(one["title"]) for one in gone]

    def events(self, now: datetime, days: int = 8) -> list[Event]:
        """Return the events from today on, without those that need no reminder."""
        found = []
        for one in self.entries():
            if one.get("homework") or not (clock := one.get("time")):
                continue
            remind = int(one.get("remind_minutes", _REMIND_MINUTES))
            for offset in range(days):
                day = now.date() + timedelta(days=offset)
                if one.get("date") == day.isoformat() or (
                    not one.get("date") and day.weekday() in one.get("weekdays", ())
                ):
                    if start := _at(day, clock):
                        found.append(Event(start, str(one["title"]), remind))
        try:
            text = self._memory.read_text(encoding="utf-8")
        except (OSError, ValueError):
            text = ""
        last = now.date() + timedelta(days=days)
        found += [
            event
            for event in timetable_events(text, now.date())
            if now.date() <= event.start.date() < last
        ]
        return sorted(set(found), key=lambda event: (event.start, not event.test))

    def homework(self) -> list[tuple[date, str, datetime]]:
        """Return when homework is due, what it is, and when to remember it."""
        found = []
        for one in self.entries():
            if not one.get("homework"):
                continue
            try:
                due = date.fromisoformat(one["date"])
                added = datetime.fromisoformat(one["added"])
            except (KeyError, TypeError, ValueError):
                continue
            evening = datetime.combine(due, datetime.min.time())
            remind = evening - timedelta(hours=24 - _EVENING)
            # Not right after the user said it.
            remind = max(remind, added + timedelta(hours=2))
            found.append((due, str(one["title"]), remind))
        return sorted(found)


_PLAN = Plan(_PLAN_FILE, _MEMORY_FILE)


class Reminders:
    """Say what is about to start, once."""

    def __init__(self, plan: Plan, say: Callable[[str], None], language: str) -> None:
        self._plan = plan
        self._say = say
        self._phrases = _PHRASES.get(language, _PHRASES["en"])
        self._said: set[tuple[Any, ...]] = set()

    def due(self, now: datetime) -> list[str]:
        """Return the sentences to say now, and remember that they were said."""
        starts: dict[datetime, list[Event]] = {}
        for event in self._plan.events(now, days=3):
            remind = event.start - timedelta(minutes=event.remind_minutes)
            # Late rather than never, if the computer was off or asleep.
            if not remind <= now < event.start + timedelta(minutes=1):
                continue
            key = (event.start, event.title)
            if key not in self._said:
                self._said.add(key)
                starts.setdefault(event.start, []).append(event)
        sentences = []
        for start, events in sorted(starts.items()):
            minutes = max(0, round((start - now).total_seconds() / 60))
            what = ", ".join(
                self._phrases["test"].format(what=event.title)
                if event.test
                else event.title
                for event in events
            )
            kind = "minutes" if minutes else "now"
            if minutes >= 60 and minutes % 60 == 0:
                kind, minutes = "hours", minutes // 60
            sentences.append(self._phrases[kind].format(n=minutes, what=what))
        tomorrow = now.date() + timedelta(days=1)
        homework = []
        for due, title, remind in self._plan.homework():
            key = (due, title, "homework")
            if due == tomorrow and remind <= now and now.hour < _LATEST:
                if key not in self._said:
                    self._said.add(key)
                    homework.append(title)
        if homework:
            what = ", ".join(homework)
            sentences.append(self._phrases["homework"].format(what=what))
        return sentences

    def run(self) -> None:
        while True:
            try:
                for sentence in self.due(datetime.now()):
                    self._say(sentence)
            except Exception:  # must not end the reminders of the whole day
                logger.warning("Could not remind of the plan", exc_info=True)
            time.sleep(_CHECK_SECONDS)


def start_reminders(say: Callable[[str], None], language: str) -> None:
    """Remind of what is planned from now on, with *say*."""
    threading.Thread(
        target=Reminders(_PLAN, say, language).run, name="reminders", daemon=True
    ).start()


@ToolRegistry.register("planner")
class PlannerTool(BaseTool):
    """Remember events and homework, and say them again in time."""

    tool_id = "planner"

    @property
    def spec(self) -> ToolSpec:
        return ToolSpec(
            name="planner",
            description=(
                "The user's plan: classes, appointments, homework, things to bring."
                " Use it when the user mentions something to do on another day or"
                " every week, or asks what is planned. The user is reminded aloud"
                " before an event, and of homework the evening before it is due."
                " Work out dates from the current date. For a timer or an alarm"
                " within 24 hours use 'alarm' instead."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["add_event", "add_homework", "list", "remove"],
                    },
                    "title": {
                        "type": "string",
                        "description": (
                            "What it is, short, in the user's language, e.g. '수학"
                            " 숙제'. To remove: part of the title."
                        ),
                    },
                    "date": {
                        "type": "string",
                        "description": "YYYY-MM-DD: the day, or when homework is due.",
                    },
                    "weekdays": {
                        "type": "array",
                        "items": {"type": "string", "enum": list(_WEEKDAYS)},
                        "description": "Instead of 'date', for an event every week.",
                    },
                    "time": {
                        "type": "string",
                        "description": "Start of an event, 24-hour, e.g. '15:30'.",
                    },
                    "remind_minutes": {
                        "type": "integer",
                        "description": "Minutes before the event; 10 if not given.",
                    },
                },
                "required": ["action"],
            },
            category="desktop",
            required_capabilities=["schedule:create"],
        )

    def execute(self, **params: Any) -> ToolResult:
        now = datetime.now()
        action = params.get("action")
        title = " ".join(str(params.get("title") or "").split())[:200]
        if action == "list":
            return self._result(self._list(now), True)
        if not title:
            return self._result("Give a 'title'.", False)
        if action == "remove":
            gone = _PLAN.remove(title)
            if gone:
                return self._result(f"Removed: {', '.join(gone)}.", True)
            return self._result("Nothing the user added has that title.", False)
        if action not in ("add_event", "add_homework"):
            return self._result("Unknown 'action'.", False)
        entry: dict[str, Any] = {
            "title": title,
            "added": now.isoformat(timespec="seconds"),
        }
        day = None
        if params.get("date"):
            try:
                day = date.fromisoformat(str(params["date"]).strip())
            except ValueError:
                return self._result("'date' must be YYYY-MM-DD.", False)
            if day < now.date():
                return self._result(f"{day} is over. Today is {now:%Y-%m-%d}.", False)
            entry["date"] = day.isoformat()
        if action == "add_homework":
            if day is None:
                return self._result("Give the 'date' it is due.", False)
            entry["homework"] = True
            _PLAN.add(entry)
            saved = f"Saved: {title}, due {day:%A %Y-%m-%d}"
            last_chance = datetime.combine(day, datetime.min.time()) - timedelta(
                hours=24 - _LATEST
            )
            if now + timedelta(hours=2) >= last_chance:
                return self._result(f"{saved}. It is too late for a reminder.", True)
            return self._result(f"{saved}. Reminder the evening before.", True)
        given = params.get("weekdays") or []
        given = [given] if isinstance(given, str) else given
        weekdays = [str(one).strip().lower()[:3] for one in given]
        if day is None and (
            not weekdays or any(one not in _WEEKDAYS for one in weekdays)
        ):
            return self._result("Give a 'date' or 'weekdays'.", False)
        start = _at(now.date(), str(params.get("time") or "").strip())
        if start is None:
            return self._result("Give the 'time' as HH:MM. Ask the user for it.", False)
        entry["time"] = f"{start:%H:%M}"
        if day is None:
            entry["weekdays"] = sorted({_WEEKDAYS.index(one) for one in weekdays})
        elif _at(day, entry["time"]) <= now:
            return self._result("That time is over.", False)
        try:
            asked = params.get("remind_minutes")
            remind = _REMIND_MINUTES if asked is None else int(asked)
        except (TypeError, ValueError):
            remind = _REMIND_MINUTES
        entry["remind_minutes"] = min(max(remind, 0), _MAX_REMIND_MINUTES)
        _PLAN.add(entry)
        when = f"{day:%A %Y-%m-%d}" if day else "every " + ", ".join(weekdays)
        return self._result(
            f"Saved: {title}, {when} {entry['time']}, reminder "
            f"{entry['remind_minutes']} minutes before.",
            True,
        )

    def _list(self, now: datetime) -> str:
        lines = [
            f"{event.start:%A %m-%d %H:%M} {event.title}"
            + (" (test)" if event.test else "")
            for event in _PLAN.events(now)
            if event.start >= now
        ]
        lines += [
            f"due {due:%A %m-%d}: {title}"
            for due, title, _ in _PLAN.homework()
            if due >= now.date()
        ]
        return "\n".join(lines) or "Nothing is planned for the next 8 days."

    def _result(self, content: str, success: bool) -> ToolResult:
        return ToolResult(tool_name=self.tool_id, content=content, success=success)


__all__ = ["PlannerTool", "Reminders", "start_reminders", "timetable_events"]
