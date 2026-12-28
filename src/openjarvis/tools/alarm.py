"""Alarms and timers that ring while the assistant is running."""

from __future__ import annotations

import logging
import threading
from datetime import datetime, timedelta
from typing import Any, Callable, Optional

from openjarvis.core.registry import ToolRegistry
from openjarvis.core.types import ToolResult
from openjarvis.tools._stubs import BaseTool, ToolSpec

logger = logging.getLogger(__name__)

_MAX_MINUTES = 24 * 60
_STUDY_MINUTES, _BREAK_MINUTES = 25, 5
_MAX_ROUNDS = 12
_STUDY_PHRASES = {
    "ko": (
        "{n}분 끝! {b}분 쉬어요.",
        "다시 시작해요. {n}분이에요.",
        "공부 끝! 수고했어요.",
    ),
    "ja": (
        "{n}分終了!{b}分休みましょう。",
        "再開です。{n}分です。",
        "終了!お疲れさまでした。",
    ),
    "en": ("{n} minutes done. Rest for {b}.", "Back to it, {n} minutes.", "All done!"),
}

# Rings with the text to say, until the event is set.
Ringer = Callable[[str, threading.Event], None]
# Says something once.
Announcer = Callable[[str], None]


def _print_alarm(text: str, stop: threading.Event) -> None:
    print(f"\a\n[alarm] {text}")


class _Alarms:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._pending: list[tuple[datetime, str, threading.Event]] = []
        self.ringer: Ringer = _print_alarm
        self.announcer: Optional[Announcer] = None

    def add(self, due: datetime, text: str, *, once: bool = False) -> None:
        """Ring at *due*, or with *once* only say *text*."""
        entry = (due, text, threading.Event())
        with self._lock:
            self._pending.append(entry)
        threading.Thread(
            target=self._wait, args=(entry, once), name="alarm", daemon=True
        ).start()

    def _wait(self, entry: tuple[datetime, str, threading.Event], once: bool) -> None:
        due, text, cancelled = entry
        # Checked against the clock, so an alarm survives the computer sleeping.
        while (left := (due - datetime.now()).total_seconds()) > 0:
            if cancelled.wait(min(left, 5)):
                return
        try:
            if once and self.announcer is not None:
                self.announcer(text)
            else:
                self.ringer(text, cancelled)
        except Exception:
            logger.warning("Could not ring the alarm", exc_info=True)
        finally:
            with self._lock:
                if entry in self._pending:
                    self._pending.remove(entry)

    def list(self) -> list[tuple[datetime, str]]:
        with self._lock:
            return sorted((due, text) for due, text, _ in self._pending)

    def cancel_all(self) -> int:
        with self._lock:
            entries, self._pending = self._pending, []
        for _, _, cancelled in entries:
            cancelled.set()
        return len(entries)


_ALARMS = _Alarms()


def set_ringer(ringer: Ringer) -> None:
    """Choose how alarms ring in this process."""
    _ALARMS.ringer = ringer


def set_announcer(announcer: Announcer) -> None:
    """Choose how this process says something once, without ringing."""
    _ALARMS.announcer = announcer


def _whole(value: Any, default: int, highest: int) -> int:
    try:
        number = round(float(value))
    except (OverflowError, TypeError, ValueError):
        return default
    return number if 1 <= number <= highest else default


def _study(minutes: int, pause: int, rounds: int, language: str, now: datetime) -> str:
    """Say when to rest and when to go on; return when it ends."""
    rest, go_on, done = _STUDY_PHRASES.get(language, _STUDY_PHRASES["en"])
    due = now
    for number in range(1, rounds + 1):
        due += timedelta(minutes=minutes)
        last = number == rounds
        text = done if last else rest.format(n=minutes, b=pause)
        _ALARMS.add(due, text, once=True)
        if not last:
            due += timedelta(minutes=pause)
            _ALARMS.add(due, go_on.format(n=minutes), once=True)
    return (
        f"Study timer: {rounds} x {minutes} minutes with {pause}-minute breaks, "
        f"until {due:%H:%M}. The user hears when to rest and when to go on."
    )


def _due(minutes: Any, at: Any, now: datetime) -> Optional[datetime]:
    """When to ring, or None if neither value makes sense."""
    try:
        if at:
            clock = datetime.strptime(str(at).strip(), "%H:%M")
            due = now.replace(
                hour=clock.hour, minute=clock.minute, second=0, microsecond=0
            )
            return due if due > now else due + timedelta(days=1)
        if 0 < float(minutes) <= _MAX_MINUTES:
            return now + timedelta(minutes=float(minutes))
    except (TypeError, ValueError):
        pass
    return None


@ToolRegistry.register("alarm")
class AlarmTool(BaseTool):
    """Set, list or cancel alarms and timers."""

    tool_id = "alarm"

    @property
    def spec(self) -> ToolSpec:
        return ToolSpec(
            name="alarm",
            description=(
                "Set an alarm, timer or reminder within the next 24 hours, list them,"
                " or cancel all of them. To set one, give 'minutes' from now or the"
                " clock time 'at', not both. For studying or working with breaks, use"
                " the action 'study'."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["set", "study", "list", "cancel_all"],
                    },
                    "minutes": {
                        "type": "number",
                        "description": (
                            "Minutes from now; 0.5 is 30 seconds. For 'study': the"
                            " length of one round, 25 if not given."
                        ),
                    },
                    "at": {
                        "type": "string",
                        "description": "24-hour local time, e.g. '07:30'.",
                    },
                    "break_minutes": {
                        "type": "integer",
                        "description": "For 'study': 5 if not given.",
                    },
                    "rounds": {
                        "type": "integer",
                        "description": "For 'study': how many; 1 if not given.",
                    },
                    "language": {
                        "type": "string",
                        "enum": list(_STUDY_PHRASES),
                        "description": "For 'study': the user's language.",
                    },
                    "text": {
                        "type": "string",
                        "description": (
                            "Short sentence to say when it rings, in the user's"
                            " language, e.g. '라면 다 됐어요.'"
                        ),
                    },
                },
                "required": ["action"],
            },
            category="desktop",
            required_capabilities=["schedule:create"],
        )

    def execute(self, **params: Any) -> ToolResult:
        action = params.get("action")
        if action == "list":
            alarms = [f"{due:%m-%d %H:%M:%S} {text}" for due, text in _ALARMS.list()]
            return self._result("\n".join(alarms) or "No alarms.", True)
        if action == "cancel_all":
            return self._result(f"Cancelled {_ALARMS.cancel_all()} alarm(s).", True)
        if action == "study":
            minutes = _whole(params.get("minutes"), _STUDY_MINUTES, 180)
            pause = _whole(params.get("break_minutes"), _BREAK_MINUTES, 60)
            rounds = _whole(params.get("rounds"), 1, _MAX_ROUNDS)
            language = str(params.get("language") or "ko")
            return self._result(
                _study(minutes, pause, rounds, language, datetime.now()), True
            )
        due = _due(params.get("minutes"), params.get("at"), datetime.now())
        if action != "set" or due is None:
            return self._result("Give 'minutes' (up to 1440) or 'at' as HH:MM.", False)
        _ALARMS.add(due, str(params.get("text") or "알람이에요."))
        return self._result(f"Set for {due:%m-%d %H:%M:%S}.", True)

    def _result(self, content: str, success: bool) -> ToolResult:
        return ToolResult(tool_name=self.tool_id, content=content, success=success)


__all__ = ["AlarmTool", "set_announcer", "set_ringer"]
