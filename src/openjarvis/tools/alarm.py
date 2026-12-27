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

# Rings with the text to say, until the event is set.
Ringer = Callable[[str, threading.Event], None]


def _print_alarm(text: str, stop: threading.Event) -> None:
    print(f"\a\n[alarm] {text}")


class _Alarms:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._pending: list[tuple[datetime, str, threading.Event]] = []
        self.ringer: Ringer = _print_alarm

    def add(self, due: datetime, text: str) -> None:
        entry = (due, text, threading.Event())
        with self._lock:
            self._pending.append(entry)
        threading.Thread(
            target=self._wait, args=(entry,), name="alarm", daemon=True
        ).start()

    def _wait(self, entry: tuple[datetime, str, threading.Event]) -> None:
        due, text, cancelled = entry
        # Checked against the clock, so an alarm survives the computer sleeping.
        while (left := (due - datetime.now()).total_seconds()) > 0:
            if cancelled.wait(min(left, 5)):
                return
        try:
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
                " clock time 'at', not both."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "action": {"type": "string", "enum": ["set", "list", "cancel_all"]},
                    "minutes": {
                        "type": "number",
                        "description": "Minutes from now; 0.5 is 30 seconds.",
                    },
                    "at": {
                        "type": "string",
                        "description": "24-hour local time, e.g. '07:30'.",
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
        due = _due(params.get("minutes"), params.get("at"), datetime.now())
        if action != "set" or due is None:
            return self._result("Give 'minutes' (up to 1440) or 'at' as HH:MM.", False)
        _ALARMS.add(due, str(params.get("text") or "알람이에요."))
        return self._result(f"Set for {due:%m-%d %H:%M:%S}.", True)

    def _result(self, content: str, success: bool) -> ToolResult:
        return ToolResult(tool_name=self.tool_id, content=content, success=success)


__all__ = ["AlarmTool", "set_ringer"]
