"""Desktop tools: open apps and websites, control sound, save notes.

They let a hands-free assistant act on the computer without a shell: each tool does
one fixed kind of thing, so a misheard request or a hostile web page cannot turn into
an arbitrary command. None of them deletes or overwrites anything.
"""

from __future__ import annotations

import json
import logging
import os
import re
import sys
import webbrowser
from pathlib import Path
from typing import Any
from urllib.parse import quote, urlsplit

import httpx

from openjarvis.core.registry import ToolRegistry
from openjarvis.core.types import ToolResult
from openjarvis.tools._stubs import BaseTool, ToolSpec

logger = logging.getLogger(__name__)

# Windows' own apps, which have no Start menu shortcut or only an English one.
_WINDOWS_APPS = {
    "calculator:": ("calculator", "계산기", "電卓"),
    "notepad.exe": ("notepad", "메모장", "メモ帳"),
    "mspaint.exe": ("paint", "그림판", "ペイント"),
    "explorer.exe": ("file explorer", "explorer", "파일 탐색기", "탐색기"),
    "ms-settings:": ("settings", "설정", "設定"),
    "microsoft.windows.camera:": ("camera", "카메라", "カメラ"),
    "ms-clock:": ("clock", "시계", "알람", "時計"),
    "ms-photos:": ("photos", "사진", "フォト"),
    "ms-windows-store:": ("microsoft store", "store", "스토어"),
}
_SHORTCUT_SUFFIXES = {".lnk", ".url", ".appref-ms"}
_UNINSTALLER = re.compile(r"uninstall|제거|삭제|アンインストール", re.IGNORECASE)

# Virtual-key codes: https://learn.microsoft.com/windows/win32/inputdev/virtual-key-codes
_MEDIA_KEYS = {
    "volume_up": 0xAF,
    "volume_down": 0xAE,
    "mute_or_unmute": 0xAD,
    "play_or_pause": 0xB3,
    "next_track": 0xB0,
    "previous_track": 0xB1,
}
_KEYEVENTF_KEYUP = 0x0002

# The first ordinary result on a YouTube results page; ads and Shorts differ.
_YOUTUBE_RESULT = re.compile(
    r'"videoRenderer":\{"videoId":"([\w-]{11})"'
    r'(?:.*?"title":\{"runs":\[\{"text":("(?:[^"\\]|\\.)*"))?',
    re.DOTALL,
)
# Windows cuts longer addresses off.
_MAX_URL_CHARS = 2000
_VOLUME_PERCENT_PER_KEY = 2


def _start(target: str) -> None:
    """Open *target* the way double-clicking it would."""
    os.startfile(target)  # type: ignore[attr-defined]  # Windows only


def _key(name: str) -> str:
    return re.sub(r"[\W_]+", "", name).casefold()


def _start_menu() -> dict[str, str]:
    """Return installed apps as ``{name: shortcut path}``."""
    apps: dict[str, str] = {}
    for variable in ("APPDATA", "PROGRAMDATA"):
        root = os.environ.get(variable)
        if not root:
            continue
        menu = Path(root) / "Microsoft" / "Windows" / "Start Menu" / "Programs"
        for path in sorted(menu.rglob("*")):
            if path.suffix.lower() in _SHORTCUT_SUFFIXES and not _UNINSTALLER.search(
                path.stem
            ):
                apps.setdefault(path.stem, str(path))
    return apps


def _apps_folder() -> dict[str, str]:
    """Return every app Windows knows, Microsoft Store apps included."""
    try:
        import pythoncom
        import win32com.client

        pythoncom.CoInitialize()
        try:
            shell = win32com.client.Dispatch("Shell.Application")
            return {
                item.Name: f"shell:AppsFolder\\{item.Path}"
                for item in shell.NameSpace("shell:AppsFolder").Items()
                if not _UNINSTALLER.search(item.Name)
            }
        finally:
            pythoncom.CoUninitialize()
    except Exception:  # pywin32 missing, or any COM failure
        logger.debug("Could not list the apps folder", exc_info=True)
        return {}


def _find_app(name: str, installed: dict[str, str]) -> tuple[str, str] | None:
    """Return ``(name, target)`` of the app called *name*."""
    wanted = _key(name)
    if not wanted:
        return None
    for target, names in _WINDOWS_APPS.items():
        if wanted in map(_key, names):
            return names[0], target
    # The shortest name containing the request is the closest: "chrome" is
    # "Google Chrome", not "Chrome Remote Desktop".
    matches = [app for app in installed if wanted in _key(app)]
    if not matches:
        return None
    best = min(matches, key=lambda app: (_key(app) != wanted, len(app)))
    return best, installed[best]


@ToolRegistry.register("open_app")
class OpenAppTool(BaseTool):
    """Open an installed Windows app by name."""

    tool_id = "open_app"

    @property
    def spec(self) -> ToolSpec:
        return ToolSpec(
            name="open_app",
            description=(
                "Open an app installed on the user's computer. If the name is not"
                " found, the result lists the installed apps: try again with the"
                " matching one."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "name": {
                        "type": "string",
                        "description": "App name, e.g. 'Chrome', '카카오톡', '메모장'.",
                    },
                },
                "required": ["name"],
            },
            category="desktop",
            required_capabilities=["system:admin"],
        )

    def execute(self, **params: Any) -> ToolResult:
        name = str(params.get("name", ""))
        if sys.platform != "win32":
            return self._result("Opening apps works on Windows only.", False)
        installed = {**_apps_folder(), **_start_menu()}
        found = _find_app(name, installed)
        if found is None:
            listing = ", ".join(sorted(installed)[:150])
            return self._result(f"No app called {name!r}. Installed: {listing}", False)
        try:
            _start(found[1])
        except OSError as exc:
            return self._result(f"Could not open {found[0]}: {exc}", False)
        return self._result(f"Opened {found[0]}.", True)

    def _result(self, content: str, success: bool) -> ToolResult:
        return ToolResult(tool_name=self.tool_id, content=content, success=success)


@ToolRegistry.register("open_website")
class OpenWebsiteTool(BaseTool):
    """Show a web page in the user's browser."""

    tool_id = "open_website"
    is_local = False

    @property
    def spec(self) -> ToolSpec:
        return ToolSpec(
            name="open_website",
            description=(
                "Show a web page in the user's browser. Also use it to show search"
                " results on a site, such as https://map.naver.com/p/search/... for"
                " places. For videos and music use play_youtube. The page"
                " content is not returned; use web_search to answer questions."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "url": {"type": "string", "description": "Full https:// address."},
                },
                "required": ["url"],
            },
            category="desktop",
            required_capabilities=["network:fetch"],
        )

    def execute(self, **params: Any) -> ToolResult:
        url = str(params.get("url", "")).strip()
        try:
            parts = urlsplit(url)
            valid = parts.scheme in ("http", "https") and bool(parts.hostname)
        except ValueError:
            valid = False
        # Only web addresses: the same call would run a file:// program.
        if not valid or "@" in parts.netloc:
            return ToolResult(
                tool_name=self.tool_id,
                content="Only http:// and https:// addresses can be opened.",
                success=False,
            )
        opened = webbrowser.open(url)
        return ToolResult(
            tool_name=self.tool_id,
            content=f"Opened {parts.hostname}." if opened else "No browser found.",
            success=opened,
        )


@ToolRegistry.register("play_youtube")
class PlayYouTubeTool(BaseTool):
    """Play the first YouTube result for a search."""

    tool_id = "play_youtube"
    is_local = False

    @property
    def spec(self) -> ToolSpec:
        return ToolSpec(
            name="play_youtube",
            description=(
                "Find a song or video on YouTube and start playing it in the user's"
                " browser."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "What to play, e.g. '아이유 좋은 날'.",
                    },
                },
                "required": ["query"],
            },
            category="desktop",
            required_capabilities=["network:fetch"],
        )

    def execute(self, **params: Any) -> ToolResult:
        query = str(params.get("query", "")).strip()
        if not query:
            return ToolResult(
                tool_name=self.tool_id, content="Nothing to search for.", success=False
            )
        results = f"https://www.youtube.com/results?search_query={quote(query)}"
        match = None
        try:
            page = httpx.get(
                results,
                headers={"User-Agent": "Mozilla/5.0"},
                timeout=10,
                follow_redirects=True,
            )
            match = _YOUTUBE_RESULT.search(page.text)
        except httpx.HTTPError as exc:
            logger.debug("YouTube search failed: %s", exc)
        if match is None:
            opened = webbrowser.open(results)
            content = "Could not pick a video, so the search results are open."
        else:
            opened = webbrowser.open(f"https://www.youtube.com/watch?v={match[1]}")
            title = json.loads(match[2]) if match[2] else query
            content = f"Playing: {title}"
        return ToolResult(
            tool_name=self.tool_id,
            content=content if opened else "No browser found.",
            success=opened,
        )


@ToolRegistry.register("draft_email")
class DraftEmailTool(BaseTool):
    """Open a filled-in Gmail message for the user to send."""

    tool_id = "draft_email"
    is_local = False

    @property
    def spec(self) -> ToolSpec:
        return ToolSpec(
            name="draft_email",
            description=(
                "Write an email: opens Gmail with the message filled in, and the user"
                " checks it and presses Send. It is not sent automatically: say so."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "to": {
                        "type": "string",
                        "description": "Email address, or empty if not known.",
                    },
                    "subject": {"type": "string"},
                    "body": {"type": "string"},
                },
                "required": ["subject", "body"],
            },
            category="desktop",
            required_capabilities=["network:fetch"],
        )

    def execute(self, **params: Any) -> ToolResult:
        to = str(params.get("to") or "").strip()
        url = "https://mail.google.com/mail/?view=cm&fs=1"
        for key, value in (
            ("to", to if "@" in to else ""),
            ("su", params.get("subject")),
            ("body", params.get("body")),
        ):
            # Browsers encode other scripts themselves. Doing it here would make
            # Korean text nine times as long.
            url += f"&{key}=" + "".join(
                quote(c, safe="") if c.isascii() else c for c in str(value or "")
            )
        if len(url) > _MAX_URL_CHARS:
            return ToolResult(
                tool_name=self.tool_id,
                content="Too long for this. Use write_note for the text instead.",
                success=False,
            )
        opened = webbrowser.open(url)
        return ToolResult(
            tool_name=self.tool_id,
            content=(
                "The email is open in Gmail, not sent yet."
                if opened
                else "No browser found."
            ),
            success=opened,
        )


@ToolRegistry.register("media_control")
class MediaControlTool(BaseTool):
    """Press the keyboard's volume and media keys."""

    tool_id = "media_control"

    @property
    def spec(self) -> ToolSpec:
        return ToolSpec(
            name="media_control",
            description=(
                "Change the computer's volume, or play, pause and skip the music or"
                " video that is already open."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "action": {"type": "string", "enum": list(_MEDIA_KEYS)},
                    "percent": {
                        "type": "integer",
                        "description": "How much to change the volume by. Default 10.",
                    },
                },
                "required": ["action"],
            },
            category="desktop",
            required_capabilities=["system:admin"],
        )

    def execute(self, **params: Any) -> ToolResult:
        action = str(params.get("action", ""))
        if sys.platform != "win32" or action not in _MEDIA_KEYS:
            return ToolResult(
                tool_name=self.tool_id,
                content=(
                    f"Unknown action {action!r}."
                    if action not in _MEDIA_KEYS
                    else "Media control works on Windows only."
                ),
                success=False,
            )
        presses = 1
        if action.startswith("volume"):
            try:
                percent = int(params.get("percent") or 10)
            except (TypeError, ValueError):
                percent = 10
            presses = max(1, min(percent, 100) // _VOLUME_PERCENT_PER_KEY)
        self._press(_MEDIA_KEYS[action], presses)
        return ToolResult(tool_name=self.tool_id, content="Done.", success=True)

    @staticmethod
    def _press(key: int, times: int) -> None:
        import ctypes

        user32 = ctypes.windll.user32  # type: ignore[attr-defined]
        for _ in range(times):
            user32.keybd_event(key, 0, 0, 0)
            user32.keybd_event(key, 0, _KEYEVENTF_KEYUP, 0)


@ToolRegistry.register("write_note")
class WriteNoteTool(BaseTool):
    """Save text as a new note and show it."""

    tool_id = "write_note"

    @property
    def spec(self) -> ToolSpec:
        return ToolSpec(
            name="write_note",
            description=(
                "Write something for the user, such as a memo, list, message draft,"
                " letter or report: saves it as a new text file and opens it on"
                " screen. Put the complete text in 'content'; do not read it aloud"
                " afterwards."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "title": {"type": "string", "description": "Short file title."},
                    "content": {"type": "string", "description": "The full text."},
                },
                "required": ["title", "content"],
            },
            category="desktop",
            required_capabilities=["file:write"],
        )

    def execute(self, **params: Any) -> ToolResult:
        content = str(params.get("content", ""))
        if not content.strip():
            return ToolResult(
                tool_name=self.tool_id, content="The note is empty.", success=False
            )
        # Letters, digits, spaces and dashes only, so a title is never a path.
        title = re.sub(r"[^\w \-]+", " ", str(params.get("title", "")))
        title = " ".join(title.split())[:60].strip() or "note"
        folder = Path.home() / "OpenJarvis Notes"
        folder.mkdir(exist_ok=True)
        number = 1
        while True:
            # The prefix keeps names Windows reserves, such as "CON", usable.
            suffix = f" ({number})" if number > 1 else ""
            path = folder / f"Note - {title}{suffix}.txt"
            try:
                # "x" never replaces an earlier note.
                with open(path, "x", encoding="utf-8-sig") as file:
                    file.write(content)
                break
            except FileExistsError:
                number += 1
        shown = False
        if sys.platform == "win32":
            try:
                _start(str(path))
                shown = True
            except OSError:
                pass
        state = "Saved and opened" if shown else "Saved"
        return ToolResult(
            tool_name=self.tool_id, content=f"{state}: {path}", success=True
        )


__all__ = [
    "DraftEmailTool",
    "MediaControlTool",
    "OpenAppTool",
    "OpenWebsiteTool",
    "PlayYouTubeTool",
    "WriteNoteTool",
]
