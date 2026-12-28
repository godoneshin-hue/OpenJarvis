"""Start the background listener without a terminal: at sign-in, or by its icon.

Windows runs this through ``pythonw.exe``, which has no window and no output.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

from openjarvis.core.config import DEFAULT_CONFIG_DIR

_LOG_FILE = DEFAULT_CONFIG_DIR / "autostart.log"
_ICON_FILE = DEFAULT_CONFIG_DIR / "character" / "icon.ico"
_ICON_SIZES = [(size, size) for size in (16, 32, 48, 256)]
_CHARACTER_SECONDS = 10
_ARGUMENTS = "-m openjarvis.cli._autostart"


def _folders() -> tuple[Path, Path]:
    """Return the user's own Startup folder and desktop."""
    from win32com.shell import shell, shellcon

    return tuple(  # also right when OneDrive has moved the desktop
        Path(shell.SHGetFolderPath(0, folder, None, 0))
        for folder in (shellcon.CSIDL_STARTUP, shellcon.CSIDL_DESKTOPDIRECTORY)
    )


def _make_icon() -> Path | None:
    """Make an icon of the character, if the user chose a picture for it."""
    from openjarvis.speech import character

    picture = character._chosen("idle")
    if picture is None:
        return None
    from PIL import Image

    with Image.open(picture) as opened:
        image = opened.convert("RGBA")
    if box := image.getchannel("A").getbbox():
        image = image.crop(box)
    side = max(image.size)
    square = Image.new("RGBA", (side, side))
    square.paste(image, ((side - image.width) // 2, (side - image.height) // 2))
    square.resize((256, 256)).save(_ICON_FILE, sizes=_ICON_SIZES)
    return _ICON_FILE


def _make_shortcut(file: Path, icon: Path | None) -> None:
    import pythoncom
    from win32com.shell import shell

    python = Path(sys.executable).with_name("pythonw.exe")
    if not python.is_file():
        raise RuntimeError(f"{python} is missing")
    pythoncom.CoInitialize()
    link = pythoncom.CoCreateInstance(
        shell.CLSID_ShellLink,
        None,
        pythoncom.CLSCTX_INPROC_SERVER,
        shell.IID_IShellLink,
    )
    link.SetPath(str(python))
    link.SetArguments(_ARGUMENTS)
    link.SetWorkingDirectory(str(Path.home()))
    link.SetDescription("OpenJarvis: jarvis listen start")
    if icon is not None:
        link.SetIconLocation(str(icon), 0)
    link.QueryInterface(pythoncom.IID_IPersistFile).Save(str(file), 0)


def _is_ours(file: Path) -> bool:
    import pythoncom
    from win32com.shell import shell

    try:
        pythoncom.CoInitialize()
        link = pythoncom.CoCreateInstance(
            shell.CLSID_ShellLink,
            None,
            pythoncom.CLSCTX_INPROC_SERVER,
            shell.IID_IShellLink,
        )
        link.QueryInterface(pythoncom.IID_IPersistFile).Load(str(file), 0)
        return link.GetArguments() == _ARGUMENTS
    except pythoncom.com_error:
        return False


def remove() -> list[Path]:
    """Remove every shortcut made by :func:`install`; return them."""
    gone = [
        file for folder in _folders() for file in folder.glob("*.lnk") if _is_ours(file)
    ]
    for file in gone:
        file.unlink()
    return gone


def install(name: str) -> list[Path]:
    """Start the listener at sign-in, and put an icon for it on the desktop."""
    files = [folder / f"{name}.lnk" for folder in _folders()]
    for file in files:
        if file.exists() and not _is_ours(file):
            raise RuntimeError(f"{file} already exists and is something else")
    try:
        icon = _make_icon()
    except Exception as exc:  # the usual icon will do
        print(f"No icon of the character: {exc}", file=sys.stderr)
        icon = None
    remove()  # a former name
    for file in files:
        file.parent.mkdir(parents=True, exist_ok=True)
        _make_shortcut(file, icon)
    return files


def _start() -> None:
    from openjarvis.cli import listen_cmd
    from openjarvis.speech import character, character_window

    # A click on the icon must always do something that can be seen.
    if listen_cmd._running() is None and not listen_cmd._getting_ready():
        with character.starting():
            listen_cmd.start.main(listen_cmd.last_options(), standalone_mode=False)
        for _ in range(_CHARACTER_SECONDS * 5):  # until the listener shows its own
            if character_window.greet():
                return
            time.sleep(0.2)
        return
    if not character_window.greet() and sys.platform == "win32":
        import win32api

        kind = "ready" if listen_cmd._running() else "starting"
        win32api.MessageBox(0, character.greeting(kind), "OpenJarvis", 0x50040)


def main() -> None:
    """Start listening with the options of the last ``jarvis listen start``."""
    DEFAULT_CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    with open(_LOG_FILE, "w", encoding="utf-8") as log:
        sys.stdout = sys.stderr = log
        failed = True
        try:
            _start()
            failed = False
        except SystemExit as exc:
            failed = bool(exc.code)
        except Exception:
            import traceback

            traceback.print_exc()
        log.flush()
        if failed and sys.platform == "win32":
            import win32api

            reason = _LOG_FILE.read_text(encoding="utf-8", errors="replace")[-700:]
            win32api.MessageBox(0, reason, "OpenJarvis", 0x50030)


if __name__ == "__main__":
    main()
