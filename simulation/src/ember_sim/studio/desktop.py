"""Ember Studio with a window of its own, for people who never open a terminal.

The Windows package starts this from the Start menu. Designs and runs live in the folder ``Ember`` of the
user, which gets the examples the first time. The Studio appears in a window without the trimmings of a
browser, and the program ends when that window is closed. What would be printed goes to a file; what the
user has to know is said in a message box.
"""

from __future__ import annotations

import ctypes
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import traceback
import urllib.request
import webbrowser
from contextlib import suppress
from pathlib import Path

NAME = "Ember Studio"
ARRIVING = 120.0            # s that the window may take to appear
CLOSED = 10.0               # s without a connection after which it has been closed; reloading a page takes less
CLOSED_IN_A_BROWSER = 300.0 # s, for a tab among others, which the browser may put to sleep


def main() -> int:
    """Returns when the window has been closed."""
    if os.name == "nt" and Path(sys.executable).name.lower() == "pythonw.exe":
        return _with_a_hidden_console()
    folder = data_folder()
    folder.mkdir(parents=True, exist_ok=True)
    log = _print_to(folder / "log.txt")
    try:
        _show(folder)
        return 0
    except Exception as e:  # noqa: BLE001 - there is nobody else to tell
        traceback.print_exc()
        tell(f"{NAME} had to stop.\n\n{type(e).__name__}: {e}\n\nWhat happened before is in\n{log}")
        return 1


def _with_a_hidden_console() -> int:
    """Start again with a console that has no window. Every program that Ember starts, the compiler for example,
    shares it. Without one, each of them would open a black window for a moment."""
    command = [str(Path(sys.executable).with_name("python.exe")), "-m", "ember_sim.studio.desktop"]
    return subprocess.Popen(command, creationflags=subprocess.CREATE_NO_WINDOW).wait()


def _show(folder: Path) -> None:
    note = folder / "running.json"
    if address := _running(note):       # started twice, or closed while something was still going on
        _open(address, folder)
        return
    import uvicorn

    from .app import create_app
    from .server import listen
    from .threads import use_one_core

    use_one_core()
    _tell_the_installer()
    _use_the_bundled_compiler()
    threading.Thread(target=_warm_up_the_compiler, daemon=True).start()
    sock = listen("127.0.0.1", None)
    app = create_app(workspace())
    server = uvicorn.Server(uvicorn.Config(app, lifespan="on", log_level="warning", access_log=False, timeout_graceful_shutdown=3, ws_max_size=2**16))
    thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, name="server")
    thread.start()
    try:
        address = f"http://127.0.0.1:{sock.getsockname()[1]}/"
        note.write_text(json.dumps({"address": address, "pid": os.getpid()}), encoding="utf-8")
        print(f"{NAME} at {address}, designs and runs in {app.state.workspace.root}", flush=True)
        _stay(app.state.index, CLOSED if _open(address, folder) else CLOSED_IN_A_BROWSER)
    finally:
        with suppress(OSError):
            note.unlink()
        server.should_exit = True
        thread.join()


def _stay(index, patience: float) -> None:
    """Until nobody looks any more and nothing is running that the user wants to have."""
    deadline = time.monotonic() + ARRIVING
    while True:
        while time.monotonic() < deadline:
            if index.watched:
                deadline = time.monotonic() + patience
            time.sleep(0.5)
        busy = [info["name"] for info in index.unfinished().values()]
        if not busy or not ask(f"Still running: {', '.join(busy[:3])}{' and others' if len(busy) > 3 else ''}.\n\n"
                               f"Let it finish in the background? Start {NAME} again to look at it."):
            return
        while index.unfinished() and not index.watched:
            time.sleep(1.0)
        if not index.watched:
            return
        deadline = time.monotonic() + patience


def _running(note: Path) -> str | None:
    """The address of an Ember Studio that this user has open already."""
    try:
        address = json.loads(note.read_text(encoding="utf-8"))["address"]
        with urllib.request.urlopen(address + "api/meta", timeout=5) as answer:
            return address if "workspace" in json.load(answer) else None
    except (OSError, ValueError, KeyError):
        return None


# --- folders ---------------------------------------------------------------------------------------------------


def data_folder() -> Path:
    """For what is of no interest to the user: log, browser profile, compiled flight code."""
    return Path(os.environ.get("LOCALAPPDATA") or Path.home() / ".local" / "share") / NAME


def workspace() -> Path:
    """``Ember`` in the user's own folder. Not in the documents, because these are often copied to the cloud, runs and all."""
    folder = Path.home() / "Ember"
    examples = Path(sys.prefix).parent / "examples"
    if not (folder / "configs").exists() and examples.is_dir():
        shutil.copytree(examples, folder / "configs")
    folder.mkdir(exist_ok=True)
    return folder


def _tell_the_installer() -> None:
    """Hold a mutex, by whose name it sees that this program runs. It is gone when the process ends, however that happens."""
    if os.name == "nt":
        ctypes.WinDLL("kernel32").CreateMutexW(None, False, "EmberStudioIsRunning")


def _use_the_bundled_compiler() -> None:
    """Flights are compiled for the processor they run on. The package brings a compiler along, since Windows has none."""
    with suppress(ImportError):
        import ziglang

        compiler = Path(ziglang.__file__).with_name("zig.exe" if os.name == "nt" else "zig")
        if compiler.exists():
            os.environ.setdefault("CXX", f'"{compiler.as_posix()}" c++')


def _warm_up_the_compiler() -> None:
    """The bundled compiler first makes its own libraries for this processor, which takes a minute or two. Better now,
    while the user looks around, than when they wait for a flight. The next time everything is there."""
    from ..deploy.native import BuildError, build_library

    with suppress(BuildError, OSError):
        build_library("warm-up", {"warm-up.cpp": '#include <cmath>\nextern "C" double f(double x) { return std::exp(x); }\n'}, flags=("-O3", "-march=native"))


def _print_to(path: Path) -> Path:
    """From now on. The file of the last time is kept, in case that is what somebody wants to know about."""
    with suppress(OSError):
        os.replace(path, path.with_suffix(".old.txt"))
    sys.stdout = sys.stderr = open(path, "w", encoding="utf-8", buffering=1)  # noqa: SIM115 - for as long as the program runs
    return path


# --- window and messages ---------------------------------------------------------------------------------------


def _open(address: str, folder: Path) -> bool:
    """Show the page in a window of its own. Without a browser that can do that it becomes a tab, and this returns false."""
    if browser := _browser():
        window = subprocess.Popen([browser, f"--app={address}", f"--user-data-dir={folder / 'window'}", "--start-maximized", "--no-first-run",
                                   "--no-default-browser-check"])
        try:
            if window.wait(3.0) == 0:       # it has handed over to a browser that was there already
                return True
        except subprocess.TimeoutExpired:
            return True
    webbrowser.open(address)
    return False


def _browser() -> str | None:
    """Edge, which every Windows has, or Chrome."""
    if os.name != "nt":
        return next(filter(None, map(shutil.which, ("google-chrome", "chromium", "microsoft-edge"))), None)
    import winreg

    for program in ("msedge.exe", "chrome.exe"):
        for root in (winreg.HKEY_LOCAL_MACHINE, winreg.HKEY_CURRENT_USER):
            with suppress(OSError):
                path = winreg.QueryValue(root, rf"SOFTWARE\Microsoft\Windows\CurrentVersion\App Paths\{program}")
                if Path(path).is_file():
                    return path
    return None


def tell(text: str) -> None:
    _message(text, 0x10)        # MB_ICONERROR


def ask(question: str) -> bool:
    return _message(question, 0x24) == 6        # MB_ICONQUESTION | MB_YESNO, IDYES


def _message(text: str, kind: int) -> int:
    print(text, flush=True)
    if os.name != "nt":
        return 0
    import ctypes

    return ctypes.windll.user32.MessageBoxW(None, text, NAME, kind | 0x10000)       # MB_SETFOREGROUND


if __name__ == "__main__":
    sys.exit(main())
