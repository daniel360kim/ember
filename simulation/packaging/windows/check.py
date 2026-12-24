"""Uses the installer as its user would: updates an older version, starts from the Start menu, designs, flies, imports CAD, closes the window, removes.

    python simulation/packaging/windows/check.py SETUP.exe FOLDER_FOR_PICTURES

For a computer that can be thrown away, such as the one that built the installer. Needs ``playwright`` and ``pillow``.
"""

from __future__ import annotations

import base64
import io
import json
import os
import subprocess
import sys
import time
import traceback
import urllib.error
import urllib.request
import uuid
from pathlib import Path

LOCAL, ROAMING, HOME = Path(os.environ["LOCALAPPDATA"]), Path(os.environ["APPDATA"]), Path.home()
APP = LOCAL / "Programs" / "Ember Studio"
DATA = LOCAL / "Ember Studio"
LINK = ROAMING / "Microsoft/Windows/Start Menu/Programs/Ember Studio.lnk"
OLDER = "https://github.com/daniel360kim/ember/releases/download/v2.0.0-beta.1/Ember-Studio-2.0.0-beta.1-Windows-Setup.exe"
PAGES = ["", "design", "aero", "fly", "control", "train", "runs", "deploy", "calibrate"]

failures: list[str] = []


def step(name: str):
    """Runs a function, says what came out and how long it took, and goes on if it failed."""
    def run(f):
        begun = time.monotonic()
        try:
            said = f()
            print(f"::notice title=ok::{name}: {said or 'fine'} ({time.monotonic() - begun:.1f} s)", flush=True)
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            failures.append(name)
            print(f"::error title=failed::{name}: {type(e).__name__}: {str(e)[:900]}".replace("\n", " "), flush=True)
        return f
    return run


def wait(what, seconds: float, pause: float = 0.5):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if result := what():
            return result
        time.sleep(pause)
    raise TimeoutError(f"nothing after {seconds:g} s")


def address() -> str | None:
    try:
        return json.loads((DATA / "running.json").read_text(encoding="utf-8"))["address"]
    except (OSError, ValueError, KeyError):
        return None


def call(path: str, body=None, kind: str = "application/json") -> bytes:
    data = body if isinstance(body, bytes) or body is None else json.dumps(body).encode()
    request = urllib.request.Request(address() + "api/" + path, data, {"Content-Type": kind} if data is not None else {})
    try:
        with urllib.request.urlopen(request, timeout=300) as answer:
            return answer.read()
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"{path}: {e.code} {e.read()[:600].decode(errors='replace')}") from None


def ask(path: str, body=None):
    return json.loads(call(path, body))


def install(setup: Path) -> None:
    subprocess.run([setup, "/VERYSILENT", "/SUPPRESSMSGBOXES", "/NORESTART", "/TASKS=desktopicon"], check=True, timeout=1200)
    assert (APP / "python" / "pythonw.exe").exists() and LINK.exists()


def start() -> str:
    os.environ["PATH"] = r"C:\Windows\System32;C:\Windows"       # no Python, compiler or git of a developer
    os.startfile(LINK)
    where = wait(address, 180)
    wait(lambda: DATA.exists() and b"workspace" in call("meta"), 60)
    return where


def close() -> None:
    subprocess.run([r"C:\Windows\System32\taskkill.exe", "/F", "/IM", "msedge.exe"], capture_output=True, check=False)
    wait(lambda: address() is None, 90)


def left_over() -> list[str]:
    """Programs from the installed folder that still run."""
    find = f"(Get-Process | Where-Object Path -like '{APP}*').ProcessName"
    return subprocess.run([r"C:\Windows\System32\WindowsPowerShell\v1.0\powershell.exe", "-NoProfile", "-Command", find], capture_output=True, text=True, check=False).stdout.split()


def show(picture: Path) -> None:
    """Put a small copy into the log, for those who can read that and nothing else."""
    from PIL import Image

    small, out = Image.open(picture).convert("RGB"), io.BytesIO()
    small.thumbnail((1100, 1100))
    small.save(out, "JPEG", quality=55)
    print(f"PICTURE {picture.stem} {base64.b64encode(out.getvalue()).decode()}", flush=True)


def fly(name: str, flights: int = 1) -> tuple[dict, float]:
    begun = time.monotonic()
    spec = ask("vehicles/atlas")["spec"]
    mission = {"name": name, "flights": flights, "vehicle": spec, "launch": {"mode": "rail", "rail_length": 1.8}, "controller": {"type": "pid"}, "estimator": {"type": "mahony"}}
    run, said = ask("runs", {"kind": "flight", "config": mission})["id"], []

    def look():
        info = ask(f"runs/{run}")["info"]
        now = f"{info['status']} {info.get('progress_text', '')}".strip()
        if not said or said[-1][1] != now:
            said.append((time.monotonic() - begun, now))
        return info["status"] in ("done", "failed", "stopped") and info

    info = wait(look, 240, 0.25)
    seconds = time.monotonic() - begun
    print(f"--- {name!r}: " + "; ".join(f"{t:.1f} s {what}" for t, what in said), flush=True)
    print(f"--- output of {name!r}\n" + call(f"runs/{run}/artifacts/output.txt").decode(errors="replace")[-3000:], flush=True)
    if info["status"] != "done":
        raise RuntimeError(f"{info['status']}: {info.get('error')}")
    return info["summary"], seconds


def main(setup: Path, pictures: Path) -> int:
    pictures.mkdir(parents=True, exist_ok=True)

    @step("an older version with a rocket of its user")
    def _():
        older = setup.with_name("older.exe")
        urllib.request.urlretrieve(OLDER, older)
        install(older)
        start()
        time.sleep(15)
        call("vehicles", {"spec": {**ask("vehicles/sparrow")["spec"], "name": "Mine"}})
        close()
        wait(lambda: not left_over(), 400, 5.0)      # its compiler makes its own libraries when it starts for the first time, and goes on with that
        (APP / "python" / "left.py").touch()

    @step("install without an administrator")
    def _():
        install(setup)
        assert not (APP / "python" / "left.py").exists(), "files of the older version are gone"
        return f"{sum(f.stat().st_size for f in APP.rglob('*') if f.is_file()) / 1e9:.2f} GB from a download of {setup.stat().st_size / 1e6:.0f} MB"

    @step("start from the Start menu")
    def _():
        where = start()
        assert "Mine" in [v["name"] for v in ask("vehicles")], "the rockets of the user stay"
        return where

    @step("what is there")
    def _():
        tools = ask("meta")["tools"]
        assert tools["cad"] and tools["compiler"], tools
        return ", ".join(k for k, v in tools.items() if v) + "; vehicles " + ", ".join(v["id"] for v in ask("vehicles"))

    @step("the window")
    def _():
        time.sleep(15)
        from PIL import ImageGrab

        ImageGrab.grab().save(pictures / "desktop.png")
        show(pictures / "desktop.png")

    @step("first flight")
    def _():
        summary, seconds = fly("first")
        return f"apogee {summary['flight']['apogee'] if 'flight' in summary else summary.get('apogee')} in {seconds:.1f} s"

    @step("preview")
    def _():
        body = call("preview", {"vehicle": ask("vehicles/atlas")["spec"], "launch": {"mode": "rail", "rail_length": 1.8}})
        assert body[:4] == b"EMB1"

    @step("CAD out and in again")
    def _():
        part = call("vehicles/export", {"spec": ask("vehicles/sparrow")["spec"], "format": "step"})
        mark = uuid.uuid4().hex
        body = b"".join([f"--{mark}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"sparrow.step\"\r\nContent-Type: application/octet-stream\r\n\r\n".encode(),
                         part, f"\r\n--{mark}--\r\n".encode()])
        answer = json.loads(call("vehicles/import", body, f"multipart/form-data; boundary={mark}"))
        assert answer["spec"]["stages"][0]["cad"], answer
        return f"{len(part) / 1e6:.1f} MB of STEP"

    @step("compiled flight code")
    def _():
        folder = HOME / ".cache" / "ember" / "native"
        found = wait(lambda: folder.exists() and [f.name for f in folder.glob("*.so")], 420, 2.0)
        summary, seconds = fly("second")
        return f"{len(found)} libraries; the next flight took {seconds:.1f} s"

    @step("what the doctor says")
    def _():
        compiler = next(APP.rglob("ziglang/zig.exe"))
        said = subprocess.run([APP / "python" / "python.exe", "-m", "ember_sim", "doctor"], env={**os.environ, "CXX": f'"{compiler.as_posix()}" c++'},
                              capture_output=True, text=True, timeout=900, check=False)
        print(said.stdout, said.stderr[-3000:], flush=True)
        line = next(line for line in said.stdout.splitlines() if line.startswith("compiled"))
        assert "works" in line, line
        return line.partition(" ")[2].strip()

    @step("two hundred flights")
    def _():
        fly("many", 200)        # may build some more code
        _, seconds = fly("many again", 200)
        assert seconds < 60, f"took {seconds:.0f} s, so the flights were not in native code"
        return f"{seconds:.1f} s with a process of their own"

    @step("every page")
    def _():
        from playwright.sync_api import sync_playwright

        bad = []
        with sync_playwright() as p:
            browser = p.chromium.launch(channel="msedge")
            page = browser.new_page(viewport={"width": 1440, "height": 900})
            page.on("pageerror", lambda e: bad.append(str(e)[:200]))
            page.on("response", lambda r: bad.append(f"{r.status} {r.request.method} {r.url}: {r.text()[:200]}") if r.status >= 400 else None)
            for name in PAGES:
                page.goto(f"{address()}#/{name}")
                page.wait_for_timeout(5000)
                page.screenshot(path=pictures / f"{name or 'overview'}.png")
                show(pictures / f"{name or 'overview'}.png")
            browser.close()
        assert not bad, bad

    print("--- log.txt\n" + (DATA / "log.txt").read_text(encoding="utf-8", errors="replace")[-6000:], flush=True)

    @step("an update while it runs")
    def _():
        asked = subprocess.run([setup, "/VERYSILENT", "/SUPPRESSMSGBOXES", "/NORESTART"], timeout=300, check=False)
        assert asked.returncode != 0 and address() and b"workspace" in call("meta"), "it asks to close the program, and nobody answers here"
        return "refused, and the program goes on"

    @step("it ends when its window is closed")
    def _():
        close()
        time.sleep(3)
        return left_over() or "nothing is left running"

    @step("remove")
    def _():
        subprocess.run([next(APP.glob("unins*.exe")), "/VERYSILENT", "/SUPPRESSMSGBOXES"], check=True, timeout=600)
        wait(lambda: not (APP / "python").exists(), 180)
        assert (HOME / "Ember" / "configs" / "vehicles" / "atlas.yaml").exists(), "the user's own files must stay"

    print(f"{len(failures)} failed" + "".join(f"\n  {name}" for name in failures))
    return int(bool(failures))


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()))
