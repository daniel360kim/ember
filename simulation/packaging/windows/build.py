"""Puts together what the Windows installer installs: a Python of its own, every package, a compiler, and the examples.

    python simulation/packaging/windows/build.py FOLDER

Runs on Windows and needs ``uv`` and the internet. Nothing in the folder depends on where it lies or on what else is
on the computer, and what else is on the computer does not see it.
"""

from __future__ import annotations

import hashlib
import io
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
SIMULATION = HERE.parents[1]
PYTHON = "3.13.17"
PYTHON_SHA512 = "0e667928bb4f19573c6cd88f65133b2e07b243a5c716f335b56aa66bb9ec6f82328256d22c3a29e23a0276ac5c6a6d786211feab524890ad1e56629196c6b29c"

# What only a developer needs. Without it the installation is a third smaller.
SUPERFLUOUS = (
    "torch/include", "torch/share", "torch/test", "torch/lib/*.lib", "torch/lib/*.pdb", "torch/bin",
    "gmsh*.lib", "**/tests", "ziglang/doc", "ziglang/lib/docs",
    *(f"ziglang/lib/libc/{name}" for name in ("glibc", "musl", "wasi", "darwin", "freebsd", "netbsd", "openbsd")),
)


def main(folder: Path) -> None:
    if folder.exists():
        shutil.rmtree(folder)
    python = install_python(folder / "python")
    wheel = build_wheel(folder.parent / "wheel")
    install(python, "--require-hashes", "-r", HERE / "requirements.txt")
    install(python, "--no-deps", wheel)
    packages = folder / "python" / "Lib" / "site-packages"
    slim(packages)
    isolate(folder / "python")
    shutil.copytree(SIMULATION / "configs", folder / "examples")
    shutil.copy(HERE / "ember.ico", folder)
    # Modules are compiled now, not one after the other when the program is started for the first time.
    subprocess.run([python, "-m", "compileall", "-q", "-j", "0", packages], check=False)
    size = sum(f.stat().st_size for f in folder.rglob("*") if f.is_file())
    print(f"{folder}: {size / 1e9:.2f} GB in {sum(1 for f in folder.rglob('*') if f.is_file())} files")


def install_python(folder: Path) -> Path:
    """The official build for package managers: the same files as from python.org, without an installer."""
    with urllib.request.urlopen(f"https://api.nuget.org/v3-flatcontainer/python/{PYTHON}/python.{PYTHON}.nupkg") as answer:
        content = answer.read()
    if hashlib.sha512(content).hexdigest() != PYTHON_SHA512:
        raise SystemExit("this is not the Python that was tested")
    with zipfile.ZipFile(io.BytesIO(content)) as z:
        for name in z.namelist():
            if name.startswith("tools/") and not name.endswith("/"):
                target = folder / name.removeprefix("tools/")
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(z.read(name))
    return folder / "python.exe"


def build_wheel(folder: Path) -> Path:
    shutil.rmtree(folder, ignore_errors=True)
    subprocess.run(["uv", "build", "--wheel", "--out-dir", folder, SIMULATION], check=True)
    return next(folder.glob("*.whl"))


def install(python: Path, *what: object) -> None:
    subprocess.run(["uv", "pip", "install", "--python", python, "--break-system-packages", "--link-mode", "copy", "--only-binary", ":all:", *map(str, what)], check=True)


def slim(packages: Path) -> None:
    for pattern in SUPERFLUOUS:
        for path in list(packages.glob(pattern)):
            if path.is_dir():
                shutil.rmtree(path)
            elif path.exists():
                path.unlink()


def isolate(python: Path) -> None:
    """With this file Python looks nowhere else: not in the registry, not at PYTHONPATH, not at the packages of another Python of the user."""
    major, minor, _ = PYTHON.split(".")
    (python / f"python{major}{minor}._pth").write_text("Lib\nDLLs\nLib\\site-packages\nimport site\n", encoding="utf-8")


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
