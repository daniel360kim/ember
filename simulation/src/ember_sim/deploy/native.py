"""C++ for the flight computer, compiled for this machine.

Libraries are kept in the user's cache folder under a hash of everything they are made from, so
the compiler runs again when a source or a header has changed and at no other time.
"""

from __future__ import annotations

import ctypes
import hashlib
import os
import platform
import shlex
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Mapping, Sequence

from ..files import replace_file

_FLAGS = ("-std=c++17", "-O2", "-fPIC", "-shared")


class BuildError(RuntimeError):
    """There is no compiler, or it did not accept the code."""


class Library:
    """A loaded shared library. Copies of whatever holds one share it: it has no state of its own."""

    def __init__(self, path: Path):
        self.path, self.functions = path, ctypes.CDLL(str(path))

    def __deepcopy__(self, memo: dict) -> "Library":
        return self

    def __reduce__(self):
        return Library, (self.path,)


def self_contained(compiler: Sequence[str]) -> list[str]:
    """Options for a library that brings the parts of the compiler's own libraries that it uses.

    Windows would not find these. Zig always does so, and takes the option for something else.
    """
    return ["-static"] if os.name == "nt" and Path(compiler[0]).stem != "zig" else []


def find_compiler() -> list[str] | None:
    """The command of a C++ compiler: ``$CXX``, or else the first of g++, clang++ and c++ there is."""
    wishes = [shlex.split(os.environ.get("CXX", "")), ["g++"], ["clang++"], ["c++"]]
    return next((w for w in wishes if w and shutil.which(w[0])), None)


def build_library(name: str, files: Mapping[str, str], *, sources: Sequence[Path] = (), include: Sequence[Path] = (),
                  flags: Sequence[str] = ()) -> Library:
    """Compile a shared library, or load it from the cache.

    Args:
        name: what the file in the cache is called, besides the hash.
        files: C++ sources and headers by file name, which are written out for the compiler.
        sources: further ``.cpp`` files, compiled where they are.
        include: folders that headers are looked up in. All headers in them count for the hash.

    Raises:
        BuildError: with the first error of the compiler.
    """
    flags = (*_FLAGS, *flags)
    headers = sorted(h for folder in include for h in folder.rglob("*.h"))
    contents = [*(part for item in files.items() for part in item), *(p.read_text(encoding="utf-8") for p in (*sources, *headers))]
    digest = hashlib.sha256("\0".join([platform.system(), platform.machine(), *flags, *contents]).encode()).hexdigest()[:32]
    path = _cache_folder() / f"{name}-{digest}.so"
    if not path.is_file():
        with tempfile.TemporaryDirectory(dir=path.parent) as scratch:
            folder = Path(scratch)
            for file, text in files.items():
                (folder / file).write_text(text, encoding="utf-8")
            library = compile_cpp([*(folder / f for f in files if f.endswith(".cpp")), *sources], folder / path.name, include=(folder, *include), flags=flags)
            replace_file(library, path)       # in one step, because another process may be looking for it
    return Library(path)


def compile_cpp(sources: Sequence[Path], output: Path, *, include: Sequence[Path] = (), flags: Sequence[str] = ()) -> Path:
    """Run the compiler. Returns ``output``."""
    compiler = find_compiler()
    if compiler is None:
        raise BuildError("there is no C++ compiler; install g++ or clang++, or name one in the environment variable CXX")
    command = [*compiler, *flags, *(f"-I{folder}" for folder in include), *map(str, sources), "-o", str(output), "-lm", *self_contained(compiler)]
    run = subprocess.run(command, capture_output=True, text=True, check=False)
    if run.returncode:
        raise BuildError(f"{compiler[0]} failed: " + next((line for line in run.stderr.splitlines() if "error" in line), run.stderr[:500]))
    return output


def _cache_folder() -> Path:
    """Where libraries are kept, once it is certain that nobody else can put code there for us to run."""
    folder = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "ember" / "deploy"
    folder.mkdir(parents=True, exist_ok=True, mode=0o700)
    if os.name == "posix":
        status = folder.stat()
        if status.st_uid != os.getuid() or status.st_mode & 0o022:
            raise BuildError(f"the cache folder {folder} belongs to somebody else or can be changed by others; run 'chmod go-w' on it or set XDG_CACHE_HOME")
    return folder
