"""The ``ember`` command.

Every long computation is a run: the job commands create a run directory, work in this
process and leave the results there, where ``ember runs`` and the Studio find them. Only the
standard library is imported here at the top, so that ``ember --help`` answers at once.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import signal
import sys
import threading
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Iterable, Iterator, Mapping, Sequence

if TYPE_CHECKING:
    from .runs import Run, RunStore

#: command -> (kind of job, what it does)
JOB_COMMANDS = {
    "fly": ("flight", "simulate one flight or a Monte Carlo batch"),
    "train": ("train", "train a control policy"),
    "aero": ("aero", "solve the flow around a vehicle"),
    "evaluate": ("evaluate", "compare controllers over the same dispersed flights"),
    "tune": ("tune", "search controller gains"),
    "calibrate": ("calibrate", "fit the simulation to a recorded flight"),
    "optimize": ("optimize", "search vehicle dimensions for a goal"),
}
INTERRUPTED = 130  # exit code of a program ended by Ctrl-C


class CliError(Exception):
    """Printed without a traceback."""


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.run is None:  # 'ember', or 'ember runs' without saying what to do with them
        args.help()
        return 2
    try:
        return args.run(args)
    except (CliError, OSError, ImportError) as e:
        print(f"ember: {e}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return INTERRUPTED


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="ember", description="Rocket simulation, control and policy training.")
    parser.set_defaults(run=None, help=parser.print_help)
    commands = parser.add_subparsers(metavar="COMMAND")

    def command(name: str, text: str, run: Callable[[argparse.Namespace], int] | None, parent=commands, **kw) -> argparse.ArgumentParser:
        p = parent.add_parser(name, help=text, description=text[0].upper() + text[1:] + ".", **kw)
        p.set_defaults(run=run, help=p.print_help)
        return p

    store = argparse.ArgumentParser(add_help=False)
    store.add_argument("--runs", type=Path, metavar="DIR", help="where runs live (default: $EMBER_RUNS, or ./runs)")

    p = command("studio", "open Ember Studio in the browser", _studio)
    p.add_argument("--workspace", type=Path, default=Path("."), metavar="DIR", help="folder with your configs (default: this one)")
    p.add_argument("--runs", type=Path, metavar="DIR", help="where runs live (default: $EMBER_RUNS, or runs in the workspace)")
    p.add_argument("--port", type=_port, help="default: the first free one from 8000 up")
    p.add_argument("--no-browser", action="store_true", help="only print the address")
    p.add_argument("--host", default="127.0.0.1", metavar="ADDRESS",
                   help="listen on another network address, for example 0.0.0.0 for all of them; whoever has the printed link can then use this computer")
    p.add_argument("--jobs", type=_positive, default=2, metavar="N", help="heavy jobs that may run at the same time (default: 2)")

    for name, (kind, text) in JOB_COMMANDS.items():
        p = command(name, text, _job, parents=[store])
        p.set_defaults(kind=kind)
        p.add_argument("config", type=Path, help="YAML file")
        p.add_argument("--set", action="append", default=[], metavar="KEY.PATH=VALUE", dest="overrides",
                       help="change a setting, for example --set simulation.t_max=30 or --set vehicle.stages.0.body.1.length=0.6")

    runs = command("runs", "list, inspect, stop and delete runs", None).add_subparsers(metavar="ACTION")
    p = command("list", "list runs, newest first", _runs_list, runs, parents=[store])
    p.add_argument("-n", type=_positive, default=20, metavar="N", help="how many (default: 20)")
    p.add_argument("--kind", choices=[kind for kind, _ in JOB_COMMANDS.values()])
    for name, text, run in (
        ("show", "show the state and results of a run", _runs_show),
        ("stop", "ask a run to finish cleanly", _runs_stop),
        ("delete", "delete a finished run with all its results", _runs_delete),
    ):
        p = command(name, text, run, runs, parents=[store])
        p.add_argument("id", help="run id, or any part of it that no other run has")
    p.add_argument("--yes", action="store_true", help="do not ask")

    vehicle = command("vehicle", "inspect and convert vehicle files", None).add_subparsers(metavar="ACTION")
    p = command("info", "show size, mass, stability and motors", _vehicle_info, vehicle)
    p.add_argument("file", type=Path)
    p = command("import", "turn an OpenRocket, CAD or v1 file into a vehicle file", _vehicle_import, vehicle)
    p.add_argument("file", type=Path)
    p.add_argument("-o", "--output", type=Path, metavar="FILE", help="default: the same name with .yaml, in this folder")
    p = command("export", "write a vehicle in another format", _vehicle_export, vehicle)
    p.add_argument("file", type=Path)
    p.add_argument("output", type=Path, help="its suffix selects the format: .yaml, .ork (OpenRocket design), .step (every component) or .stl (outer skin)")

    p = command("export", "write a trained policy as C++ for the flight computer, as ONNX or as TorchScript", _export, parents=[store])
    p.add_argument("id", metavar="policy", help="run id, any part of it that no other run has, or a checkpoint file")
    p.add_argument("--target", choices=["cpp", "onnx", "torchscript"], default="cpp", help="default: cpp")
    p.add_argument("--vehicle", type=Path, metavar="FILE", help="the rocket it will fly on (default: the one it was trained on)")
    p.add_argument("--name", default="PolicyController", metavar="CLASS", help="name of the C++ class (default: PolicyController)")
    p.add_argument("-o", "--output", type=Path, default=Path("."), metavar="DIR", help="folder for the files (default: this one)")
    p.add_argument("--install", action="store_true", help="put the C++ files next to the controllers of the firmware instead")
    p.add_argument("--firmware", type=Path, metavar="DIR", help="sources of the flight computer (default: firmware/flight_computer of this checkout)")
    p.add_argument("--force", action="store_true", help="replace the files of an earlier export")

    command("doctor", "check the installation and say how to get what is missing", _doctor)
    command("verify", "fly cases with known answers and compare, which takes about a minute", _verify)
    return parser


def _positive(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return value


def _port(text: str) -> int:
    value = int(text)
    if not 0 <= value < 65536:
        raise argparse.ArgumentTypeError("must be between 0 and 65535")
    return value


# --- studio ------------------------------------------------------------------------------


def _studio(args: argparse.Namespace) -> int:
    from .studio.threads import use_one_core

    use_one_core()  # before the next import, which loads numpy
    try:
        from .studio.server import serve
    except ModuleNotFoundError as e:
        raise CliError(f"the Studio needs the package {e.name!r}: pip install 'ember-sim[studio]'") from None
    serve(args.workspace, runs=args.runs, host=args.host, port=args.port, browser=not args.no_browser, max_jobs=args.jobs)
    return 0


# --- jobs ----------------------------------------------------------------------------------


def _job(args: argparse.Namespace) -> int:
    from .studio.threads import use_all_cores, use_one_core

    if args.kind == "flight":
        use_one_core()  # before the next imports, which load numpy
    from .jobs import create_job, execute
    from .runs import FINAL
    from .studio.configs import load_job
    from .studio.processes import claim, is_heavy

    with _explained():
        spec = load_job(args.kind, args.config, args.overrides)
    if is_heavy(args.kind, spec.model_dump()):
        use_all_cores()  # for torch, which has not been loaded yet
    _use_motors_of(args.config)
    store = _store(args)
    os.environ["EMBER_RUNS"] = str(store.root)  # where the job looks up run ids in its configuration
    run = create_job(store, args.kind, spec)
    claim(run)
    print(f"{run.id}\n{run.path}", flush=True)
    with _Interrupts(run) as interrupts, _Progress(run):
        try:
            execute(run)
        except BaseException:
            if run.info["status"] not in FINAL:
                raise
            # Otherwise the run knows what went wrong, and it is shown below.
    info = run.info
    _print_result(run, info)
    return 0 if info["status"] == "done" else INTERRUPTED if interrupts.count else 1


def _use_motors_of(file: Path) -> None:
    """In a workspace, the motors in configs/motors are there for configs/missions/hop.yaml."""
    from .studio.workspace import use_motors

    use_motors(file.resolve().parent.parent / "motors")


@contextmanager
def _explained() -> Iterator[None]:
    """Show every problem of a configuration, not only the first."""
    from .studio.configs import ConfigError

    try:
        yield
    except ConfigError as e:
        if len(e.errors) < 2:
            raise CliError(e.detail) from None
        raise CliError("\n".join([f"{len(e.errors)} problems in the configuration", *(f"  {p['path']}: {p['message']}" for p in e.errors)])) from None


class _Interrupts:
    """Ctrl-C asks the job to finish, and ends it when pressed again. Being terminated or losing the terminal counts too."""

    SIGNALS = [getattr(signal, name) for name in ("SIGINT", "SIGTERM", "SIGHUP") if hasattr(signal, name)]

    def __init__(self, run: "Run"):
        self.run, self.count = run, 0

    def __enter__(self) -> "_Interrupts":
        # Whoever started the program with a signal ignored, such as nohup, meant it.
        self._previous = {s: signal.signal(s, self._handle) for s in self.SIGNALS if signal.getsignal(s) != signal.SIG_IGN}
        return self

    def __exit__(self, *_: object) -> None:
        for s, handler in self._previous.items():
            signal.signal(s, handler)

    def _handle(self, *_: object) -> None:
        self.count += 1
        if self.count > 1:
            raise KeyboardInterrupt
        # Nothing but the file: this may have interrupted the job while it writes run.json or prints.
        self.run.file("STOP").touch()


class _Progress:
    """Messages of the job and one line about its state, printed by a thread that follows the run's files."""

    def __init__(self, run: "Run"):
        from .studio.live import Tail

        self.run = run
        self._messages, self._metrics = Tail(run.path / "log.jsonl"), Tail(run.path / "metrics.jsonl")
        self._row: dict[str, Any] = {}
        self._started = time.monotonic()
        self._live = sys.stderr.isatty()
        self._stopping = False
        self._done = threading.Event()
        self._thread = threading.Thread(target=self._follow, daemon=True)

    def __enter__(self) -> "_Progress":
        self._thread.start()
        return self

    def __exit__(self, *_: object) -> None:
        self._done.set()
        self._thread.join()

    def _follow(self) -> None:
        while not self._done.wait(0.25):
            self._show()
        self._show()
        self._write("")

    def _show(self) -> None:
        news = [m["text"] if m["level"] == "info" else f"{m['level']}: {m['text']}" for m in self._messages.read()]
        if not self._stopping and self.run.should_stop():
            self._stopping = True
            news.append("Finishing cleanly. Press Ctrl-C again to end it now.")
        for text in news:
            self._write("")
            print(text, file=sys.stderr)
        if rows := self._metrics.read():
            self._row = rows[-1]
        self._write(progress_line(self.run.info, self._row, time.monotonic() - self._started))

    def _write(self, line: str) -> None:
        """Replace the last line."""
        if self._live:
            width = shutil.get_terminal_size().columns - 1
            print(f"\r{line[:width]:<{width}}", end="\r", file=sys.stderr, flush=True)


def progress_line(info: Mapping[str, Any], metrics: Mapping[str, Any], elapsed: float) -> str:
    fraction = info["progress"]
    parts = [f"{fraction:4.0%}", info.get("progress_text", "")]
    parts += [f"{k} {_number(v)}" for k, v in metrics.items() if isinstance(v, (int, float)) and k != "wall_time"]
    if 0.02 < fraction < 1.0:
        parts.append(f"{_duration(elapsed * (1.0 - fraction) / fraction)} left")
    return "  ".join(filter(None, parts))


# --- runs ----------------------------------------------------------------------------------


def _store(args: argparse.Namespace) -> "RunStore":
    from .runs import RunStore

    return RunStore(args.runs)


def _find_run(args: argparse.Namespace) -> "Run":
    store = _store(args)
    matches = [run for run in store if args.id in run.id]
    exact = [run for run in matches if run.id == args.id]
    if len(exact or matches) == 1:
        return (exact or matches)[0]
    if not matches:
        raise CliError(f"no run {args.id!r} in {store.root}")
    raise CliError(f"{args.id!r} fits several runs:\n" + "\n".join(f"  {run.id}" for run in matches))


def _runs_list(args: argparse.Namespace) -> int:
    from .studio.live import RunIndex

    store = _store(args)
    infos = [entry.info for entry in RunIndex(store).scan().values()]
    rows = [
        [i["id"], i["kind"], i["name"], i.get("vehicle") or "", i["status"], f"{i['progress']:.0%}", _age(i["created"])]     # older runs lack the vehicle
        for i in infos if args.kind in (None, i["kind"])
    ][: args.n]
    if rows:
        _print_table(["id", "kind", "name", "vehicle", "status", "progress", "created"], rows)
    else:
        print(f"no runs in {store.root}")
    return 0


def _runs_show(args: argparse.Namespace) -> int:
    run = _find_run(args)
    info = run.info
    print(f"{run.id}\n{run.path}")
    print(f"{info['kind']} {info['name']!r}, {info['status']}, {info['progress']:.0%}  {info.get('progress_text', '')}".rstrip())
    for message in run.messages()[-10:]:
        print(f"  {message['time'][11:19]}  {message['text']}")
    _print_result(run, info)
    return 0


def _runs_stop(args: argparse.Namespace) -> int:
    from .runs import FINAL
    from .studio.processes import abandoned, settle

    run = _find_run(args)
    if run.info["status"] in FINAL:
        raise CliError(f"run {run.id} has already ended")
    run.request_stop()
    if abandoned(run.info):
        settle(run, "")
        print(f"{run.id} was no longer running; it is now marked as stopped")
    else:
        print(f"asked {run.id} to finish")
    return 0


def _runs_delete(args: argparse.Namespace) -> int:
    run = _find_run(args)
    if not args.yes:
        if not sys.stdin.isatty():
            raise CliError("deleting needs --yes when there is no terminal to ask on")
        if input(f"Delete {run.id} ({run.info['name']!r}) with all its results? [y/N] ").strip().lower() not in ("y", "yes"):
            return 1
    try:
        _store(args).delete(run.id)
    except ValueError as e:
        raise CliError(str(e)) from None
    print(f"deleted {run.id}")
    return 0


# --- vehicle -------------------------------------------------------------------------------


def _vehicle_info(args: argparse.Namespace) -> int:
    from .studio.threads import use_one_core

    use_one_core()  # before the next imports, which load numpy
    from .loading import loading
    from .studio.analysis import Design
    from .studio.configs import buildable, read_vehicle

    _use_motors_of(args.file)
    with _explained(), buildable(), loading():
        spec = read_vehicle(args.file)
        a = Design(spec, args.file.resolve().parent).analysis()
    print(f"{spec.name}\n{spec.description}".rstrip() + "\n")
    _print_table(None, [
        ["length", f"{a['length']:.4g} m"],
        ["diameter", f"{a['diameter']:.4g} m"],
        ["mass", f"{a['mass']['total']:.4g} kg, {a['mass']['propellant']:.4g} kg of it propellant"],
        ["centre of gravity", f"{a['cg']['loaded']:.4g} m from the tail, {a['cg']['empty']:.4g} m after burnout"],
        ["centre of pressure", f"{a['cp']:.4g} m from the tail"],
        ["static margin", f"{a['stability']['loaded']:.3g} calibres, {a['stability']['empty']:.3g} after burnout"
                          + (f"; uncertain by about {a['stability']['doubt']:.2g}" if a["stability"]["doubt"] else "")],
        ["thrust to weight", "no motor is lit at launch" if a["thrust_to_weight"] is None else f"{a['thrust_to_weight']:.3g}"],
    ])
    if a["motors"]:
        print()
        figures = ("impulse", "average_thrust", "burn_time")
        _print_table(["mount", "motor", "class", "impulse, N s", "thrust, N", "burn, s"], [
            [m["mount"], m["name"] if m["count"] == 1 else f"{m['count']} x {m['name']}", m["class"], *(f"{m[k]:.4g}" for k in figures)]
            for m in a["motors"]
        ])
    print()
    _print_table(["component", "kind", "mass, g", "CG, mm"], [[i["name"], i["kind"], f"{1e3 * i['mass']:.1f}", f"{1e3 * i['cg']:.1f}"] for i in a["items"]])
    if measured := [stage.name for stage in spec.stages if stage.measured]:
        print(f"\nFlights use the bench measurement of {' and '.join(measured)} instead of the sum of the parts.")
    _print_warnings(a["warnings"])
    return 0


def _vehicle_import(args: argparse.Namespace) -> int:
    from .studio.exchange import import_vehicle
    from .studio.workspace import vehicle_yaml, write_atomic

    output = args.output or Path(args.file.stem + ".yaml")
    if output.exists():
        raise CliError(f"{output} exists; choose another name with -o")
    if not args.file.is_file():
        raise CliError(f"there is no file {args.file}")
    with _explained():
        result = import_vehicle(args.file, lambda cad: os.path.relpath(cad.resolve(), output.resolve().parent))
    write_atomic(output, vehicle_yaml(result.spec))
    print(f"wrote {output}")
    _print_warnings(result.warnings)
    return 0


def _vehicle_export(args: argparse.Namespace) -> int:
    from .studio.configs import read_vehicle
    from .studio.exchange import export_vehicle
    from .studio.workspace import write_atomic

    if args.output.exists():
        raise CliError(f"{args.output} exists already")
    with _explained():
        exported = export_vehicle(read_vehicle(args.file), args.file.resolve().parent, args.output.suffix[1:].lower())
    write_atomic(args.output, exported.data)
    print(f"wrote {args.output}")
    _print_warnings(exported.notes)
    return 0


def _print_warnings(warnings: Sequence[str]) -> None:
    if warnings:
        print("\nPlease check:")
        for warning in warnings:
            print(f"  - {warning}")


# --- export --------------------------------------------------------------------------------


def _export(args: argparse.Namespace) -> int:
    from .loading import loading

    with loading():
        from .deploy.export import export_policy, install
        from .deploy.firmware import find_firmware
    from .studio.configs import read_vehicle
    from .studio.workspace import write_atomic

    source = args.id if Path(args.id).is_file() else _find_run(args).id
    with _explained():
        vehicle = read_vehicle(args.vehicle) if args.vehicle else None
    try:
        export = export_policy(source, args.target, vehicle=vehicle, store=_store(args), base_dir=args.vehicle.resolve().parent if args.vehicle else None,
                               class_name=args.name, firmware=args.firmware)
        if args.install:
            paths = install(export, find_firmware(args.firmware), force=args.force)
        else:
            paths = [args.output / name for name in export.files]
            if taken := [path for path in paths if path.exists() and not args.force]:
                raise CliError(f"{taken[0]} exists already; choose another folder with -o, or replace it with --force")
            for path, data in zip(paths, export.files.values()):
                write_atomic(path, data)
    except (ValueError, RuntimeError) as e:
        raise CliError(str(e)) from None
    for path in paths:
        print(f"wrote {path}")
    if args.install:
        print(f"it does not steer yet: the top of {paths[0].name} says what to change in main.cpp")
    report = export.report
    if report["parity"]:
        print("\ndifference from PyTorch, degrees of nozzle angle")
        _print_table(["readings", "number", "largest", "RMS"],
                     [[name, d["states"], f"{d['largest_deg']:.1g}", f"{d['rms_deg']:.1g}"] for name, d in report["parity"].items()])
    if cost := report["cost"]:
        print("\non the flight computer, estimated")
        _print_table(None, [["flash", f"{cost['flash'] / 1000:.3g} kB"], ["RAM", f"{cost['ram'] / 1000:.3g} kB"],
                            ["time per run", f"{1e6 * cost['time']:.3g} us, {cost['load']:.1%} of the processor"]])
    _print_warnings(report["notes"])
    return 0


# --- doctor --------------------------------------------------------------------------------


def _doctor(args: argparse.Namespace) -> int:
    from .studio.tools import TOOLS, native_code, torch_info

    found = {tool.name: tool.found for tool in TOOLS}
    print(f"python     {sys.version.split()[0]}  {sys.executable}")
    try:
        torch = torch_info()
        print(f"torch      {torch['version']}  devices: {', '.join(torch['devices'])}")
        if found["compiler"]:
            print("compiled   ", end="", flush=True)      # which takes a while the first time
            print(native_code())
    except ImportError as e:
        print(f"torch      cannot be loaded: {e}")
    print()
    _print_table(["optional", "for", ""], [[t.name, t.purpose, "found" if found[t.name] else f"missing; {t.hint}"] for t in TOOLS])
    return 0


def _verify(args: argparse.Namespace) -> int:
    from .studio.threads import use_one_core

    use_one_core()  # before the next imports, which load numpy
    from .loading import loading

    with loading():
        from .validation.selfcheck import run_checks
    differ = total = 0
    for check in run_checks():
        verdict = f"same in {check.digits} digits" if check.passed else f"DIFFERS by {check.difference:.2g} of it"
        print(f"{check.name:<50} {check.known:>12.7g} {check.unit:<6} {verdict:<20} {check.because}", flush=True)
        total, differ = total + 1, differ + (not check.passed)
    from .deploy.native import find_compiler

    if find_compiler() is None:
        print("\nThere is no C++ compiler, so flights do without native code, and it could not be checked. 'ember doctor' says how to get one.")
    print(f"\n{differ} of {total} differ. This installation does not compute what it should." if differ else f"\nAll {total} agree.")
    return int(differ > 0)


# --- output --------------------------------------------------------------------------------


def _print_result(run: "Run", info: Mapping[str, Any]) -> None:
    summary = {k: v for k, v in (info.get("summary") or {}).items() if k != "dispersions"}     # which are the parameters again, as a mission takes them
    tables = {k: v for k, v in summary.items() if isinstance(v, dict) and v}
    if plain := {k: v for k, v in summary.items() if k not in tables}:
        _print_numbers(plain)
    for name, table in tables.items():
        print(f"\n{_NAMES.get(name, name)}")
        if all(isinstance(row, dict) for row in table.values()):
            columns = [c for c in dict.fromkeys(c for row in table.values() for c in row) if c != "unit"]
            units = {k: _UNITS.get(k) or _READ_IN.get(row.get("unit"), (row.get("unit", ""), 1.0)) for k, row in table.items()}
            rows = [[k, *(_shown(row.get(c), units[k] if units[k][0] else _unit(c)) for c in columns), units[k][0]] for k, row in table.items()]
            _print_table(["", *(f"{_NAMES.get(c, c)} {_unit(c)[0]}".rstrip() for c in columns), ""], rows)
        else:
            _print_numbers(table, _unit(name))
    if info["status"] == "failed":
        print(f"\nfailed: {info.get('error')}")
        if (trace := run.path / "artifacts" / "traceback.txt").exists():
            print(f"details in {trace}")
    elif info["status"] == "stopped":
        print("\nstopped before the end")


#: What the parts of a summary and their columns are called for people, where that needs more words.
_NAMES = {
    "spread": "all flights: the median, and the range from 5 % to 95 % that holds nine out of ten", "p50": "median", "p5": "5 %", "p95": "95 %",
    "nominal": "nominal flight", "contenders": "contenders, medians of their flights",
    "landed_rate": "lands safely", "held_rate": "held", "held_within_deg": "held within", "success_rate": "reaches the goal",
}
#: Numbers whose names do not give their unit: the unit they are shown in, and its size in SI units. A table of such a name has it for all its numbers.
_UNITS = {
    **dict.fromkeys(["apogee", "burnout_altitude", "drift", "landing_east", "landing_north"], ("m", 1.0)),
    **dict.fromkeys(["apogee_time", "burnout_time", "deployment_delay", "flight_time"], ("s", 1.0)),
    **dict.fromkeys(["max_speed", "rail_exit_speed", "deployment_speed", "landing_speed", "wind_limit"], ("m/s", 1.0)),
    **dict.fromkeys(["max_tilt", "max_alpha"], ("deg", math.pi / 180)),
    **dict.fromkeys(["min_stability", "max_stability"], ("calibres", 1.0)),
    "max_acceleration": ("m/s^2", 1.0), "max_dynamic_pressure": ("Pa", 1.0), "held_within_deg": ("deg", 1.0),
    **dict.fromkeys(["landed_rate", "held_rate", "success_rate", "at_least", "nozzle_use", "stable_share"], ("%", 0.01)),
    **dict.fromkeys(["cp", "built-in cp", "length"], ("m", 1.0)), "mass": ("kg", 1.0), "delay_margin": ("ms", 1e-3),
    **dict.fromkeys(["tilt_mean", "tilt_p95", "tilt_final"], ("deg", 1.0)),
}
#: What the rows of a table that name their unit are shown in instead. A factor has none.
_READ_IN = {"rad": ("deg", math.pi / 180), "x": ("", 1.0)}


def _unit(name: str, otherwise: tuple[str, float] = ("", 1.0)) -> tuple[str, float]:
    return _UNITS.get(name, otherwise)


def _shown(value: Any, unit: tuple[str, float]) -> str:
    return _number(value / unit[1] if isinstance(value, float) else value)


def _print_numbers(numbers: Mapping[str, Any], unit: tuple[str, float] = ("", 1.0)) -> None:
    _print_table(None, [[_NAMES.get(name, name), _shown(value, _unit(name, unit)), _unit(name, unit)[0]] for name, value in numbers.items()])


def _print_table(header: Sequence[str] | None, rows: Iterable[Sequence[str]]) -> None:
    rows = [list(map(str, r)) for r in ([header] if header else []) + list(rows)]
    widths = [max(map(len, column)) for column in zip(*rows)]
    for row in rows:
        print("  ".join(cell.ljust(w) for cell, w in zip(row, widths)).rstrip())


def _number(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:.4g}"
    return "" if value is None else value if isinstance(value, str) else json.dumps(value)


def _duration(seconds: float) -> str:
    s = round(seconds)
    return f"{s // 3600}:{s // 60 % 60:02}:{s % 60:02}" if s >= 3600 else f"{s // 60}:{s % 60:02}"


def _age(timestamp: str) -> str:
    seconds = (datetime.now(timezone.utc) - datetime.fromisoformat(timestamp)).total_seconds()
    for unit, size in (("day", 86400), ("hour", 3600), ("minute", 60)):
        if seconds >= size:
            n = int(seconds // size)
            return f"{n} {unit}{'s' if n > 1 else ''} ago"
    return "just now"


if __name__ == "__main__":
    raise SystemExit(main())
