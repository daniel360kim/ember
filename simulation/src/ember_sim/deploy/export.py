"""From a training run to files that something else can run.

::

    export = export_policy("20261223-210000-atlas-shac-1a2b", "cpp")
    export.files            # {"policy_controller.h": b"...", "policy_controller.cpp": b"..."}
    export.report           # how it compares with PyTorch, what it costs, what to look out for
    install(export, find_firmware())

Nothing leaves here unchecked. Every export runs next to the original policy on the readings of
simulated flights and on random ones, and is refused if the two do not agree on the nozzle angles.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import date
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from ..control.guidance import build_guidance
from ..learn.policy import PolicyController, checkpoint_path, load_policy
from ..runs import Run, RunStore
from ..spec.control import GuidanceSpec
from ..spec.training import AscentTask, LandingTask, TrainingSpec
from ..spec.vehicle import VehicleSpec
from .cpp import CppSource, NotExportable, Surroundings, write_cpp
from .cpp_code import MARK
from .firmware import LaunchCheck, activation, check_launch, find_firmware, load_flight_computer
from .graph import GraphController, PolicyGraph, write_onnx, write_torchscript
from .native import BuildError, find_compiler
from .parity import CompiledPolicy, Difference, compare, flight_recording, random_recording

if TYPE_CHECKING:
    from ..control.base import Controller
    from ..sim.vehicle import Vehicle

__all__ = ["Cost", "Export", "ExportError", "NotExportable", "Trained", "code_on_board", "export_policy", "install", "load_trained"]

Target = Literal["cpp", "onnx", "torchscript"]

TOLERANCE = 0.01            # deg of nozzle angle; far above rounding errors in single precision, far below what a servo can do

_NOTICED = 0.2              # s from the first thrust until the launch could be detected, for rockets where it never is
_ON_BOARD = "RehearsedPolicy"   # name of a policy that is flown before it is installed, which the firmware does not have yet


class ExportError(RuntimeError):
    """The exported policy does not do what the original does, or nobody has checked."""


# --- what is exported -------------------------------------------------------------------------------


@dataclass(frozen=True)
class Trained:
    """A policy and what is known about where it comes from."""

    policy: PolicyController        # in double precision
    checkpoint: Path
    run: Run | None                 # the training run it lies in
    training: TrainingSpec | None   # of that run, or made up for a vehicle that was named
    vehicle: "Vehicle | None"

    @property
    def guidance(self) -> GuidanceSpec:
        """What the policy was trained to follow; nose up if nobody knows."""
        task = self.training.task if self.training else None
        return task.guidance if isinstance(task, AscentTask) else GuidanceSpec()

    def flights(self) -> TrainingSpec:
        """Flights like those of the training. What a bare checkpoint is for shows in its interface."""
        if self.run is not None:
            return self.training
        task = LandingTask() if self.policy.interface.rule is not None else AscentTask()
        return self.training.model_copy(update={"task": task, "policy": self.policy.interface.spec})

    def about(self) -> dict[str, str]:
        """Labels and texts for people."""
        interface, net = self.policy.interface, self.policy.actor
        spec, observer = interface.spec, interface.observer
        sizes = [net.obs_dim, *(spec.hidden if spec.type != "linear" else ()), net.act_dim]
        seen = ", ".join(observer.features) + (f" of the last {observer.history} periods" if observer.history > 1 else "")
        given = {"gimbal": "nozzle angle", "gimbal_rate": "nozzle rate", "torque": "body torque", "mount": "turning speed and tilt of the mount"}
        return {
            **({"policy": self.training.name} if self.run else {}), **({"run": self.run.id} if self.run else {}),
            "checkpoint": self.checkpoint.name, "vehicle": interface.facts.vehicle,
            "network": f"{spec.type} {'-'.join(map(str, sizes))}" + (f", {spec.activation}" if spec.type == "mlp" else ""),
            "observes": seen, "commands": given.get(spec.action) or f"correction to the {spec.residual_base.type} controller",
            "guidance": self.guidance.type.replace("_", " "),
        }


def load_trained(source: str | Path, vehicle: VehicleSpec | None = None, *, store: RunStore | None = None, base_dir: Path | None = None) -> Trained:
    """
    Args:
        source: a run id, or the path of a checkpoint.
        vehicle: the rocket it will fly on, if that is not the one of its training run.
        store: where run ids are looked up; the default run folder when omitted.
        base_dir: folder that file names in ``vehicle`` start from.
    """
    from ..learn.env import build_vehicle

    path = checkpoint_path(source, store)
    run = _run_around(path)
    training = TrainingSpec.model_validate(run.config) if run else None
    if vehicle is not None:
        training = training.model_copy(update={"vehicle": vehicle}) if training else TrainingSpec(vehicle=vehicle)
    rocket = build_vehicle(training, base_dir) if training else None
    return Trained(load_policy(path, rocket).double(), path, run, training, rocket)


def _run_around(checkpoint: Path) -> Run | None:
    """The training run in whose folder a checkpoint lies."""
    folder = checkpoint.resolve().parent
    if folder.name != "checkpoints" or not (folder.parent / "run.json").is_file():
        return None
    run = Run(folder.parent)
    return run if run.info["kind"] == "train" else None


# --- what it costs --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Cost:
    """What a policy takes of a Teensy 4.1, a Cortex-M7 at 600 MHz.

    Estimated by the rule below. The multiply-adds of a matrix product wait for each other, for as long
    as LLVM's model of the processor gives VFMA.F32. An exp or tanh is some 30 operations and one or two
    divisions, one after the other. The size of the code is what clang makes of it for this processor,
    rounded up. The linker script of the Teensy copies constants to fast memory, so they count twice.
    """

    flash: int                  # bytes
    ram: int                    # bytes
    operations: int             # floating-point operations in one run of the network
    time: float                 # s for one run
    load: float                 # share of the processor

    RULE = "4 bytes per constant and 3 kB of code; 6 cycles per multiply-add and 200 per exp or tanh"

    @classmethod
    def of(cls, source: CppSource, period: float) -> "Cost":
        time = (6 * source.multiply_adds + 200 * source.functions) / 600e6
        return cls(flash=4 * source.numbers + 3000, ram=4 * source.numbers + source.object_bytes, operations=2 * source.multiply_adds + 30 * source.functions,
                   time=time, load=time / period)


# --- exporting --------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Export:
    target: Target
    files: dict[str, bytes]
    report: dict[str, Any]      # plain values, see docs/studio-api.md
    cpp: CppSource | None = None


def export_policy(source: str | Path | Trained, target: Target = "cpp", *, vehicle: VehicleSpec | None = None, store: RunStore | None = None,
                  base_dir: Path | None = None, class_name: str = "PolicyController", firmware: str | Path | None = None) -> Export:
    """Write a trained policy for another computer, and make sure that it still does the same.

    Args:
        source, vehicle, store, base_dir: see :func:`load_trained`.
        class_name: of the C++ class; the files are named after it.
        firmware: folder with the sources of the flight computer, if it is not next to the simulation.

    Raises:
        NotExportable: the policy needs something that the target does not have.
        ExportError: the export computes something else. That would be a mistake in this package.
    """
    trained = source if isinstance(source, Trained) else load_trained(source, vehicle, store=store, base_dir=base_dir)
    if target == "cpp":
        return _export_cpp(trained, class_name, find_firmware(firmware))
    graph = PolicyGraph(trained.policy, build_guidance(trained.guidance))
    description = graph.description(trained.about())
    data = (write_onnx if target == "onnx" else write_torchscript)(graph, description)
    parity = _compare(trained, GraphController(graph, data, target))
    return Export(target, {"policy.onnx" if target == "onnx" else "policy.pt": data}, _report(trained, target, parity, interface=description))


def code_on_board(source: str | Path, vehicle: "Vehicle", firmware: Path, *, store: RunStore | None = None) -> CppSource:
    """The code that an export writes, to be flown in the simulator by the flight computer of ``vehicle``.

    Nobody compares it with the original first, which takes longer than to fly it. What flies is the code itself.
    """
    path = checkpoint_path(source, store)
    run = _run_around(path)
    training = TrainingSpec.model_validate({**run.config, "vehicle": vehicle.spec}) if run else TrainingSpec(vehicle=vehicle.spec)
    trained = Trained(load_policy(path, vehicle).double(), path, run, training, vehicle)
    launch = check_launch(vehicle, load_flight_computer(firmware))
    return write_cpp(trained.policy, _surroundings(trained, launch), class_name=_ON_BOARD)


def _export_cpp(trained: Trained, class_name: str, firmware: Path) -> Export:
    compiler, about, period = find_compiler(), trained.about(), trained.policy.dt
    launch = obstacle = None
    if compiler and trained.vehicle:
        try:
            launch = check_launch(trained.vehicle, load_flight_computer(firmware))
        except BuildError as e:     # which it may do half way through somebody's changes, and is no fault of the policy
            obstacle = f"Nobody has checked whether the flight computer notices the launch of this rocket, because its code does not compile here: {e}"
    surroundings = _surroundings(trained, launch)
    draft = write_cpp(trained.policy, surroundings, class_name=class_name)
    parity = None
    if compiler:
        compiled = CompiledPolicy(draft, firmware, dt=period, pad_altitude=surroundings.pad_altitude)
        parity = _compare(trained, compiled, surroundings.start_time or 0.0)
    cost = Cost.of(draft, period)
    lines = {**about, "rate": f"{1 / period:g} Hz", "costs": _in_words(cost), "checked": _verdict(parity), "written": date.today().isoformat()}
    # The same code once more, now that it is known what to say about it.
    final = write_cpp(trained.policy, surroundings, class_name=class_name, about=[(name.capitalize(), text) for name, text in lines.items()])
    report = _report(trained, "cpp", parity, cost=cost, launch=launch, obstacle=obstacle, install=_installation(firmware, final))
    return Export("cpp", {name: text.encode() for name, text in final.files.items()}, report, final)


def _installation(firmware: Path, code: CppSource) -> dict[str, Any]:
    """Where the files belong and what to change there, for somebody who does it by hand."""
    folder = firmware / "src" / "control"
    try:
        edits = [asdict(edit) for edit in activation(firmware, code)]
    except BuildError:      # the comment at the top of the header says it in general
        edits = None
    return {"folder": str(folder), "main": str(firmware / "src" / "main.cpp"), "edits": edits, "existing": [name for name in code.files if (folder / name).exists()]}


def _surroundings(trained: Trained, launch: LaunchCheck | None) -> Surroundings:
    guidance = build_guidance(trained.guidance).double()
    if trained.vehicle is None:
        return Surroundings(guidance)
    from ..control.linearize import steered_window, vertical_flight

    start = launch.time if launch and launch.time is not None else steered_window(trained.vehicle)[0] + _NOTICED
    return Surroundings(guidance, start, float(vertical_flight(trained.vehicle, [0.0]).state[0, 2]))


def _compare(trained: Trained, other: "Controller", start_time: float = 0.0) -> dict[str, Difference]:
    """Differences between the policy and its export, by the kind of readings."""
    recordings = {"flights": flight_recording(trained.policy, trained.flights(), trained.vehicle)} if trained.vehicle else {}
    recordings["random"] = random_recording()
    guidance, limit = build_guidance(trained.guidance).double(), trained.policy.interface.facts.gimbal_limit
    parity = {name: compare(trained.policy, other, recording, guidance, limit=limit, start_time=start_time) for name, recording in recordings.items()}
    worst = max(d.largest_deg for d in parity.values())
    if not worst <= TOLERANCE:      # also if it is not a number
        raise ExportError(f"the exported policy commands nozzle angles up to {worst:.3g} degrees away from those of the original, so nothing was written. "
                          "This is a mistake in ember_sim.deploy; please report it together with the checkpoint")
    return parity


# --- the report ----------------------------------------------------------------------------------------------


def _report(trained: Trained, target: Target, parity: dict[str, Difference] | None, *, cost: Cost | None = None, launch: LaunchCheck | None = None,
            obstacle: str | None = None, install: dict[str, Any] | None = None, interface: dict[str, Any] | None = None) -> dict[str, Any]:
    """``obstacle`` says what kept somebody from knowing about the ``launch``."""
    return {
        "target": target, "policy": trained.about(), "rate": 1.0 / trained.policy.dt,
        "parity": {name: asdict(d) for name, d in parity.items()} if parity else None, "tolerance_deg": TOLERANCE,
        "cost": {**asdict(cost), "rule": Cost.RULE} if cost else None, "launch": asdict(launch) if launch else None, "install": install, "interface": interface,
        "notes": _notes(trained, target, parity, obstacle or (launch.problem if launch else None)),
    }


def _notes(trained: Trained, target: Target, parity: dict[str, Difference] | None, launch_problem: str | None) -> list[str]:
    """What to look out for, most important first."""
    notes = [launch_problem] if launch_problem else []
    if parity is None:
        notes.append("There is no C++ compiler here, so nobody has compared the code with PyTorch. Install g++ or clang++ and export it again before it flies")
    elif trained.vehicle is None:
        notes.append("Nobody knows which vehicle this policy was trained on, so it was compared on random readings only. Name the vehicle to add flights")
    if target == "cpp" and trained.run and trained.training.estimator.type != "mahony":
        notes.append(f"The policy was trained on the estimator {trained.training.estimator.type!r}, but the flight computer works with 'mahony'. "
                     "Fly it with that in the simulator before it flies outside")
    if target == "cpp" and "body_rate" in trained.policy.interface.observer.features:
        notes.append("The firmware hands its controller the gyro as it comes. Its zero offset is only taken out inside the attitude filter")
    return notes


def _in_words(cost: Cost) -> str:
    return (f"{cost.flash / 1000:.0f} kB of flash, {cost.ram / 1000:.0f} kB of RAM, {cost.operations} floating-point operations "
            f"in about {1e6 * cost.time:.0f} us per run, {cost.load:.1%} of a 600 MHz Cortex-M7 (estimate)")


def _verdict(parity: dict[str, Difference] | None) -> str:
    if parity is None:
        return "not compared with PyTorch"
    readings = {"flights": "readings of simulated flights", "random": "random readings"}
    parts = [f"{d.largest_deg:.1g} deg on {d.states} {readings[name]}" for name, d in parity.items()]
    return f"nozzle angles differ from PyTorch by at most {' and '.join(parts)}"


# --- into the firmware -------------------------------------------------------------------------------------------


def install(export: Export, firmware: Path, *, force: bool = False) -> list[Path]:
    """Put an exported C++ policy next to the controllers of the firmware. Nothing else there changes.

    Args:
        force: replace the files of an earlier export. What Ember has not written is never replaced.

    Raises:
        FileExistsError: there are such files, and no ``force``, or other files of that name.
        ExportError: the export has not been compared with the original policy.
    """
    if export.target != "cpp":
        raise ExportError(f"the flight computer runs C++, not {export.target}; export the policy with the target 'cpp'")
    if export.report["parity"] is None:
        raise ExportError("the code has not been compared with PyTorch, so it does not go into the firmware; install g++ or clang++ and export it again")
    paths = [firmware / "src" / "control" / name for name in export.files]
    for path in filter(Path.exists, paths):
        if not path.read_text(encoding="utf-8").startswith(MARK):
            raise FileExistsError(f"{path} was not written by Ember, so it is not replaced; choose another name for the class")
        if not force:
            raise FileExistsError(f"{path} exists already; use --force to replace it")
    for path, data in zip(paths, export.files.values()):
        path.write_bytes(data)
    return paths
