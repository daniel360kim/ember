"""A trained policy as C++ for the flight computer.

:func:`write_cpp` turns a :class:`~ember_sim.learn.policy.PolicyController` into one header and one
source file with a class that implements ``ctrl::Controller`` of the firmware: from the estimated
state through observations, network and action mapping to the gimbal command. The class has no
heap, no exceptions and no doubles, and all its memory is in the object, so the linker knows it.

Apart from the conventions listed in ``deploy.convention``, two more things differ. The firmware
calls its controller a thousand times per second, while a policy knows only the rate it was trained
at. So the network runs at its own rate and its command is held in between. And the firmware tells no
time. The clock of the policy starts with the first call, when the launch has been detected.

The C++ is written by hand, not derived from the Python, so every export is compared with PyTorch
(``deploy.parity``) before anybody gets it.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Sequence

import torch
from torch import nn

from ..control.guidance import AttitudeProfile, HoldLaunchAttitude
from ..control.guidance_base import HoldVertical
from ..learn.observations import INTEGRAL_LIMIT
from ..learn.policy import ActorNet, BodyTorque, MountMotion, NozzleAngle, NozzleRate, PolicyController
from .cpp_code import Code, NotExportable, Surroundings, aligned, file_stem, indented, number
from .cpp_controllers import add_controller, add_schedule, reference_rate

__all__ = ["CppSource", "NotExportable", "Surroundings", "check_exportable", "write_cpp"]

CONTROL_RATE = 1000.0       # Hz, how often main.cpp calls its controller

_CLASS_NAME = re.compile(r"[A-Z][A-Za-z0-9]*")


@dataclass(frozen=True)
class CppSource:
    """The two files, and what they ask of the flight computer."""

    class_name: str
    header: str
    source: str
    numbers: int                # constants in tables
    object_bytes: int           # size of the object on a 32-bit processor
    multiply_adds: int          # in one run of the network
    functions: int              # evaluations of exp, tanh and the like in one run

    @property
    def stem(self) -> str:
        return file_stem(self.class_name)

    @property
    def files(self) -> dict[str, str]:
        return {f"{self.stem}.h": self.header, f"{self.stem}.cpp": self.source}


def write_cpp(policy: PolicyController, surroundings: Surroundings, *, class_name: str = "PolicyController", about: Sequence[tuple[str, str]] = ()) -> CppSource:
    """
    Args:
        policy: as :func:`~ember_sim.learn.policy.load_policy` returns it.
        class_name: of the C++ class, in ``CamelCase``. The files are named after it.
        about: lines for the comment at the top, as pairs of a label and a text.

    Raises:
        NotExportable: the policy needs something the flight computer does not have.
    """
    if not _CLASS_NAME.fullmatch(class_name):
        raise ValueError(f"{class_name!r} cannot be the name of the C++ class; use letters and digits, a capital first, for example PolicyController")
    check_exportable(policy, surroundings)
    code, facts = Code(surroundings), policy.interface.facts
    _reference(code)
    observation = _observe(code, policy)
    _network(code, policy.actor, observation)
    _act(code, policy)
    header = code.header(class_name, about=about, limit=facts.gimbal_limit, period=facts.dt)
    return CppSource(class_name, header, code.source(class_name), code.numbers, code.object_bytes, code.multiply_adds, code.functions)


def check_exportable(policy: PolicyController, surroundings: Surroundings) -> None:
    """Refuse what the flight computer has no signals, no outputs or no time for."""
    interface = policy.interface
    unknown = [name for name in ("velocity", "position") if name in interface.observer.features]
    if unknown:
        raise NotExportable(
            f"the policy sees {' and '.join(unknown)}, which the flight computer cannot measure: ctrl::CtrlInput has the attitude, body rates, "
            "specific force, altitude and climb rate. Train it on 'altitude' and 'vertical_speed' instead")
    if interface.rule is not None:
        raise NotExportable("the policy lights a landing motor, which the flight computer has no way to do: ctrl::GimbalCmd only moves the nozzle")
    if isinstance(interface.actions, MountMotion):
        raise NotExportable("the policy steers the mount itself, and the C++ export cannot write that yet. Train one with another action to put it on the flight computer")
    if not isinstance(surroundings.guidance, (HoldVertical, HoldLaunchAttitude, AttitudeProfile)):
        raise NotExportable("the policy was trained to return to the pad. That needs the horizontal position and velocity, which the flight computer cannot measure")
    if 1.0 / interface.facts.dt > CONTROL_RATE * (1.0 + 1e-6):
        raise NotExportable(f"the policy was trained at {1.0 / interface.facts.dt:g} Hz, but the control loop of the firmware runs at {CONTROL_RATE:g} Hz; "
                            "train it with a lower avionics.control_rate")
    if not all(torch.isfinite(p).all() for p in policy.parameters()):
        raise NotExportable("the network has weights that are not finite numbers; its training has failed")


# --- from the reading to the observation -----------------------------------------------------------------


def _reference(code: Code) -> None:
    """``error``: the shortest turn, about body x and y, that takes the nose where it should point, rad.
    Its length is twice the sine of half the angle; ``cos_half`` is the cosine of that half."""
    guidance = code.surroundings.guidance
    code.reads("quat")
    if isinstance(guidance, HoldVertical):
        code.step("""
            // The shortest turn that brings the nose up, about body x and y, rad.
            const float w = in.quat[0], x = in.quat[1], y = in.quat[2], z = in.quat[3];
            const float cos_half = std::max(std::sqrt(w * w + z * z), 1e-6f);
            const float turn = -2.0f / cos_half;
            const float error[2] = {turn * (w * x + y * z), turn * (w * y - x * z)};
            """)
        return
    code.uses("Rotate")
    if isinstance(guidance, HoldLaunchAttitude):
        code.remember("nose", 3, "where it pointed in the first run, world axes")
        code.step("""
            // The nose should stay where it pointed at launch.
            if (!m.running) {
              const float forward[3] = {0.0f, 0.0f, 1.0f};
              Rotate(in.quat, 1.0f, forward, m.nose);
            }
            float wanted[3];  // in body axes
            Rotate(in.quat, -1.0f, m.nose, wanted);
            """)
    else:
        _follow_profile(code, guidance)
    code.step("""
        // The shortest turn that takes the nose there, about body x and y, rad.
        const float cos_half = std::sqrt(std::max(0.5f + 0.5f * wanted[2], 1e-6f));
        const float error[2] = {-wanted[1] / cos_half, wanted[0] / cos_half};
        """)


def _follow_profile(code: Code, guidance: AttitudeProfile) -> None:
    """``wanted``: where an attitude profile wants the nose, and ``wanted_rate``: how fast that turns, in body axes."""
    code.needs_time()
    code.table("kProfileTime", guidance.time, "Attitude profile: s since the ignition command, and for every interval the cubics of the lean\n"
                                              "// toward east and north in rad, highest power first.")
    code.table("kProfileLean", guidance.cubics.flatten(1))
    code.functions += 2
    code.step("""
        // The lean of the profile points where the nose tips to and is as long as the tilt.
        int leg = 0;
        while (leg < @last@ && time >= kProfileTime[leg + 1])
          ++leg;
        const float s = std::clamp(time, kProfileTime[0], kProfileTime[@knots@]) - kProfileTime[leg];
        const float(&c)[8] = kProfileLean[leg];
        const float east = ((c[0] * s + c[2]) * s + c[4]) * s + c[6];
        const float north = ((c[1] * s + c[3]) * s + c[5]) * s + c[7];
        const float east_rate = (3.0f * c[0] * s + 2.0f * c[2]) * s + c[4];
        const float north_rate = (3.0f * c[1] * s + 2.0f * c[3]) * s + c[5];

        // From there the direction of the nose, its derivative and the rate at which it turns.
        const float tilt2 = east * east + north * north;
        const float tilt = std::sqrt(tilt2);
        const float up = std::cos(tilt);
        const float ratio = tilt > 1e-2f ? std::sin(tilt) / tilt : 1.0f - tilt2 / 6.0f;
        const float outward = east * east_rate + north * north_rate;
        const float bend = outward * (tilt > 1e-2f ? (up - ratio) / tilt2 : -1.0f / 3.0f);
        const float nose[3] = {east * ratio, north * ratio, up};
        const float dx = east_rate * ratio + east * bend;
        const float dy = north_rate * ratio + north * bend;
        const float dz = -outward * ratio;
        const float swing[3] = {
            nose[1] * dz - nose[2] * dy, nose[2] * dx - nose[0] * dz, nose[0] * dy - nose[1] * dx};
        float wanted[3], wanted_rate[3];  // in body axes
        Rotate(in.quat, -1.0f, nose, wanted);
        Rotate(in.quat, -1.0f, swing, wanted_rate);
        """, last=len(guidance.time) - 2, knots=len(guidance.time) - 1)


def _observe(code: Code, policy: PolicyController) -> str:
    """Adds what ``learn.observations.Observer`` does. Returns the name of the array with the observation."""
    observer, facts = policy.interface.observer, policy.interface.facts
    if "attitude_integral" in observer.features:
        code.remember("integral", 2, "of the attitude error, rad s")
        code.constant("kPeriod", facts.dt, "s")
        code.constant("kIntegralLimit", INTEGRAL_LIMIT, "rad s")
        code.step("""
            for (int i = 0; i < 2; ++i)
              m.integral[i] = std::clamp(m.integral[i] + kPeriod * error[i], -kIntegralLimit, kIntegralLimit);
            """)
    if "burn_fraction" in observer.features:
        _burn_clock(code, facts.ignition_delay)
        code.constant("kBurnTime", facts.burn_time, "s, nominal")
        code.step("const float burn = std::clamp((time - kIgnitionDelay) / kBurnTime, 0.0f, 1.0f);")

    values = [value for feature in observer.features for value in _signal(code, feature, policy.interface.act_dim)]
    terms = [value if gain == 1.0 else f"{value} * {number(gain)}" for value, gain in zip(values, observer.gain[0].tolist(), strict=True)]
    entries = indented(aligned([(f"{term},", f"// {label}") for term, label in zip(terms, observer.scales, strict=True)]), 4)
    now, past = len(terms), observer.size - len(terms)
    if not past:
        code.step(f"// What the network sees: every signal over the scale it was trained with.\nconst float observation[{now}] = {{\n{entries}\n}};")
        return "observation"
    code.remember("observation", observer.size, f"of the last {observer.history} runs, newest first")
    code.step(f"""
// What the network sees: every signal over the scale it was trained with, the newest first.
const float now[{now}] = {{
{entries}
}};
std::copy_backward(m.observation, m.observation + {past}, std::end(m.observation));
std::copy(std::begin(now), std::end(now), m.observation);
""")
    return "m.observation"


def _signal(code: Code, feature: str, actions: int) -> list[str]:
    """C++ expressions, in SI units, for the numbers of a feature."""
    match feature:
        case "attitude_error":
            return ["error[0]", "error[1]"]
        case "attitude_integral":
            return ["m.integral[0]", "m.integral[1]"]
        case "body_rate":
            code.reads("gyro_rps")
            return [f"in.gyro_rps[{i}]" for i in range(3)]
        case "specific_force":
            code.reads("accel_mps2")
            return [f"in.accel_mps2[{i}]" for i in range(3)]
        case "vertical_speed":
            code.reads("vz_mps")
            return ["in.vz_mps"]
        case "altitude":
            if code.surroundings.pad_altitude is None:
                raise NotExportable("the policy sees the altitude, which the simulator counts from the ground to the centre of mass and the flight computer "
                                    "from where it stands on the pad; pass the vehicle it flies on, to know the difference")
            code.reads("alt_m")
            code.constant("kPadAltitude", code.surroundings.pad_altitude, "m, of the centre of mass before launch")
            return ["(in.alt_m + kPadAltitude)"]
        case "previous_action":
            code.remember("action", actions, "what the network gave last")
            return [f"m.action[{i}]" for i in range(actions)]
        case "reference_rate":
            return list(reference_rate(code))
        case "time":
            code.needs_time()
            return ["time"]
        case "burn_fraction":
            return ["burn"]
    raise NotExportable(f"there is no C++ version of the observation {feature!r}")


def _burn_clock(code: Code, ignition_delay: float) -> None:
    code.needs_time()
    code.constant("kIgnitionDelay", ignition_delay, "s from the command to the first thrust")


# --- from the observation to the nozzle ---------------------------------------------------------------------


def _network(code: Code, actor: ActorNet, observation: str) -> None:
    """``action``: what the network gives, -1 to 1."""
    code.uses("Multiply", "Dense", "Tanh")
    activation = {"tanh": "Tanh", "relu": "Relu", "elu": "Elu"}[actor.spec.activation]
    steps, below = ["// The network."], observation

    def dense(name: str, weight: torch.Tensor, bias: torch.Tensor, source: str, out: str) -> None:
        code.table(f"k{name}Weight", weight)
        code.table(f"k{name}Bias", bias)
        code.multiply_adds += weight.numel()
        steps.append(f"Dense(k{name}Weight, k{name}Bias, {source}, {out});")

    for i, layer in enumerate((m for m in actor.body if isinstance(m, nn.Linear)), start=1):
        code.uses(activation)
        code.layer(f"layer{i}_", layer.out_features)
        code.functions += layer.out_features * (activation != "Relu")
        dense(f"Layer{i}", layer.weight, layer.bias, below, f"layer{i}_")
        below = f"layer{i}_"
        steps.append(f"{activation}({below});")
    if actor.cell is not None:
        size = actor.cell.hidden_size
        code.uses("Gru")
        code.remember("hidden", size, "state of the recurrent layer")
        code.layer("from_input_", 3 * size)
        code.layer("from_state_", 3 * size)
        code.functions += 3 * size
        dense("GruInput", actor.cell.weight_ih, actor.cell.bias_ih, below, "from_input_")
        dense("GruState", actor.cell.weight_hh, actor.cell.bias_hh, "m.hidden", "from_state_")
        below = "m.hidden"
        steps.append(f"Gru(from_input_, from_state_, {below});")
    steps.append(f"float action[{actor.act_dim}];")
    code.functions += actor.act_dim
    dense("Output", actor.head.weight, actor.head.bias, below, "action")
    steps.append("Tanh(action);")
    if any("float action[" in member.declaration for member in code.memory):
        steps.append("std::copy(std::begin(action), std::end(action), m.action);")
    code.step("\n".join(steps))


def _act(code: Code, policy: PolicyController) -> None:
    """``nozzle``: the angles ``(dx, dy)`` of the simulator, rad."""
    actions, facts = policy.interface.actions, policy.interface.facts
    if isinstance(actions, NozzleAngle):
        code.constant("kFullAngle", actions.limit, "rad, nozzle angle for an action of 1")
        code.step("""
            // Angles of the nozzle toward body x and y, rad.
            const float nozzle[2] = {kFullAngle * action[0], kFullAngle * action[1]};
            """)
    elif isinstance(actions, NozzleRate):
        code.remember("nozzle", 2, "angles toward body x and y, rad")
        code.constant("kFullStep", actions.step, "rad in a run, for an action of 1")
        code.constant("kLargestAngle", actions.limit, "rad")
        code.step("""
            // The network says how fast the nozzle should turn toward body x and y.
            for (int i = 0; i < 2; ++i)
              m.nozzle[i] = std::clamp(m.nozzle[i] + kFullStep * action[i], -kLargestAngle, kLargestAngle);
            const float(&nozzle)[2] = m.nozzle;
            """)
    elif isinstance(actions, BodyTorque):
        _burn_clock(code, facts.ignition_delay)
        add_schedule(code, "kTorque", actions.per_radian, "Torque of a radian of nozzle angle, N m")
        code.constant("kFullTorque", actions.full, "N m, for an action of 1")
        code.step("""
            // The network asks for a torque about body x and y. Thrust toward +y turns about +x, thrust
            // toward +x about -y.
            float torque[1];
            Interpolate(kTorque, kTorqueStart, kTorqueRate, time - kIgnitionDelay, torque);
            const float per_torque = kFullTorque / torque[0];
            const float nozzle[2] = {-per_torque * action[1], per_torque * action[0]};
            """)
    else:
        code.step("float nozzle[2];  // angles toward body x and y, rad")
        add_controller(code, actions.base)
        code.constant("kAuthority", actions.authority, "rad, correction for an action of 1")
        code.step("""
            // The network corrects that.
            for (int i = 0; i < 2; ++i)
              nozzle[i] += kAuthority * action[i];
            """)
