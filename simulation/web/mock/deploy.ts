import type { FirmwareSpec } from "../src/api/specs";
import type { DeployTarget, FirmwareCheck, FirmwareStatus, FlightEvent, PolicyExport } from "../src/api/types";
import type { MockFlight } from "./flight";
import { random } from "./random";
import type { policyMessage, trainedOn } from "./training";

/** The flight computer: a policy in its language, how it answers, and what it makes of a flight. */

const SOURCE = "/home/me/rockets/firmware/flight_computer";
export const firmware: FirmwareStatus = { source: SOURCE, compiler: "g++", problem: null };

// --- files ------------------------------------------------------------------------------------------------

interface Wanted {
  run: string;
  checkpoint?: string;
  target?: DeployTarget;
  class_name?: string;
}

/** Tables as long as those of a real policy, of numbers that mean nothing. */
function table(name: string, rows: number, columns: number): string {
  const noise = random(rows * columns);
  const number = () => `${(0.4 * noise.normal()).toPrecision(8)}f`;
  const lines = Array.from({ length: rows }, () => `    {${Array.from({ length: columns }, number).join(", ").replace(/((?:\S+ ){6})/g, "$1\n     ")}},`);
  return [`constexpr float ${name}[${rows}][${columns}] = {`, ...lines, "};"].join("\n");
}

const header = (name: string, run: string, vehicle: string) => `// Trained policy for the flight computer. Written by the mock server, which knows nothing about policies.
//
//   Run         ${run}
//   Vehicle     ${vehicle}
//
// To fly it, declare a ctrl::${name} in main.cpp, reset it where Arm() resets
// g_controller, and call its Update() in place of the one of g_controller.

#pragma once

#include <cstdint>

#include "controller.h"

namespace ctrl {

class ${name} : public Controller {
public:
  // The network runs at the rate it was trained at. In between its command is held.
  static constexpr uint32_t kPeriodUs = 10000;

  GimbalCmd Update(const CtrlInput& in, float dt) override;
  void Reset() override;
};

}  // namespace ctrl
`;

const source = (name: string, file: string, sizes: readonly number[]) => `#include "${file}.h"

#include <cmath>

namespace ctrl {

namespace {

${sizes.slice(1).map((n, i) => table(`kLayer${i + 1}Weight`, n, sizes[i]!)).join("\n\n")}

}  // namespace

GimbalCmd ${name}::Update(const CtrlInput& in, float dt) {
  GimbalCmd command = {};
  if (dt <= 0.0f) return command;  // nothing to do yet
  command.x_deg = 5.0f * std::tanh(in.gyro_rps[0] * kLayer1Weight[0][0]);
  return command;
}

void ${name}::Reset() {}

}  // namespace ctrl
`;

export function exported({ vehicle }: ReturnType<typeof trainedOn>, facts: ReturnType<typeof policyMessage>["header"], { run, checkpoint = "best.pt", target = "cpp", class_name: name = "PolicyController" }: Wanted): PolicyExport {
  const file = name.replace(/(?<=[a-z0-9])(?=[A-Z])/g, "_").toLowerCase();
  const { inputs, sizes, period, cost } = facts as { inputs: string[]; sizes: number[]; period: number; cost: PolicyExport["report"]["cost"] };
  const inCpp = target === "cpp";
  return {
    files: inCpp ? [{ name: `${file}.h`, text: header(name, run, vehicle.name) }, { name: `${file}.cpp`, text: source(name, file, sizes) }] : [{ name: target === "onnx" ? "policy.onnx" : "policy.pt", base64: btoa("not a policy") }],
    report: {
      target, policy: { run, checkpoint }, rate: 1 / period, tolerance_deg: 0.01, notes: [], cost: inCpp ? cost : null, launch: inCpp ? { time: 0.3, weakest_thrust: 0.5 } : null,
      parity: { flights: { largest_deg: 3.1e-6, rms_deg: 4e-7, command_deg: 0.8, states: 21_760, sequences: 64 }, random: { largest_deg: 4.7e-6, rms_deg: 9e-7, command_deg: 3.1, states: 20_480, sequences: 512 } },
      install: !inCpp ? null : {
        folder: `${SOURCE}/src/control`, main: `${SOURCE}/src/main.cpp`, existing: [],
        edits: [
          { line: 22, old: null, new: `#include "control/${file}.h"` }, { line: 43, old: null, new: `ctrl::${name} g_policy;` }, { line: 269, old: "    g_controller.Reset();", new: "    g_policy.Reset();" },
          { line: 632, old: "      g_state.gimbal_cmd = g_controller.Update(ci, dt);", new: "      g_state.gimbal_cmd = g_policy.Update(ci, dt);" },
        ],
      },
      interface: inCpp ? null : { period, inputs: ["time", "quat", "omega", "accel", "altitude", "velocity", "memory"].filter((name) => name !== "velocity" || inputs.some((input) => input.startsWith("velocity"))), initial_memory: [0, 0] },
    },
  };
}

// --- in the rocket ---------------------------------------------------------------------------------------------

/** A policy pushes back a little less evenly than the PID does. */
export function checkOf({ policy }: FirmwareSpec): FirmwareCheck {
  const sides = [["+x", -1, 0], ["-x", 1, 0], ["+y", 0, 1], ["-y", 0, -1]] as const;
  return {
    launch: { time: 0.3, weakest_thrust: 0.5, problem: null },
    answers: sides.map(([toward, x, y], i) => ({ toward, lean_deg: 3, x_deg: 2.5 * x, y_deg: 2.5 * y, turn: -4.2 + (policy ? 0.12 * i : 0) })),
    linkage: null,
    mount: null,
  };
}

/** s that the flight computer takes to notice an event, and s of rest until it believes to have landed. */
const LAG = 0.15;
const REST = 5;

/** A flight with the states that the flight computer goes through. `until`: s after the touchdown for which it is watched. */
export function watched(flight: MockFlight, until = 0): MockFlight {
  const at = (name: string) => flight.events.find((e) => e.name === name);
  const [liftoff, burnout, opened, landing] = ["liftoff", "burnout", "deploy", "landing"].map(at);
  const enters = (detail: string, event: FlightEvent | undefined, lag: number, name = "flight_computer"): FlightEvent[] => (event ? [{ ...event, name, detail, time: event.time + lag }] : []);
  const states = [
    ...enters("ARMED", at("ignition"), 0), ...enters("BOOST", liftoff, LAG), ...enters("COAST", burnout, LAG), ...enters("APOGEE", opened, -0.01), ...enters("DESCENT", opened, 0), ...enters("", opened, 0, "release"),
    ...(until >= REST ? enters("LANDED", landing, REST) : []),
  ];
  const time = Float64Array.from([...flight.time, ...(landing && until > 0 ? [landing.time + until] : [])]);
  const data = Object.fromEntries(Object.entries(flight.data).map(([name, [values, shape]]): [string, MockFlight["data"][string]] => {
    if (time.length === flight.time.length) return [name, [values, shape]];
    const last = values.slice(-(shape[1] ?? 1)); // it stays where it is
    return [name, [Float32Array.from([...values, ...last]), [time.length, ...shape.slice(1)]]];
  }));
  return { ...flight, time, data, events: [...flight.events, ...states].sort((a, b) => a.time - b.time) };
}
