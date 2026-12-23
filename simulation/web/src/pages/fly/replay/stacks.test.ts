import { expect, test } from "vitest";
import type { VehicleSpec } from "../../../api/specs";
import type { FlightEvent, MeshComponent } from "../../../api/types";
import { flightOf } from "../../../test/flight";
import { extentOf, sideOf, windOnTheWay } from "./path";
import { canopiesOf, stacksOf } from "./stacks";

/** Upper stage from 1 to 2 m above a booster of 1 m. */
const vehicle = {
  stages: [
    { name: "upper", body: [{ name: "tube" }], parts: [{ type: "parachute", name: "chute", diameter: 1, line_length: 0.5, fill_constant: 8 }], motors: [{ name: "motor", positions: [[0, 0]], gimbal: { pivot: 0.1 } }] },
    { name: "booster", body: [{ name: "can" }], parts: [], motors: [{ name: "kick", positions: [[0, 0]], gimbal: null }] },
  ],
} as unknown as VehicleSpec;
const stations: Record<string, [number, number]> = { tube: [1, 2], can: [0, 1], chute: [1.7, 1.8], motor: [0.95, 1.2], kick: [0, 0.3] };
const mesh = {
  components: Object.entries(stations).map(([name, [aft, fore]]) => ({ ...({ name, type: "x", internal: false, color: "", opacity: 1 } satisfies MeshComponent), vertices: Float32Array.from([0, 0, aft, 0, 0, fore]), faces: new Uint32Array() })),
};
const event = (name: string, time: number, detail = "", speed = 0): FlightEvent => ({ name, time, detail, speed, altitude: 0 });

test("after a separation the upper stage flies on in body axes of its own", () => {
  const [whole, upper] = stacksOf(mesh, vehicle, stations, [event("separation", 2, "booster")]);
  expect(whole).toMatchObject({ mesh, from: 0, to: 2 });
  expect(upper!.mesh.components.map((c) => c.name)).toEqual(["tube", "chute", "motor"]);
  expect(Array.from(upper!.mesh.components[0]!.vertices)).toEqual([0, 0, 0, 0, 0, 1]);
  expect(upper!.motors.map((m) => m.name)).toEqual(["motor"]);
  expect(upper!.motors[0]!.pivot).toBeCloseTo(0.1);
  expect(stacksOf(mesh, vehicle, stations, [])).toHaveLength(1);
});

test("canopies open where they are attached, and fill sooner when fast", () => {
  const events = [event("separation", 2, "booster"), event("deploy", 5, "chute", 20)];
  const [canopy] = canopiesOf(vehicle, stations, events, stacksOf(mesh, vehicle, stations, events));
  expect(canopy).toMatchObject({ kind: "parachute", opens: 5, length: 1 });
  expect(canopy!.station).toBeCloseTo(0.8);
  expect(canopy!.full - 5).toBeCloseTo(0.365, 2);
  const slow = [event("deploy", 5, "chute", 1)];
  expect(canopiesOf(vehicle, stations, slow, stacksOf(mesh, vehicle, stations, slow))[0]!.full - 5).toBeGreaterThan(1);
});

test("wind on the way up is that of the height, whatever a gust did", () => {
  const time = Array.from({ length: 101 }, (_, i) => i);
  const flight = flightOf({
    time,
    channels: { position: time.map((t) => [t, 0, t <= 60 ? t : 120 - t]), wind: time.map((t) => [(t <= 60 ? t : 120 - t) / 10 + (t % 2 ? 1 : -1), 0, 0]) },
  });
  const samples = windOnTheWay(flight, 60, 3);
  expect(samples.map((s) => Math.round(s.wind[0]))).toEqual([1, 3, 5]);
  expect(samples[1]!.at).toEqual([30, 0, 30]);
  expect(extentOf(flight)).toEqual({ min: [0, 0, 0], max: [100, 0, 60] });
  expect(sideOf(flight)).toBeCloseTo(180); // it drifts east, so it is watched from the south
});
