// @vitest-environment jsdom
import { act, useState } from "react";
import { afterEach, beforeEach, expect, test, vi } from "vitest";
import schemas from "../../../../mock/fixtures/schemas.json";
import { ApiError, api } from "../../../api/client";
import type { Container } from "../../../api/emb1";
import type { MissionSpec, VehicleSpec } from "../../../api/specs";
import type { FlightHeader, JsonSchema } from "../../../api/types";
import type { Flight } from "../../../state/flights";
import { useVehicle } from "../../../state/vehicle";
import { render } from "../../../test/render";
import { defaultMission, type Mission } from "./mission";
import { PreviewLine } from "./PreviewLine";
import { usePreview } from "./preview";

const schema = (schemas as unknown as Record<string, JsonSchema>).mission!;
const vehicle = { name: "Atlas", stages: [{ body: [], parts: [], motors: [{ name: "main", gimbal: { limit_deg: 5 } }] }] } as unknown as VehicleSpec;
const usual = defaultMission(schema, vehicle, 0.95);

/** ms that the server takes for a flight, whose apogee is so many metres per m/s of wind. */
let duration = 40;
let lift = 100;
const flights: { wind: number; taken_back: boolean }[] = [];

function fly(mission: MissionSpec, signal?: AbortSignal): Promise<Container<FlightHeader>> {
  const wind = mission.environment.wind.speed;
  const flight = { wind, taken_back: false };
  flights.push(flight);
  const header = { events: ["deploy", "landing"].map((name) => ({ name, time: 9, altitude: 0, speed: 5, detail: "" })), summary: { apogee: lift * wind, max_tilt: Math.PI / 60 }, parameters: {}, warnings: [], channels: [], arrays: {} };
  return new Promise((resolve, reject) => {
    signal?.addEventListener("abort", () => {
      flight.taken_back = true;
      reject(new DOMException("", "AbortError"));
    });
    setTimeout(() => (wind > 50 ? reject(new ApiError("not valid", 422, [{ path: "environment.wind.speed", message: "blows it away" }])) : resolve({ header, arrays: { time: new Float64Array([0, 9]) } } as unknown as Container<FlightHeader>)), duration);
  });
}

let change: (next: Partial<Mission>) => void;
const blow = (speed: number) => act(async () => change({ environment: { ...usual.environment, wind: { ...usual.environment.wind, speed } } }));
/** In small steps, because React draws only after each of them. */
async function wait(ms: number) {
  for (let t = 0; t < ms; t += 10) await act(async () => void (await vi.advanceTimersByTimeAsync(10)));
}

let seed = 0;
/** The flight that is drawn next to the rocket. */
let path: Flight | null;
function Page({ ready = true }: { ready?: boolean }) {
  const [mission, setMission] = useState({ ...usual, seed }); // answers are kept, and no test should find those of another
  change = (next) => setMission((m) => ({ ...m, ...next }));
  const preview = usePreview(mission, vehicle, ready);
  path = preview.flight;
  return <PreviewLine preview={preview} mission={mission} />;
}

beforeEach(() => {
  vi.useFakeTimers();
  duration = 40;
  lift = 100;
  flights.length = 0;
  seed++;
  vi.spyOn(api, "preview").mockImplementation(fly);
});
afterEach(() => vi.useRealTimers());

test("the line says what the settings lead to, and stays while the next flight is computed", async () => {
  const { text, get } = await render(<Page />);
  expect(text()).toContain("Apogee—");
  await wait(200);
  expect(text()).toMatch(/Landed.*Apogee250m.*Off rod—.*Max tilt3°/);
  await blow(4);
  await wait(120);
  expect(text()).toContain("Apogee250m");
  expect(get("section").getAttribute("aria-busy")).toBe("true");
  await wait(100);
  expect(text()).toContain("Apogee400m");
  expect(get("section").getAttribute("aria-busy")).toBe("false");
});

test("only what matters to the nominal flight is flown", async () => {
  await render(<Page />);
  await wait(200);
  flights.length = 0;
  await act(async () => change({ name: "Another name", flights: 200, dispersions: { enabled: true, parameters: {} } }));
  await wait(500);
  expect(flights).toEqual([]);
});

test("settings that change all the time are flown now and then, and the last ones always", async () => {
  await render(<Page />);
  await wait(200);
  flights.length = 0;
  for (let i = 1; i <= 50; i++) {
    await blow(i / 100 + 10);
    await wait(16);
  }
  await wait(300);
  expect(flights.length).toBeGreaterThan(3);
  expect(flights.length).toBeLessThanOrEqual(11); // in a second
  expect(flights.at(-1)).toEqual({ wind: 10.5, taken_back: false });
});

test("a long flight is given up when its settings have changed", async () => {
  duration = 2000;
  const { text } = await render(<Page />);
  await wait(500);
  expect(text()).not.toContain("Computing");
  await wait(600);
  expect(text()).toContain("Computing");
  await blow(6);
  await wait(400);
  await blow(7);
  await wait(3000);
  expect(flights.map((f) => f.wind)).toEqual([2.5, 6, 7]);
  expect(flights.map((f) => f.taken_back)).toEqual([true, true, false]);
  expect(text()).toContain("Apogee700m");
});

test("why there is no preview is said in its place", async () => {
  const { text } = await render(<Page />);
  await wait(200);
  expect(path?.summary.apogee).toBe(250);
  await blow(60);
  await wait(300);
  expect(text()).toContain("Environment wind speed: blows it away");
  expect(text()).not.toContain("Apogee");
  expect(path).toBe(null);
  await blow(3);
  await wait(300);
  expect(text()).toContain("Apogee300m");
  flights.length = 0;
  await act(async () => change({ controller: { type: "mppi" } as Mission["controller"] }));
  await wait(500);
  expect(text()).toContain("MPPI takes too long");
  expect(flights).toEqual([]);
});

test("a file that was edited in another window makes another flight, and so does one that has changed while another page was open", async () => {
  const { text, rerender } = await render(<Page />);
  await wait(200);
  lift = 110; // new firmware, a better policy, another motor of the same name
  await act(async () => window.dispatchEvent(new Event("focus")));
  expect(text()).toContain("Apogee250m");
  await wait(100);
  expect(text()).toContain("Apogee275m");
  await rerender(null);
  lift = 120;
  await rerender(<Page />);
  expect(text()).toContain("Apogee275m");
  await wait(100);
  expect(text()).toContain("Apogee300m");
  expect(flights.length).toBe(3);
});

test("a vehicle keeps its preview when it is saved", async () => {
  useVehicle.setState({ id: null });
  const { text } = await render(<Page />);
  await wait(200);
  await act(async () => useVehicle.setState({ id: "atlas" }));
  await wait(200);
  expect(text()).toContain("Apogee250m");
  expect(flights.length).toBe(1);
});

test("a vehicle never gets the numbers of the one that was open before", async () => {
  useVehicle.setState({ id: "atlas" });
  duration = 200;
  const { text } = await render(<Page />);
  await blow(4);
  await wait(190); // the first flight is still under way, and the second one waits for it
  await act(async () => (useVehicle.setState({ id: "sparrow" }), change({ seed: 1000 + seed })));
  duration = 60;
  await wait(90);
  duration = 2000;
  for (let t = 0; t < 1500; t += 50) {
    await wait(50);
    expect(text()).toContain("Apogee—");
  }
  await wait(1000);
  expect(text()).toContain("Apogee400m");
});

test("nothing is flown while the settings have a mistake", async () => {
  await render(<Page ready={false} />);
  await wait(500);
  expect(flights).toEqual([]);
});
