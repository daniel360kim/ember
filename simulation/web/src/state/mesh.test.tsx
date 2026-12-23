// @vitest-environment jsdom
import { act } from "react";
import { beforeEach, expect, test, vi } from "vitest";
import { ApiError, api } from "../api/client";
import type { VehicleSpec } from "../api/specs";
import { render } from "../test/render";
import { useVehicle, useVehicleMesh, vehicle } from "./vehicle";

/** A vehicle whose only component is named after it. */
const spec = (name: string) => ({ name, stages: [{ name, body: [], parts: [], motors: [] }] }) as unknown as VehicleSpec;
const rename = (name: string) => act(async () => vehicle.edit(spec(name)));
const wait = (ms: number) => act(async () => void (await vi.advanceTimersByTimeAsync(ms)));
/** Until the shape has been asked for, and then until it is there. */
const drawn = async (pause = 1) => {
  await wait(pause);
  await wait(60);
};

function Shape() {
  const { mesh, loading } = useVehicleMesh();
  return <p>{`${mesh?.components[0]?.name ?? "nothing"}${loading ? ", loading" : ""}`}</p>;
}

beforeEach(() => {
  vi.useFakeTimers();
  vehicle.close();
  vi.spyOn(api.vehicles, "analyze").mockRejectedValue(new Error("not needed here"));
  vi.spyOn(api.vehicles, "get").mockImplementation((id) => Promise.resolve({ id, spec: spec(id) }));
  vi.spyOn(api.vehicles, "create").mockImplementation((s) => Promise.resolve({ id: "saved", spec: s }));
  vi.spyOn(api.vehicles, "list").mockResolvedValue([]);
  vi.spyOn(api.vehicles, "mesh").mockImplementation(({ stages: [stage] }) => {
    if (stage!.name === "invalid") return Promise.reject(new ApiError("invalid", 422, [{ path: "stages.0", message: "no" }]));
    const header = { components: [{ name: stage!.name, type: "body_tube", internal: false, color: "#ffffff", opacity: 1 }], arrays: {} };
    return new Promise((resolve) => setTimeout(() => resolve({ header, arrays: {} }), 50));
  });
});

test("the shape follows edits and survives an invalid one", async () => {
  const { get } = await render(<Shape />);
  const shown = () => get("p").textContent;
  await act(async () => void (await vehicle.open("atlas")));
  await drawn();
  expect(shown()).toBe("atlas");
  await rename("longer");
  expect(shown()).toBe("atlas, loading");
  await drawn(200);
  expect(shown()).toBe("longer");
  await rename("invalid");
  await drawn(200);
  expect(shown()).toBe("longer");
});

test("another vehicle is drawn without delay and never with the shape of the one before", async () => {
  const { get } = await render(<Shape />);
  await act(async () => void (await vehicle.open("atlas")));
  await drawn();
  await act(async () => void (await vehicle.open("calisto")));
  expect(get("p").textContent).toBe("nothing, loading");
  await drawn();
  expect(get("p").textContent).toBe("calisto");
});

test("saving a new vehicle for the first time keeps its shape", async () => {
  const { get } = await render(<Shape />);
  await act(async () => vehicle.start(spec("import")));
  await drawn();
  await act(async () => void (await vehicle.save()));
  expect(useVehicle.getState().id).toBe("saved");
  expect(get("p").textContent).toBe("import");
  await rename("invalid");
  await drawn(200);
  expect(get("p").textContent).toBe("import");
});
