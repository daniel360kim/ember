// @vitest-environment jsdom
import { act } from "react";
import { beforeEach, expect, test, vi } from "vitest";
import { completeVehicle } from "../../../mock/vehicles";
import { useVehicle, vehicle } from "../../state/vehicle";
import { render } from "../../test/render";
import { remove, rename, reorder } from "./edits";
import { useApply, useSelection } from "./selection";

const spec = completeVehicle({
  name: "rocket",
  stages: [{ name: "s", body: ["nose", "front", "rear"].map((name) => ({ type: "body_tube", name, length: 0.2, diameter: 0.05 })), parts: [{ type: "mass", name: "battery", mass: 0.1 }] }],
});

let select: (path: string) => void;
let apply: ReturnType<typeof useApply>;
function Probe() {
  const [path, set] = useSelection();
  select = set;
  apply = useApply(set);
  return <p>{path}</p>;
}

beforeEach(() => {
  vi.stubGlobal("fetch", () => new Promise(() => {})); // no analysis
  location.hash = "#/design";
  useVehicle.setState({ id: "a", draft: spec, saved: spec, past: [], future: [] });
});

test("the selection survives undo and redo of what was done to it", async () => {
  const { text } = await render(<Probe />);
  await act(async () => select("stages.0.body.2"));
  await act(async () => apply(reorder(spec, "stages.0.body.2", 0)));
  expect(text()).toBe("stages.0.body.0");
  await act(async () => vehicle.undo());
  expect(text()).toBe("stages.0.body.2");
  await act(async () => vehicle.edit(rename(spec, "stages.0.body.2", "tail")));
  expect(text()).toBe("stages.0.body.2");
  await act(async () => apply(remove(useVehicle.getState().draft!, "stages.0.body.2")));
  expect(text()).toBe("stages.0.body.1");
});

test("a link selects a component, another vehicle none", async () => {
  location.hash = "#/design?part=stages.0.parts.0";
  const { text } = await render(<Probe />);
  expect(text()).toBe("stages.0.parts.0");
  await act(async () => {
    location.hash = "#/design?part=stages.0.body.1";
    dispatchEvent(new Event("hashchange"));
  });
  expect(text()).toBe("stages.0.body.1");
  await act(async () => useVehicle.setState({ id: "b", draft: { ...spec, name: "other" } }));
  expect(text()).toBe("");
  expect(location.hash).toBe("#/design");
});
