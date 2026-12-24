// @vitest-environment jsdom
import { act } from "react";
import { afterEach, beforeEach, expect, test, vi } from "vitest";
import schemas from "../../../mock/fixtures/schemas.json";
import { analyze, completeVehicle, VEHICLES } from "../../../mock/vehicles";
import { api } from "../../api/client";
import type { MissionSpec } from "../../api/specs";
import type { JsonSchema, RunDetail, RunInfo } from "../../api/types";
import { currentRoute, navigate } from "../../app/router";
import { upsertRun, useRunsStore } from "../../state/runs";
import { useVehicle } from "../../state/vehicle";
import { click, render } from "../../test/render";
import FlyPage from "./index";
import { setMission, usePage, type Setup } from "./page";
import { defaultMission } from "./setup/mission";

const atlas = completeVehicle(VEHICLES.atlas!);
const mission = { ...defaultMission((schemas as unknown as Record<string, JsonSchema>).mission!, atlas, 0.95), name: "First hop" };
const tell = (status: RunInfo["status"]) =>
  act(async () => useRunsStore.setState((s) => ({ runs: upsertRun(s.runs, { id: "hop", created: "2026-01-01", status, kind: "flight", name: "First hop", progress: 0, summary: {} }) })));
const goTo = (where: () => void) =>
  act(async () => {
    where();
    dispatchEvent(new HashChangeEvent("hashchange"));
  });
const setup = (): Setup => usePage.getState().setups.atlas!;

let flown: MissionSpec[];
beforeEach(() => {
  flown = [];
  history.replaceState(null, "", "#/fly");
  vi.stubGlobal("fetch", async () => Response.json({ detail: "not here" }, { status: 501 }));
  vi.stubGlobal("ResizeObserver", class { observe() {} disconnect() {} });
  vi.spyOn(api, "schemas").mockResolvedValue(schemas as never);
  vi.spyOn(api.runs, "get").mockResolvedValue({ config: { vehicle: atlas } } as unknown as RunDetail);
  vi.spyOn(api.runs, "create").mockImplementation(async (_, config) => (flown.push(config as unknown as MissionSpec), { id: "hop" } as RunInfo));
  useRunsStore.setState({ runs: [] });
  useVehicle.setState({ id: "atlas", draft: atlas, analysis: analyze(atlas), errors: [] });
  usePage.setState({ setups: { atlas: { mission, origin: { preset: null, name: "Usual settings", mission } } } });
});
afterEach(() => vi.unstubAllGlobals());

async function pressFly() {
  const page = await render(<FlyPage />);
  await click([...page.container.querySelectorAll("button")].find((b) => b.textContent === "Fly")!);
  await tell("running");
  expect(flown.map((config) => config.name)).toEqual(["First hop"]);
}

test("the setup stays on screen until there is a flight to be seen", async () => {
  await pressFly();
  expect(currentRoute().args).toEqual([]);
  await tell("done");
  await vi.waitFor(() => expect(currentRoute().args).toEqual(["hop"]));
});

test("who goes elsewhere meanwhile is not called back", async () => {
  await pressFly();
  await goTo(() => navigate("design"));
  await tell("done");
  await act(async () => new Promise((resolve) => setTimeout(resolve, 20)));
  expect(currentRoute().page).toBe("design");
});

test("settings can be changed while a flight is computed", async () => {
  await pressFly();
  expect(setup().mission.name).toBe("");
  await act(async () => setMission(setup(), { ...setup().mission, seed: 7 }));
  await tell("done");
  await vi.waitFor(() => expect(currentRoute().args).toEqual(["hop"]));
  expect(setup().mission.seed).toBe(7);
});

test("they can be changed before the server has answered, too", async () => {
  let answer = (_: RunInfo) => {};
  vi.spyOn(api.runs, "create").mockReturnValue(new Promise((resolve) => (answer = resolve)));
  const page = await render(<FlyPage />);
  await click([...page.container.querySelectorAll("button")].find((b) => b.textContent === "Fly")!);
  await act(async () => setMission(setup(), { ...setup().mission, seed: 7 }));
  await act(async () => answer({ id: "hop" } as RunInfo));
  expect(setup().mission).toMatchObject({ name: "", seed: 7 });
});
