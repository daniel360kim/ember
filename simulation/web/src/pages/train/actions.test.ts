// @vitest-environment jsdom
import { beforeEach, expect, test, vi } from "vitest";
import { api } from "../../api/client";
import type { RunInfo } from "../../api/types";
import { between, fixed } from "../../domain/parameters";
import type { Training } from "../../domain/training";
import { flyPolicy } from "./actions";

const run = { id: "20260101-hold", name: "hold" } as RunInfo;
let sent: Record<string, unknown>[];

beforeEach(() => {
  sent = [];
  vi.spyOn(api, "meta").mockResolvedValue({ runs: "/runs" } as never);
  vi.spyOn(api.runs, "create").mockImplementation(async (kind, config) => (sent.push({ kind, ...config }), { id: "new", kind } as never));
});

test("one flight of a policy is flown by the rocket that it was trained on, with all that is corrected about it", async () => {
  const randomization = { enabled: true, parameters: { thrust_scale: fixed(0.95), ca_scale: between(0.9, 1.1) } };
  const training = { vehicle: { name: "Atlas" }, environment: {}, randomization } as unknown as Training;
  await flyPolicy(run, training, "best.pt", 1);
  await flyPolicy(run, training, "best.pt", 200);
  expect(sent.map(({ kind, flights, dispersions }) => [kind, flights, dispersions])).toEqual([["flight", 1, randomization], ["flight", 200, randomization]]);
});
