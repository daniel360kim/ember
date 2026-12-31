import { afterEach, expect, test, vi } from "vitest";
import { encodeEmb1 } from "@studio/../mock/emb1";
import { ApiError, api, detailOf, NOT_RUNNING } from "./client";

function answer(body: BodyInit | null, init?: ResponseInit) {
  const fetched = vi.fn(async (_url: string, _init?: RequestInit) => new Response(body, init));
  vi.stubGlobal("fetch", fetched);
  return fetched;
}

afterEach(() => vi.unstubAllGlobals());

test("the message of an error is what the server says", async () => {
  expect(detailOf({ detail: "COM5 is in use" }, 409)).toBe("COM5 is in use");
  expect(detailOf({ detail: [{ msg: "port is missing" }, { msg: "baud is not a number" }] }, 422)).toBe("port is missing; baud is not a number");
  expect(detailOf(null, 502)).toBe("The ground station answered with error 502");

  answer(JSON.stringify({ detail: "COM5 is in use by another program" }), { status: 409 });
  const error = await api.connect({ source: "serial", port: "COM5" }).catch((e: unknown) => e);
  expect(error).toBeInstanceOf(ApiError);
  expect(error).toMatchObject({ message: "COM5 is in use by another program", status: 409 });
});

test("a program that does not answer has a sentence of its own", async () => {
  vi.stubGlobal("fetch", async () => Promise.reject(new TypeError("Failed to fetch")));
  await expect(api.ports()).rejects.toThrow(NOT_RUNNING);
});

test("requests go where types.ts says", async () => {
  const fetched = answer("{}");
  await api.command("servo_hold", { servo: "x", angle: 93.4 });
  await api.gains.save("windy day", { x: { kp: 1, ki: 0, kd: 0 }, y: { kp: 1, ki: 0, kd: 0 } });
  await api.checklist.tick("a", true);
  await api.flights.remove("20260114-101500");
  expect(fetched.mock.calls.map(([url, init]) => `${init!.method} ${url}`)).toEqual([
    "POST /api/command", "PUT /api/gains/windy%20day", "POST /api/checklist/a", "DELETE /api/flights/20260114-101500",
  ]);
  expect(JSON.parse(fetched.mock.calls[0]![1]!.body as string)).toEqual({ name: "servo_hold", args: { servo: "x", angle: 93.4 } });
});

test("a flight arrives as columns", async () => {
  const fetched = answer(encodeEmb1({ info: { id: "a" }, columns: ["t", "altitude"] }, { t: Float64Array.of(0, 1), altitude: Float32Array.of(0, 12) }));
  const flight = await api.flights.data("a", 500);
  expect(fetched.mock.calls[0]![0]).toBe("/api/flights/a/data?n=500");
  expect(flight.header.info.id).toBe("a");
  expect([...flight.arrays.altitude!]).toEqual([0, 12]);
});
