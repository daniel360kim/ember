import { expect, test } from "vitest";
import type { Container } from "../../api/emb1";
import { planeVelocity, pointOf, quantitiesIn, sampleField, scalarField, sliceSets, spread, toFlow, type FlowSlice } from "./flow";

const slice = (rest: Partial<FlowSlice> = {}): FlowSlice => ({ name: "plane", origin: [0, 0, 0], du: [0, 0, 0.1], dv: [0.1, 0, 0], columns: 2, rows: 1, fields: {}, ...rest });
const field = (data: number[], size = 1) => ({ data: Float32Array.from(data), size });

test("a message becomes a solution with shaped slices", () => {
  const header = {
    source: "panel", mach: 0.3, alpha: 0.07, phi: 0, ca: null, cn: 0.2, cm: 1, reynolds: null, ca_parts: {}, info: { panels: 9 }, history: ["residual"],
    slices: [{ name: "crossflow plane", origin: [0, 0, 1], du: [0, 0, 1], dv: [1, 0, 0], fields: ["velocity", "cp"] }],
    arrays: { s0_velocity: { dtype: "f4", shape: [2, 3, 3], offset: 0 }, s0_cp: { dtype: "f4", shape: [2, 3], offset: 0 } },
  } as unknown as Container<never>["header"];
  const flow = toFlow({ header, arrays: { s0_velocity: new Float32Array(18), s0_cp: new Float32Array(6), h_residual: Float32Array.of(1, 0.5) } } as Parameters<typeof toFlow>[0]);
  expect(flow.surface).toBeNull();
  expect(flow.slices[0]).toMatchObject({ rows: 2, columns: 3, fields: { velocity: { size: 3 }, cp: { size: 1 } } });
  expect(flow.history.residual).toHaveLength(2);
});

test("parallel slices form one set, in order, whichever way their normals point", () => {
  const cut = (z: number, dv: FlowSlice["dv"]) => slice({ name: `at ${z}`, origin: [-1, -1, z], du: [0.1, 0, 0], dv });
  const sets = sliceSets([cut(0.5, [0, 0.1, 0]), slice(), cut(0.1, [0, -0.1, 0]), cut(0.3, [0, 0.1, 0])]);
  expect(sets.map((s) => [s.across, s.slices.length])).toEqual([[false, 1], [true, 3]]);
  expect(sets[1]!.positions).toEqual([0.1, 0.3, 0.5]);
  expect(sets[1]!.slices.map((s) => s.name)).toEqual(["at 0.1", "at 0.3", "at 0.5"]);
});

test("speed comes from the velocity, vorticity keeps its sense", () => {
  const s = slice({ fields: { velocity: field([0, 3, 4, 0, 0, 1], 3), vorticity: field([0, 2, 0, 0, -1, 0], 3) } });
  expect(quantitiesIn([s])).toEqual(["speed", "vorticity"]);
  expect(Array.from(scalarField(s, "speed")!)).toEqual([5, 1]);
  expect(Array.from(scalarField(s, "vorticity")!)).toEqual([2, -1]); // du x dv points to +y
  expect(scalarField(s, "mach")).toBeNull();
});

test("velocity in the plane counts in columns and rows", () => {
  const v = planeVelocity(slice({ fields: { velocity: field([0.2, 9, 0.5, 0, 0, 0], 3) } }))!;
  expect(v[0]).toBeCloseTo(5); // 0.5 along z, columns 0.1 apart
  expect(v[1]).toBeCloseTo(2);
  expect(planeVelocity(slice())).toBeNull();
  expect(pointOf(slice(), 2, 3)).toEqual([expect.closeTo(0.3), 0, expect.closeTo(0.2)]);
});

test("values between points, and none next to the body", () => {
  const data = [0, 1, 2, 10, 11, NaN];
  expect(sampleField(data, 3, 2, 0.5, 0.5)).toBeCloseTo(5.5);
  expect(sampleField(data, 3, 2, 2, 0)).toBeNull(); // a corner without a value counts even when it has no weight
  expect(sampleField(data, 3, 2, 1.5, 0.5)).toBeNull();
  expect(sampleField(data, 3, 2, -0.1, 0)).toBeNull();
});

test("gaps are filled from the rim inwards", () => {
  const row = Float32Array.of(1, NaN, NaN, NaN, 5);
  expect(Array.from(spread(row, 5, 1, 1))).toEqual([1, 1, NaN, 5, 5]);
  expect(Array.from(spread(row, 5, 1, 2))).toEqual([1, 1, 3, 5, 5]);
  expect(Number.isNaN(row[1]!)).toBe(true);
});
