import { expect, test } from "vitest";
import { encodeEmb1 } from "../../mock/emb1";
import { decodeEmb1 } from "./emb1";

test("header and arrays survive a round trip", () => {
  const blob = encodeEmb1(
    { summary: { apogee: 412.5 }, note: "Höhe – ünicode" },
    {
      time: Float64Array.of(0, 0.02, 0.04),
      flags: Uint8Array.of(1, 0, 1), // leaves an odd length before the next array
      position: [Float32Array.of(0, 0, 0, 1, 2, 3), [2, 3]],
      faces: [Int32Array.of(0, 1, 2), [1, 3]],
    },
  );
  const { header, arrays } = decodeEmb1<{ summary: { apogee: number }; note: string }>(blob.buffer);
  expect(header.summary.apogee).toBe(412.5);
  expect(header.note).toBe("Höhe – ünicode");
  expect(header.arrays.position!.shape).toEqual([2, 3]);
  expect(arrays.time).toEqual(Float64Array.of(0, 0.02, 0.04));
  expect(arrays.flags).toEqual(Uint8Array.of(1, 0, 1));
  expect(Array.from(arrays.position!)).toEqual([0, 0, 0, 1, 2, 3]);
  expect(arrays.faces).toBeInstanceOf(Int32Array);
});

test("arrays are aligned views into the response", () => {
  const blob = encodeEmb1({}, { a: Uint8Array.of(1), b: Float64Array.of(2) });
  const { arrays } = decodeEmb1(blob.buffer);
  expect(arrays.b!.buffer).toBe(blob.buffer);
  expect(arrays.b!.byteOffset % 8).toBe(0);
});

test("an empty array and an empty container decode", () => {
  expect(decodeEmb1(encodeEmb1({}, { none: [new Float32Array(0), [0, 3]] }).buffer).arrays.none).toHaveLength(0);
  expect(decodeEmb1(encodeEmb1({ a: 1 }, {}).buffer).arrays).toEqual({});
});

test("other files and cut-off responses are refused", () => {
  expect(() => decodeEmb1(new TextEncoder().encode("<!doctype html>").buffer)).toThrow("not an EMB1");
  const blob = encodeEmb1({}, { a: Float64Array.of(1, 2, 3) });
  expect(() => decodeEmb1(blob.buffer.slice(0, blob.length - 8))).toThrow("truncated in array a");
  expect(() => decodeEmb1(blob.buffer.slice(0, 12))).toThrow("truncated");
});
