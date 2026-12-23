import type { ArrayInfo, Dtype, EmberArray } from "../src/api/emb1";

const DTYPE: Record<string, Dtype> = { Float32Array: "f4", Float64Array: "f8", Int32Array: "i4", Uint32Array: "u4", Uint8Array: "u1" };
const align = (n: number) => Math.ceil(n / 8) * 8;

/** The inverse of src/api/emb1.ts, as the Python server does it. A tuple gives a shape. */
export function encodeEmb1(header: Record<string, unknown>, data: Record<string, EmberArray | [EmberArray, number[]]>): Uint8Array<ArrayBuffer> {
  const arrays: Record<string, ArrayInfo> = {};
  const parts: { offset: number; array: EmberArray }[] = [];
  let size = 0;
  for (const [name, entry] of Object.entries(data)) {
    const [array, shape] = Array.isArray(entry) ? entry : [entry, [entry.length]];
    arrays[name] = { dtype: DTYPE[array.constructor.name]!, shape, offset: size };
    parts.push({ offset: size, array });
    size = align(size + array.byteLength);
  }
  let json = new TextEncoder().encode(JSON.stringify({ ...header, arrays }));
  const padded = new Uint8Array(align(json.length)).fill(0x20);
  padded.set(json);
  json = padded;
  const out = new Uint8Array(8 + json.length + size);
  out.set(new TextEncoder().encode("EMB1"));
  new DataView(out.buffer).setUint32(4, json.length, true);
  out.set(json, 8);
  for (const { offset, array } of parts) out.set(new Uint8Array(array.buffer, array.byteOffset, array.byteLength), 8 + json.length + offset);
  return out;
}
