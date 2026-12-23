/**
 * EMB1, the binary container of meshes, flights, snapshots and flow fields: a JSON header
 * that describes raw little-endian arrays (docs/studio-api.md).
 */

export type EmberArray = Float32Array<ArrayBuffer> | Float64Array<ArrayBuffer> | Int32Array<ArrayBuffer> | Uint32Array<ArrayBuffer> | Uint8Array<ArrayBuffer>;

export type Dtype = "f4" | "f8" | "i4" | "u4" | "u1";

export interface ArrayInfo {
  dtype: Dtype;
  shape: number[];
  offset: number;
}

export interface Container<Header = Record<string, unknown>> {
  header: Header & { arrays: Record<string, ArrayInfo> };
  arrays: Record<string, EmberArray>;
}

const TYPES = { f4: Float32Array, f8: Float64Array, i4: Int32Array, u4: Uint32Array, u1: Uint8Array } as const;

/** Arrays are views into `buffer`, not copies. */
export function decodeEmb1<Header = Record<string, unknown>>(buffer: ArrayBuffer): Container<Header> {
  if (buffer.byteLength < 8 || new TextDecoder("latin1").decode(new Uint8Array(buffer, 0, 4)) !== "EMB1") {
    throw new Error("not an EMB1 container");
  }
  const start = 8 + new DataView(buffer).getUint32(4, true);
  if (start > buffer.byteLength) throw new Error("EMB1 container is truncated");
  const header = JSON.parse(new TextDecoder().decode(new Uint8Array(buffer, 8, start - 8))) as Container<Header>["header"];
  const arrays: Record<string, EmberArray> = {};
  for (const [name, { dtype, shape, offset }] of Object.entries(header.arrays)) {
    const Type = TYPES[dtype];
    if (!Type) throw new Error(`array ${name} has unknown type ${dtype}`);
    const length = shape.reduce((n, d) => n * d, 1);
    if (start + offset + length * Type.BYTES_PER_ELEMENT > buffer.byteLength) throw new Error(`EMB1 container is truncated in array ${name}`);
    arrays[name] = new Type(buffer, start + offset, length);
  }
  return { header, arrays };
}
