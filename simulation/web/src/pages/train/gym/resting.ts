import { Snapshot } from "../../../state/flights";
import { crowdOf, type Crowd } from "./crowd";

/** Rockets that stand on their pads and wait for a policy. `cg`: height of their centre of mass, m. */
export function restingCrowd(count: number, cg: number): Crowd {
  const samples = 2 * count;
  const fill = (row: readonly number[]) => Float32Array.from({ length: samples * row.length }, (_, i) => row[i % row.length]!);
  return crowdOf(
    new Snapshot({
      header: { arrays: {} } as never,
      arrays: {
        time: Float32Array.of(0, 1), position: fill([0, 0, cg]), quaternion: fill([0, 0, 0, 1]), gimbal: fill([0, 0]), thrust: fill([0]), alive: new Uint8Array(samples).fill(1), outcome: new Uint8Array(count).fill(1),
      },
    }),
  );
}
