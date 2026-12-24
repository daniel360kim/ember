import { expect, test } from "vitest";
import type { EmberArray } from "../../../api/emb1";
import { Snapshot } from "../../../state/flights";
import { blankState, centreLine, crowdOf, gridPlaces, placesOf, readChannel, stateAt, tallyAt } from "./crowd";

const DT = 0.1;
const STEPS = 11;

/** Rockets that climb at 10 m/s. Each has a start, an ending (0 lost, 1 held) and the number of its last sample. */
function snapshotOf(rockets: { start: number; outcome: number; last: number }[], meta: Record<string, unknown> = {}): Snapshot {
  const n = rockets.length;
  const cells = <T>(make: (k: number, rocket: (typeof rockets)[number]) => T) => Array.from({ length: STEPS * n }, (_, i) => make(Math.floor(i / n), rockets[i % n]!));
  const own = (k: number, last: number) => Math.min(k, last) * DT;
  const lean = (k: number, { outcome, last }: { outcome: number; last: number }) => (outcome === 0 ? own(k, last) : 0); // 1 rad/s about y
  const f4 = (values: number[]): EmberArray => Float32Array.from(values);
  return new Snapshot({
    header: { arrays: {}, ...meta } as never,
    arrays: {
      time: f4(Array.from({ length: STEPS }, (_, k) => k * DT)),
      position: f4(cells((k, r) => [0, 0, 1 + 10 * (r.start + own(k, r.last))]).flat()),
      quaternion: f4(cells((k, r) => [0, Math.sin(lean(k, r) / 2), 0, Math.cos(lean(k, r) / 2)]).flat()),
      gimbal: f4(cells(() => [0.01, 0]).flat()),
      thrust: f4(cells(() => 15)),
      alive: Uint8Array.from(cells((k, r) => (k <= r.last ? 1 : 0))),
      outcome: Uint8Array.from(rockets.map((r) => r.outcome)),
      c_flight_time: f4(cells((k, r) => r.start + own(k, r.last))),
      c_tilt: f4(cells((k, r) => lean(k, r))),
    },
  });
}

const crowd = crowdOf(snapshotOf([{ start: 0.5, outcome: 1, last: 10 }, { start: 0, outcome: 0, last: 5 }, { start: 0, outcome: 1, last: 10 }]));
const at = (n: number, time: number) => stateAt(crowd, n, time, blankState());

test("puts all flights on the clock of the motor", () => {
  expect([...crowd.start]).toEqual([0.5, 0, 0]);
  expect(crowd.duration).toBeCloseTo(1.5);
  expect([...crowd.order]).toEqual([1, 2, 0]);
  expect(at(0, 0.3).phase).toBe("waiting");
  // Whenever a rocket joins, it is as high as those that started on the ground.
  expect(at(0, 0.75).position[2]).toBeCloseTo(at(2, 0.75).position[2], 4);
  expect(at(0, 0.75)).toMatchObject({ phase: "flying", size: 1, thrust: 15 });
  expect(tallyAt(crowd, 0.3)).toEqual({ waiting: 1, flying: 2, lost: 0, held: 0, timeout: 0 });
  expect(tallyAt(crowd, 1.2)).toEqual({ waiting: 0, flying: 1, lost: 1, held: 1, timeout: 0 });
});

test("a lost rocket goes on tumbling, falls back and disappears", () => {
  const [end, later] = [at(1, 0.5), at(1, 0.9)];
  expect(end.phase).toBe("flying");
  expect(later).toMatchObject({ phase: "lost", thrust: 0, size: 1 });
  expect(later.position[2]).toBeCloseTo(6 + 10 * 0.4 - 0.5 * 9.81 * 0.16, 3);
  expect(2 * Math.atan2(later.quaternion[1], later.quaternion[3])).toBeCloseTo(0.9, 3); // still 1 rad/s
  expect(at(1, 1.9).size).toBeLessThan(1);
  expect(at(1, 2.5).size).toBe(0);
  expect(at(1, 9).position[2]).toBeGreaterThan(0); // never below the ground
});

test("one that has made it coasts on upright, or stands where it has landed", () => {
  const coasting = at(2, 1.2);
  expect(coasting).toMatchObject({ phase: "held", thrust: 0, size: 1 });
  expect(coasting.position[2]).toBeCloseTo(11 + 2 - 0.5 * 9.81 * 0.04, 3);
  expect(coasting.quaternion[3]).toBeCloseTo(1);
  const landed = crowdOf(snapshotOf([{ start: 0, outcome: 1, last: 4 }], { task: "landing" }));
  expect(stateAt(landed, 0, 0.9, blankState()).position[2]).toBeCloseTo(5);
});

test("histories have values only while a rocket flies", () => {
  const tilt = crowd.snapshot.channels.tilt!;
  expect(readChannel(crowd, tilt, 1, 0.25)).toBeCloseTo(0.25);
  expect(readChannel(crowd, tilt, 1, 0.6)).toBeNaN();
  expect(readChannel(crowd, tilt, 0, 0.4)).toBeNaN();
});

test("the crowd moves smoothly, also where rockets leave it", () => {
  const centre = centreLine(crowd);
  expect(centre(0.75)[2]).toBeCloseTo(8.5, 0);
  let before = centre(0)[2];
  for (let t = 0.01; t <= crowd.duration; t += 0.01) {
    expect(centre(t)[2] - before).toBeLessThan(0.3);
    before = centre(t)[2];
  }
});

test("places: compact squares, the first one on the origin, in the order of joining", () => {
  const places = gridPlaces(16, 2);
  expect(places[0]).toEqual([0, 0]);
  expect(new Set(places.map(String)).size).toBe(16);
  const [xs, ys] = [places.map((p) => p[0]), places.map((p) => p[1])];
  expect([Math.max(...xs) - Math.min(...xs), Math.max(...ys) - Math.min(...ys)]).toEqual([6, 6]);
  expect(gridPlaces(4, 2).every(([x, y]) => Math.abs(x) <= 2 && Math.abs(y) <= 2)).toBe(true);
  const placed = placesOf(crowd, 2);
  expect([placed[2], placed[3]]).toEqual([0, 0]); // rocket 1 is the first to join
  expect([...placesOf(crowd, null)]).toEqual([0, 0, 0, 0, 0, 0]);
});
