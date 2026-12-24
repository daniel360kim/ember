import { useLayoutEffect, useMemo, useRef, useState, type ReactNode } from "react";
import type { Playback } from "../../../playback";
import { LaunchSite, RocketModel, SceneLabel, useSceneFrame, useSceneObject, Viewer, type Framing, type RocketPose, type Vec3 } from "../../../scene";
import styles from "../train.module.css";
import { blankState, centreLine, placesOf, stateAt, type Crowd } from "./crowd";
import { simplified } from "./crowdGeometry";
import { CrowdObject, padsAt, Paths } from "./CrowdObject";
import { finenessFor, useThrift } from "./pace";
import { paintByState, paintByValue, type Paint, type QuantityInfo } from "./paint";
import { Picker } from "./Picker";
import type { Shape } from "./shape";
import { Approach, Travel } from "./Travel";

/** Every rocket on a pad of its own, or all on the same one. */
export type Layout = "grid" | "pad";
/** Travelling with the crowd, or looking at the whole way from where it began. */
export type Watch = "along" | "whole";

interface GymSceneProps {
  crowd: Crowd;
  shape: Shape;
  playback: Playback;
  layout: Layout;
  watch: Watch;
  /** What the colours say; null for what has become of the rockets. */
  quantity: QuantityInfo | null;
  /** The rocket that is followed. */
  selected: number | null;
  onSelect: (rocket: number | null) => void;
  label: string;
  tools: ReactNode;
  /** Laid over the picture. */
  children: ReactNode;
}

/** Distance between two pads over the length of the rocket. */
const SPACING = 1.3;

/** The flights of one evaluation, all at once. */
export function GymScene({ crowd, shape, playback, layout, watch, quantity, selected, onSelect, label, tools, children }: GymSceneProps) {
  const spacing = Math.max(SPACING * shape.length, 6 * shape.diameter);
  // The same rockets fly in every evaluation, so they keep their places while the crowd changes.
  const roster = `${crowd.count} ${crowd.start.join()}`;
  const places = useMemo(() => placesOf(crowd, layout === "grid" ? spacing : null), [roster, layout, spacing]);
  const middle = useMemo(() => middleOf(places), [places]);
  const centre = useMemo(() => centreLine(crowd), [crowd]);
  const extent = useMemo(() => extentOf(crowd, places), [crowd, places]);
  const paint = useMemo(() => (quantity ? paintByValue(quantity.scale, quantity.valueOf) : paintByState()), [quantity]);

  const state = useRef(blankState()).current;
  const placeOf = (n: number): Vec3 | null => {
    const { size, position: [x, y, z] } = stateAt(crowd, n, playback.time, state);
    return size > 0 ? [x + places[2 * n]!, y + places[2 * n + 1]!, z] : null;
  };
  /** Its tail and its nose. */
  const endsOf = (n: number): [Vec3, Vec3] | null => {
    const at = placeOf(n);
    if (!at) return null;
    const [qx, qy, qz, qw] = state.quaternion;
    const axis: Vec3 = [2 * (qx * qz + qy * qw), 2 * (qy * qz - qx * qw), 1 - 2 * (qx * qx + qy * qy)];
    const cg = shape.build.cg(playback.time);
    return [at.map((v, i) => v - cg * axis[i]!) as Vec3, at.map((v, i) => v + (shape.length - cg) * axis[i]!) as Vec3];
  };
  const crowdAt = (): Vec3 => {
    const [x, y, z] = centre(playback.time);
    return [x + middle[0], y + middle[1], z];
  };
  /** Where a lost rocket was seen last, while it is not in the picture any more. */
  const seen = useRef<Vec3 | null>(null);
  const target = (): Vec3 => {
    if (selected === null) return crowdAt();
    seen.current = placeOf(selected) ?? seen.current;
    return seen.current ?? crowdAt();
  };
  const [approach] = useState(() => new Approach());
  const following = watch === "along" || selected !== null;
  const framing = framingOf(watch, { crowdAt, places, extent, reach: (layout === "pad" ? 2.6 : 1.6) * shape.length, length: shape.length, key: `${layout} ${watch} ${crowd.count}` });
  const reach = (framing.max[0] - framing.min[0]) / 2;
  return (
    <Viewer label={label} framing={framing} playback={playback} camera={following ? "follow" : "orbit"} subject={() => approach.shifted(target())} tools={tools} imageName="gym">
      <LaunchSite compass={layout === "pad" && following} figure={layout === "pad" || reach < 8} />
      <CrowdModel crowd={crowd} shape={shape} places={places} playback={playback} paint={paint} hidden={selected} scene={`${layout} ${crowd.count}`} />
      {layout === "grid" && <Pads places={places} />}
      <PathLines crowd={crowd} places={places} playback={playback} opacity={layout === "pad" ? 0.5 : 0.28} />
      {selected !== null && <Chosen n={selected} crowd={crowd} shape={shape} playback={playback} placeOf={placeOf} endsOf={endsOf} />}
      <Travel approach={approach} target={target} selected={selected} distance={8 * shape.length} />
      <Picker crowd={crowd} playback={playback} endsOf={endsOf} selected={selected} onSelect={onSelect} />
      {children}
    </Viewer>
  );
}

function middleOf(places: Float32Array): [number, number] {
  let [x, y] = [0, 0];
  for (let i = 0; i < places.length; i += 2) [x, y] = [x + places[i]!, y + places[i + 1]!];
  return [(2 * x) / places.length, (2 * y) / places.length];
}

/** Box around all recorded paths. */
function extentOf({ snapshot, count, last }: Crowd, places: Float32Array): { min: Vec3; max: Vec3 } {
  const [min, max]: [Vec3, Vec3] = [[0, 0, 0], [0, 0, 0]];
  for (let n = 0; n < count; n++) {
    for (let k = 0; k <= last[n]!; k += 8) {
      for (let i = 0; i < 3; i++) {
        const v = snapshot.position[3 * (k * count + n) + i]! + (i < 2 ? places[2 * n + i]! : 0);
        min[i] = Math.min(min[i]!, v);
        max[i] = Math.max(max[i]!, v);
      }
    }
  }
  return { min, max };
}

interface Surroundings {
  crowdAt: () => Vec3;
  places: Float32Array;
  extent: { min: Vec3; max: Vec3 };
  /** Least half width of the picture, m. */
  reach: number;
  length: number;
  key: string;
}

/** What the camera shows at first, and after "Fit to view". */
function framingOf(watch: Watch, { crowdAt, places, extent, reach, length, key }: Surroundings): Framing {
  if (watch === "whole") return { ...extent, max: [extent.max[0], extent.max[1], 1.12 * extent.max[2]], from: { azimuthDeg: 160, elevationDeg: 5 }, key };
  const half = Math.max(reach, places.reduce((most, v) => Math.max(most, Math.abs(v)), 0) + 0.4 * length);
  /** The corners of the grid may stick out of the picture, or the rest would be small. */
  const corner = (share: number): Vec3 => {
    const [x, y, z] = crowdAt();
    return [x + share * half, y + share * half, z + share * length];
  };
  return { get min() { return corner(-0.72); }, get max() { return corner(0.72); }, from: { azimuthDeg: 156, elevationDeg: 11 }, key };
}

// --- in the scene -----------------------------------------------------------------------------------------

interface CrowdModelProps {
  crowd: Crowd;
  shape: Shape;
  places: Float32Array;
  playback: Playback;
  paint: Paint;
  hidden: number | null;
  /** Changes when the picture becomes easier or harder to draw. */
  scene: string;
}

/** From this many rockets on their shadows would cost more than they show. */
const SHADOWS = 300;

function CrowdModel({ crowd, shape, places, playback, paint, hidden, scene }: CrowdModelProps) {
  const thrift = useThrift(playback, scene);
  const { count } = crowd;
  const object = useSceneObject(({ invalidate }) => new CrowdObject(count, shape.build, count <= SHADOWS, invalidate), [shape, count]);
  useLayoutEffect(() => object?.wear(simplified(shape.mesh, finenessFor(count, thrift === 2 ? 1 : 0))), [object, shape, count, thrift === 2]);
  useSceneFrame(() => object?.update(crowd, places, playback.time, paint, hidden));
  return null;
}

function Pads({ places }: { places: Float32Array }) {
  useSceneObject(({ invalidate }) => padsAt(places, invalidate), [places]);
  return null;
}

function PathLines({ crowd, places, playback, opacity }: { crowd: Crowd; places: Float32Array; playback: Playback; opacity: number }) {
  const lines = useSceneObject(() => new Paths(crowd, places, opacity), [crowd, places, opacity]);
  useSceneFrame(() => lines?.showUntil(playback.time));
  return null;
}

interface ChosenProps extends Pick<CrowdModelProps, "crowd" | "shape" | "playback"> {
  n: number;
  placeOf: (n: number) => Vec3 | null;
  endsOf: (n: number) => [Vec3, Vec3] | null;
}

/** The rocket that is followed, with its real shape and its number at the nose. */
function Chosen({ n, crowd, shape, playback, placeOf, endsOf }: ChosenProps) {
  const state = useRef(blankState()).current;
  const pose = (): RocketPose | null => {
    const position = placeOf(n);
    if (!position) return null;
    const { quaternion, gimbal, thrust } = stateAt(crowd, n, playback.time, state);
    return { position, quaternion, gimbal, thrust, cg: shape.build.cg(playback.time) };
  };
  return (
    <>
      <RocketModel mesh={shape.mesh} motors={shape.motors} pose={pose} />
      <SceneLabel at={() => {
        const [tail, nose] = endsOf(n) ?? [];
        return tail && nose ? (nose.map((v, i) => v + 0.14 * (v - tail[i]!)) as Vec3) : null;
      }}>
        <span className={styles.chosen}>{n}</span>
      </SceneLabel>
    </>
  );
}
