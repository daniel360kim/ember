import { useEffect, useLayoutEffect, useMemo, useRef, useState, type ReactNode } from "react";
import { Vector3 } from "three";
import { useLatest } from "../../../lib/dom";
import { formatFixed, formatNumber } from "../../../lib/format";
import type { Playback } from "../../../playback";
import { LaunchSite, RocketModel, SceneLabel, useSceneFrame, useSceneObject, useSceneView, Viewer, type Framing, type RocketPose, type Vec3 } from "../../../scene";
import styles from "../train.module.css";
import { blankState, centreLine, placesOf, stateAt, type Crowd } from "./crowd";
import { simplified } from "./crowdGeometry";
import { CrowdObject, padsAt, Paths } from "./CrowdObject";
import { finenessFor, useThrift } from "./pace";
import { paintByState, paintByValue, PHASES, type Paint, type QuantityInfo } from "./paint";
import type { Shape } from "./shape";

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
  const framing = framingOf(watch, { crowdAt, places, extent, length: shape.length, key: `${layout} ${watch} ${crowd.count}` });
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
  length: number;
  key: string;
}

/** What the camera shows at first, and after "Fit to view". */
function framingOf(watch: Watch, { crowdAt, places, extent, length, key }: Surroundings): Framing {
  if (watch === "whole") return { ...extent, max: [extent.max[0], extent.max[1], 1.12 * extent.max[2]], from: { azimuthDeg: 160, elevationDeg: 5 }, key };
  const half = Math.max(1.6 * length, places.reduce((most, v) => Math.max(most, Math.abs(v)), 0) + 0.4 * length);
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
  const object = useSceneObject(
    () => new CrowdObject(simplified(shape.mesh, finenessFor(count, thrift === 2 ? 1 : 0)), count, shape.build, { shadows: count <= SHADOWS, glow: true }),
    [shape, count, thrift === 2],
  );
  useSceneFrame(() => object?.update(crowd, places, playback.time, paint, hidden));
  return null;
}

function Pads({ places }: { places: Float32Array }) {
  useSceneObject(() => padsAt(places), [places]);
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

// --- the camera ----------------------------------------------------------------------------------------------

/** Seconds that the camera takes from one subject to the next. */
const TRAVEL = 0.55;

/** The way that the camera still has to go after it was given another subject. */
class Approach {
  private from: Vec3 = [0, 0, 0];
  private began = -Infinity;
  /** Logarithm of how much farther away it was. */
  private farther = 0;
  private done = 1;

  begin(from: Vec3, farther: number): void {
    if (matchMedia("(prefers-reduced-motion: reduce)").matches) [this.from, this.began, this.done] = [[0, 0, 0], -Infinity, 0];
    else [this.from, this.began, this.done] = [from, performance.now(), 0];
    this.farther = farther;
  }

  /** Share of the way still to go. */
  private get left(): number {
    const passed = Math.min(1, (performance.now() - this.began) / (1000 * TRAVEL));
    return (1 - passed) ** 3;
  }

  get moving(): boolean {
    return this.done < 1;
  }

  shifted([x, y, z]: Vec3): Vec3 {
    const { left, from } = this;
    return left > 0 ? [x + from[0] * left, y + from[1] * left, z + from[2] * left] : [x, y, z];
  }

  /** Factor for the distance of the camera since the last call. */
  closer(): number {
    const done = 1 - this.left;
    const factor = Math.exp(-this.farther * (done - this.done));
    this.done = done;
    return factor;
  }
}

/** Takes the camera to a rocket when one is chosen, and back to where it was when it is let go. */
function Travel({ approach, target, selected, distance }: { approach: Approach; target: () => Vec3; selected: number | null; distance: number }) {
  const view = useSceneView();
  const before = useRef<{ selected: number | null; distance: number }>({ selected: null, distance: 0 });
  useLayoutEffect(() => {
    const last = before.current;
    if (last.selected === selected) return;
    const { camera, controls } = view;
    const now = camera.position.distanceTo(controls.target);
    const [x, y, z] = target();
    // Another rocket is looked at from as far as the last one.
    const wanted = selected === null ? last.distance || now : last.selected === null ? distance : now;
    approach.begin([controls.target.x - x, controls.target.y - y, controls.target.z - z], Math.log(now / wanted));
    before.current = { selected, distance: last.selected === null ? now : last.distance };
    view.invalidate();
  }, [view, selected]);
  useSceneFrame(({ camera, controls, invalidate }) => {
    if (!approach.moving) return;
    camera.position.sub(controls.target).multiplyScalar(approach.closer()).add(controls.target);
    invalidate();
  }, "camera");
  return null;
}

// --- pointing at rockets ----------------------------------------------------------------------------------------

/** How close the pointer has to come to a rocket, px. */
const NEAR = 12;

interface PickerProps {
  crowd: Crowd;
  playback: Playback;
  /** Tail and nose of a rocket that is in the picture. */
  endsOf: (n: number) => [Vec3, Vec3] | null;
  selected: number | null;
  onSelect: (rocket: number | null) => void;
}

/** Tells which rocket the pointer is at, and takes the camera there on a click. */
function Picker({ crowd, playback, endsOf, selected, onSelect }: PickerProps) {
  const view = useSceneView();
  const [near, setNear] = useState<{ n: number; x: number; y: number } | null>(null);
  const latest = useLatest({ crowd, endsOf, onSelect });
  useEffect(() => {
    const canvas = view.renderer.domElement;
    const point = new Vector3();
    const find = (event: PointerEvent) => {
      const box = canvas.getBoundingClientRect();
      const [px, py] = [event.clientX - box.left, event.clientY - box.top];
      const onScreen = (at: Vec3): [number, number] | null => {
        point.set(...at).project(view.camera);
        return point.z < 1 ? [((point.x + 1) / 2) * box.width, ((1 - point.y) / 2) * box.height] : null;
      };
      let best: { n: number; x: number; y: number } | null = null;
      let reach = NEAR;
      for (let n = 0; n < latest.current.crowd.count; n++) {
        const [tail, nose] = latest.current.endsOf(n)?.map(onScreen) ?? [];
        if (!tail || !nose) continue;
        const [dx, dy] = [nose[0] - tail[0], nose[1] - tail[1]];
        const along = Math.min(1, Math.max(0, ((px - tail[0]) * dx + (py - tail[1]) * dy) / (dx * dx + dy * dy || 1)));
        const [x, y] = [tail[0] + along * dx, tail[1] + along * dy];
        const d = Math.hypot(px - x, py - y);
        if (d < reach) [best, reach] = [{ n, x, y }, d];
      }
      return best;
    };
    let pressed = { x: 0, y: 0 };
    const onMove = (event: PointerEvent) => {
      const found = event.buttons === 0 ? find(event) : null;
      canvas.style.cursor = found ? "pointer" : "";
      setNear(found);
    };
    const onDown = (event: PointerEvent) => (pressed = { x: event.clientX, y: event.clientY });
    const onUp = (event: PointerEvent) => {
      // A drag turns the camera and chooses nothing.
      if (event.button !== 0 || Math.hypot(event.clientX - pressed.x, event.clientY - pressed.y) >= 4) return;
      latest.current.onSelect(find(event)?.n ?? null);
    };
    const onLeave = () => setNear(null);
    const listeners = { pointermove: onMove, pointerdown: onDown, pointerup: onUp, pointerleave: onLeave };
    for (const [name, listener] of Object.entries(listeners)) canvas.addEventListener(name, listener as EventListener);
    return () => {
      canvas.style.cursor = "";
      for (const [name, listener] of Object.entries(listeners)) canvas.removeEventListener(name, listener as EventListener);
    };
  }, [view, latest]);
  // It has moved on while the clock runs.
  useEffect(() => playback.onTime(() => setNear(null)), [playback]);

  if (!near || near.n === selected || near.n >= crowd.count) return null;
  /** Beside the rocket, and never over an edge. */
  const place = (tip: HTMLDivElement | null) => {
    if (!tip) return;
    const { clientWidth, clientHeight } = view.renderer.domElement;
    const left = near.x + 14 + tip.offsetWidth > clientWidth ? near.x - 14 - tip.offsetWidth : near.x + 14;
    tip.style.transform = `translate(${left}px, ${Math.max(4, Math.min(near.y - tip.offsetHeight / 2, clientHeight - tip.offsetHeight - 4))}px)`;
  };
  return (
    <div ref={place} className={styles.pointed}>
      <strong>Rocket {near.n}</strong> <span className="dim">{endingText(crowd, near.n)}. Click to follow it.</span>
    </div>
  );
}

/** "lost at 1.24 s", "held to burnout" */
export function endingText({ snapshot, end, landing }: Crowd, n: number): string {
  const outcome = snapshot.outcome[n]!;
  if (outcome === 0) return `${landing ? "crashes" : "lost"} at ${formatFixed(end[n]!, 2)} s`;
  if (outcome === 1) return landing ? "lands safely" : PHASES.held.label.toLowerCase();
  return `still in the air after ${formatNumber(end[n]!, 3)} s`;
}
