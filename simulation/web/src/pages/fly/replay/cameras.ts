import { Vector3 } from "three";
import { bodyToWorld, heading, poseAt, type CameraPose, type Framing, type RocketPose, type Vec3 } from "../../../scene";
import type { Flight } from "../../../state/flights";
import type { CameraMode } from "../page";
import { readAt } from "./facts";
import type { Canopy } from "./stacks";

export const CAMERAS: { value: CameraMode; label: string; hint: string }[] = [
  { value: "follow", label: "Follow", hint: "Flies along. Drag to look from another side, scroll to come closer." },
  { value: "pad", label: "Pad", hint: "From the ground at a distance, through a telephoto lens" },
  { value: "onboard", label: "On board", hint: "From the side of the airframe, looking back" },
  { value: "free", label: "Path", hint: "The whole path. Drag and scroll to look around." },
];

const DEG = 180 / Math.PI;

/** How far a canopy has filled, 0 to 1, and where it is pulled to: with the wind, against its own motion. */
export function trailOf(flight: Flight, canopy: Canopy, time: number): { open: number; away: Vector3 } {
  const air = new Vector3(...[0, 1, 2].map((k) => readAt(flight, "wind", time, k) - readAt(flight, "velocity", time, k)));
  return { open: Math.min(1, Math.max(0, (time - canopy.opens) / (canopy.full - canopy.opens))), away: air.lengthSq() > 0.01 ? air.normalize() : new Vector3(0, 0, 1) };
}

/** What has to be in the picture: the rocket, and what it hangs from. */
export interface Subject {
  middle: Vec3;
  /** m from one end to the other. */
  size: number;
}

export function subjectAt(flight: Flight, canopies: readonly Canopy[], length: number, time: number): Subject | null {
  const pose = poseAt(flight, time);
  if (!pose) return null;
  const cg = new Vector3(...pose.position);
  const top = new Vector3();
  for (const canopy of canopies) {
    const { open, away } = trailOf(flight, canopy, time);
    const reach = away.multiplyScalar(open * (canopy.length + canopy.width / 2));
    if (reach.lengthSq() > top.lengthSq()) top.copy(reach);
  }
  return { middle: cg.addScaledVector(top, 0.5).toArray(), size: length + top.length() };
}

/** Height of the eyes of somebody who stands, m. */
const EYES = 1.7;
/** Share of the picture that the subject takes up from the ground. */
const FILLS = 0.32;

/** Watches from the ground, from where the climb is seen from the side. The lens keeps the subject at a size at which something can be seen. */
export function fromThePad({ middle, size }: Subject, length: number, azimuthDeg: number, apogee: number): CameraPose {
  const distance = Math.min(400, Math.max(9, 9 * length, 0.45 * apogee));
  const eye = heading(azimuthDeg).multiplyScalar(distance).setZ(EYES);
  const angle = (size / eye.distanceTo(new Vector3(...middle))) * DEG;
  return { eye: eye.toArray(), target: middle, fov: Math.min(38, Math.max(0.4, angle / FILLS)) };
}

/** Outwards from straight back, for the ground to fill the picture and the tail with its flame to stand in front of it. */
const OUTWARDS = 17 / DEG;

/** From a camera on a short arm that looks back along the airframe to the nozzle. */
export function onBoard(pose: RocketPose, length: number, radius: number): CameraPose {
  const seat: Vec3 = [radius + 0.02 + 0.08 * length, 0, 0.6 * length];
  const turned = (x: number, z: number) => bodyToWorld(pose, [seat[0] + x, 0, seat[2] + z]);
  const eye = turned(0, 0);
  const [sine, cosine] = [Math.sin(OUTWARDS), Math.cos(OUTWARDS)];
  return { eye: eye.toArray(), target: turned(length * sine, -length * cosine).toArray(), up: turned(cosine, sine).sub(eye).toArray(), fov: 78 };
}

interface Scenery {
  subject: () => Subject | null;
  /** Of the whole path. */
  extent: { min: Vec3; max: Vec3 };
  /** Compass direction to look from, deg. */
  side: number;
  key: string;
}

/** What the camera shows at first, and again after "Fit to view", in the two views that the user can turn. */
export function framingOf(mode: CameraMode, { subject, extent, side, key }: Scenery): Framing {
  const names = `${key} ${mode}`;
  if (mode !== "follow") {
    // The readings lie over the top and both sides of the picture.
    const margin = 0.2 * Math.max(extent.max[0] - extent.min[0], extent.max[1] - extent.min[1], 0.6 * extent.max[2]);
    const [min, max] = [extent.min.map((v, i) => (i < 2 ? v - margin : v)), extent.max.map((v, i) => (i < 2 ? v + margin : 1.25 * v))] as [Vec3, Vec3];
    return { min, max, from: { azimuthDeg: side, elevationDeg: 7 }, key: names };
  }
  const corner = (sign: 1 | -1): Vec3 => {
    const { middle: [x, y, z], size } = subject() ?? { middle: [0, 0, 0], size: 1 };
    return [x + sign * 0.45 * size, y + sign * 0.45 * size, z + sign * 0.75 * size];
  };
  // The corners are read when the camera goes there, which may be at any time of the flight. It looks a little
  // from the front, where the ring on the ground shows north next to the rocket and not behind it.
  return { get min() { return corner(-1); }, get max() { return corner(1); }, from: { azimuthDeg: side - 30, elevationDeg: 7 }, key: names };
}
