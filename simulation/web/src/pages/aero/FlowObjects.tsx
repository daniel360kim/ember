import { useEffect, useMemo } from "react";
import { BufferAttribute, BufferGeometry, DoubleSide, Group, Mesh, MeshBasicMaterial, Quaternion, Vector3, type Intersection, type Object3D } from "three";
import { Line2 } from "three/examples/jsm/lines/Line2.js";
import { LineGeometry } from "three/examples/jsm/lines/LineGeometry.js";
import { LineMaterial } from "three/examples/jsm/lines/LineMaterial.js";
import { LineSegments2 } from "three/examples/jsm/lines/LineSegments2.js";
import { LineSegmentsGeometry } from "three/examples/jsm/lines/LineSegmentsGeometry.js";
import type { ColorScale } from "../../lib/color";
import { theme } from "../../lib/theme";
import { bodyToWorld, SceneLabel, useSceneObject, useSceneView, type RocketPose, type Vec3 } from "../../scene";
import { FLOW_QUANTITIES, planeVelocity, pointOf, sampleField, type FlowQuantity, type FlowSlice } from "./flow";
import { applyScale, sliceMaterial, surfaceMaterial, UNKNOWN } from "./flowMaterials";
import { streamlines, type Streamline } from "./streamlines";
import type { Corners } from "./surface";

/** What a flow solution adds to a 3D view. Everything is computed in body axes and placed by the pose of the vehicle. */

/** What the pointer reads off an object: a number and its name. Null where there is nothing. */
export type ReadOff = (hit: Intersection) => { label: string; value: number } | null;

/** The function an object answers the pointer with, if it does. */
export const readOffOf = (object: Object3D): ReadOff | undefined => object.userData.readOff as ReadOff | undefined;

function place<T extends Object3D>(object: T, pose: RocketPose): T {
  object.position.copy(bodyToWorld(pose, [0, 0, 0]));
  object.quaternion.set(...pose.quaternion);
  return object;
}

/** Changes the colours of an object without building it again. */
function useScale(object: Mesh | null, scale: ColorScale): void {
  const view = useSceneView();
  useEffect(() => {
    if (!object) return;
    applyScale(object.material as ReturnType<typeof surfaceMaterial>, scale);
    view.invalidate();
  }, [object, view, scale.map, scale.min, scale.max]);
}

/** Pressure on the skin of the vehicle. */
export function PressureSurface({ corners, scale, pose }: { corners: Corners; scale: ColorScale; pose: RocketPose }) {
  const mesh = useSceneObject(() => {
    const values = corners.values.map((v) => (Number.isNaN(v) ? UNKNOWN : v));
    const geometry = new BufferGeometry()
      .setAttribute("position", new BufferAttribute(corners.positions, 3))
      .setAttribute("normal", new BufferAttribute(corners.normals, 3))
      .setAttribute("value", new BufferAttribute(values, 1));
    const surface = place(new Mesh(geometry, surfaceMaterial()), pose);
    const readOff: ReadOff = ({ faceIndex, barycoord }) => {
      const at = 3 * faceIndex!;
      const value = barycoord!.x * corners.values[at]! + barycoord!.y * corners.values[at + 1]! + barycoord!.z * corners.values[at + 2]!;
      return Number.isNaN(value) ? null : { label: FLOW_QUANTITIES.cp.legend, value };
    };
    surface.userData.readOff = readOff;
    return surface;
  }, [corners, pose]);
  useScale(mesh, scale);
  return null;
}

interface SlicePlaneProps {
  slice: FlowSlice;
  quantity: FlowQuantity;
  /** The quantity at every point of the slice. */
  values: Float32Array;
  scale: ColorScale;
  pose: RocketPose;
}

/** A quantity in a plane through the flow. Mach 1 is drawn as a white line. */
export function SlicePlane({ slice, quantity, values, scale, pose }: SlicePlaneProps) {
  const mesh = useSceneObject(() => {
    const { columns, rows } = slice;
    const [right, top] = [columns - 1, rows - 1];
    const corners = [[0, 0], [right, 0], [right, top], [0, top]] as const;
    const geometry = new BufferGeometry()
      .setAttribute("position", new BufferAttribute(Float32Array.from(corners.flatMap(([i, j]) => pointOf(slice, i, j))), 3))
      .setAttribute("uv", new BufferAttribute(Float32Array.from(corners.flatMap(([i, j]) => [(i + 0.5) / columns, (j + 0.5) / rows])), 2))
      .setIndex([0, 1, 2, 0, 2, 3]);
    const plane = place(new Mesh(geometry, sliceMaterial(values, columns, rows, quantity === "mach" ? 1 : null)), pose);
    const readOff: ReadOff = ({ uv }) => {
      const value = sampleField(values, columns, rows, uv!.x * columns - 0.5, uv!.y * rows - 0.5);
      return value === null ? null : { label: FLOW_QUANTITIES[quantity].legend, value };
    };
    plane.userData.readOff = readOff;
    return plane;
  }, [slice, quantity, values, pose]);
  useScale(mesh, scale);
  return null;
}

/** Number of lines side by side in the shorter direction of a plane. */
const LINES = 15;

/** Streamlines of the velocity in the plane of a slice, with heads that show where it goes. */
export function Streamlines({ slice, pose }: { slice: FlowSlice; pose: RocketPose }) {
  const lines = useMemo(() => {
    const velocity = planeVelocity(slice);
    if (!velocity) return null;
    const aspect = Math.hypot(...slice.dv) / Math.hypot(...slice.du);
    const spacing = Math.min(slice.columns - 1, (slice.rows - 1) * aspect) / LINES;
    return { spacing, paths: streamlines(velocity, slice.columns, slice.rows, spacing, aspect) };
  }, [slice]);
  useSceneObject(() => {
    const group = place(new Group(), pose);
    if (!lines || lines.paths.length === 0) return group;
    const at = ([i, j]: Streamline[number]) => pointOf(slice, i, j);
    const segments = lines.paths.flatMap((path) => path.slice(1).flatMap((p, k) => [...at(path[k]!), ...at(p)]));
    const look = { color: theme.text, transparent: true, depthWrite: false };
    group.add(new LineSegments2(new LineSegmentsGeometry().setPositions(segments), new LineMaterial({ ...look, opacity: 0.5, linewidth: 1.2 })));
    const heads = lines.paths.flatMap((path) => arrowheads(path, lines.spacing).flatMap((corners) => corners.flatMap(at)));
    const triangles = new BufferGeometry().setAttribute("position", new BufferAttribute(Float32Array.from(heads), 3));
    group.add(new Mesh(triangles, new MeshBasicMaterial({ ...look, opacity: 0.75, side: DoubleSide })));
    return group;
  }, [lines, slice, pose]);
  return null;
}

/** Triangles along a line, every few spacings, pointing downstream. */
function arrowheads(path: Streamline, spacing: number): Streamline[] {
  const every = 9 * spacing;
  const [length, width] = [0.55 * spacing, 0.22 * spacing];
  const heads: Streamline[] = [];
  let along = every * 0.6;
  for (let k = 1; k < path.length; k++) {
    const [[x0, y0], [x, y]] = [path[k - 1]!, path[k]!];
    const step = Math.hypot(x - x0, y - y0);
    along += step;
    if (along < every || step === 0) continue;
    along = 0;
    const [tx, ty] = [(x - x0) / step, (y - y0) / step];
    heads.push([[x + length * tx, y + length * ty], [x - width * ty, y + width * tx], [x + width * ty, y - width * tx]]);
  }
  return heads;
}

interface StationMarkProps {
  /** m from the tail. */
  station: number;
  /** Of the ring, m. */
  radius: number;
  color: string;
  label: string;
  /** Puts the label below the body instead of above it. */
  below?: boolean;
  pose: RocketPose;
}

/** A ring around the body at a station, with its name. */
export function StationMark({ station, radius, color, label, below = false, pose }: StationMarkProps) {
  useSceneObject(() => {
    const ring = Array.from({ length: 65 }, (_, i) => (i * Math.PI) / 32).flatMap((a) => [radius * Math.cos(a), radius * Math.sin(a), station]);
    const geometry = new LineGeometry();
    geometry.setPositions(ring);
    return place(new Line2(geometry, new LineMaterial({ color, linewidth: 2.5 })), pose);
  }, [station, radius, color, pose]);
  const at = useMemo((): Vec3 => {
    const up = new Vector3(0, 0, 1).applyQuaternion(new Quaternion(...pose.quaternion));
    // Upwards in the picture, whatever the roll angle.
    const outward = new Vector3(0, 0, 1).addScaledVector(up, -up.z).normalize();
    return bodyToWorld(pose, [0, 0, station]).addScaledVector(outward.lengthSq() > 0.5 ? outward : new Vector3(-1, 0, 0), (below ? -1.7 : 1.7) * radius).toArray();
  }, [station, radius, below, pose]);
  return <SceneLabel at={() => at}>{label}</SceneLabel>;
}
