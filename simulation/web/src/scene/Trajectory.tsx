import { useEffect } from "react";
import { Group } from "three";
import { Line2 } from "three/examples/jsm/lines/Line2.js";
import { LineGeometry } from "three/examples/jsm/lines/LineGeometry.js";
import { LineMaterial } from "three/examples/jsm/lines/LineMaterial.js";
import { colormap, scaleColor, type ColorScale } from "../lib/color";
import { locate } from "../lib/sample";
import { theme } from "../lib/theme";
import type { Playback } from "../playback/playback";
import { useSceneFrame, useSceneObject, useSceneView } from "./Viewer";

interface TrajectoryProps {
  /** Row-major east, north, up. */
  positions: ArrayLike<number>;
  /** One value per point, drawn with `scale`. Show a ColorBar with the same scale next to it. */
  values?: ArrayLike<number>;
  scale?: ColorScale;
  /** Colour when there are no values. */
  color?: string;
  /** Line width, px. */
  width?: number;
  opacity?: number;
  /** With a clock, the part not flown yet is only hinted at. Needs the time of every point. */
  playback?: Playback;
  time?: ArrayLike<number>;
}

/** Points closer together than this add nothing to a line on a screen, relative to its size. */
const RESOLUTION = 1 / 4000;

/** Indices of the points worth drawing: at least one per resolvable distance, and both ends. */
export function thin(positions: ArrayLike<number>): number[] {
  const count = Math.floor(positions.length / 3);
  const at = (i: number, axis: number) => positions[3 * i + axis]!;
  const span = [0, 1, 2].map((axis) => {
    let [min, max] = [Infinity, -Infinity];
    for (let i = 0; i < count; i++) [min, max] = [Math.min(min, at(i, axis)), Math.max(max, at(i, axis))];
    return max - min;
  });
  const step = Math.hypot(...span) * RESOLUTION;
  const kept: number[] = [];
  for (let i = 0; i < count; i++) {
    const last = kept.at(-1);
    if (last === undefined || i === count - 1 || Math.hypot(at(i, 0) - at(last, 0), at(i, 1) - at(last, 1), at(i, 2) - at(last, 2)) >= step) kept.push(i);
  }
  return kept;
}

/** The path of a flight. */
export function Trajectory({ positions, values, scale, color = theme.accent, width = 2.5, opacity = 1, playback, time }: TrajectoryProps) {
  const view = useSceneView();
  const lines = useSceneObject(() => {
    const kept = thin(positions);
    const group = new Group();
    if (kept.length < 2) return group;
    const geometry = new LineGeometry();
    geometry.setPositions(kept.flatMap((i) => [positions[3 * i]!, positions[3 * i + 1]!, positions[3 * i + 2]!]));
    if (values && scale) geometry.setColors(kept.flatMap((i) => linear(scaleColor(scale, values[i]!))));
    const material = (alpha: number) =>
      new LineMaterial({ color: values ? "#FFFFFF" : color, vertexColors: Boolean(values), linewidth: width, transparent: alpha < 1, opacity: alpha, depthWrite: alpha === 1 });
    group.add(new Line2(geometry, material(opacity)));
    // The rest of the path, seen only where the first line has not arrived yet.
    if (playback) group.add(new Line2(geometry.clone(), material(0.22 * opacity)));
    group.userData.kept = kept;
    return group;
  }, [positions, values, scale?.map, scale?.min, scale?.max, color, width, opacity, playback]);

  useEffect(() => view.invalidate(), [view, time]);
  useSceneFrame(() => {
    const flown = lines?.children[0] as Line2 | undefined;
    if (!flown || !playback || !time) return;
    const kept = lines!.userData.kept as number[];
    const { index } = locate(time, playback.time);
    let low = 0; // number of kept points up to `index`
    let high = kept.length;
    while (low < high) {
      const mid = (low + high) >> 1;
      if (kept[mid]! <= index) low = mid + 1;
      else high = mid;
    }
    flown.geometry.instanceCount = Math.max(0, low - 1);
  });
  return null;
}

/** Vertex colours are linear in three.js; the maps are gamma-encoded. */
const linear = (rgb: ReturnType<ReturnType<typeof colormap>["at"]>) => rgb.map((c) => (c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4));
