import { useEffect, useMemo, useRef, useState } from "react";
import { BufferGeometry, Color, Float32BufferAttribute, Group, LineBasicMaterial, LineLoop, LineSegments, Points, ShaderMaterial, Vector3 } from "three";
import type { LandingPattern, Outcome } from "../../../api/types";
import { compassPoint } from "../../../domain/weather";
import { formatNumber } from "../../../lib/format";
import { SERIES, theme } from "../../../lib/theme";
import { LaunchSite, SceneLabel, useSceneFrame, useSceneObject, useSceneView, Viewer, type Framing, type Vec3 } from "../../../scene";
import { Segmented } from "../../../ui";
import styles from "../fly.module.css";
import { ellipseOutline, isSuccess, numberOf, OUTCOMES, ringsFor, type BatchFlight } from "./batch";

interface LandingMapProps {
  flights: readonly BatchFlight[];
  pattern: LandingPattern | undefined;
  /** Paths of the saved flights as [flight][time][3], for the view from the side. */
  paths: { flights: readonly number[]; positions: ArrayLike<number>; instants: number } | null;
  /** Mean wind near the ground, m/s, and the direction it comes from, deg. */
  wind: { speed: number; from: number } | null;
  selected: number | null;
  onOpen: (n: number) => void;
}

const LANDED = SERIES[0];
const colorOf = (outcome: Outcome): string => (isSuccess(outcome) ? LANDED : OUTCOMES[outcome].tone === "warn" ? theme.warn : theme.danger);

type View = "map" | "side";

const VIEWS = [
  { value: "map", label: "Map", hint: "From above, north is up" },
  { value: "side", label: "3D", hint: "With the paths of the flights" },
] as const;

/** Where the flights of a batch came down, on the ground around the pad. */
export function LandingMap({ flights, pattern, paths, wind, selected, onOpen }: LandingMapProps) {
  const [view, setView] = useState<View>("map");
  const landed = useMemo(() => flights.filter((f) => Number.isFinite(numberOf(f, "landing_east"))), [flights]);
  const outlines = useMemo(() => (pattern?.ellipses ?? []).map((e) => ellipseOutline(e, pattern!.mean)), [pattern]);
  const top = useMemo(() => flights.reduce((max, f) => Math.max(max, numberOf(f, "apogee") || 0), 0), [flights]);
  const extent = useMemo(() => extentOf(landed, outlines[1] ?? []), [landed, outlines]);
  const reach = Math.max(extent.max[0] - extent.min[0], extent.max[1] - extent.min[1]);
  const framing = useMemo(
    (): Framing =>
      view === "map" ? { ...extent, from: { azimuthDeg: 180, elevationDeg: 90 }, key: `map ${Math.round(Math.log2(reach) * 3)}` } : { min: extent.min, max: [extent.max[0], extent.max[1], top], from: { azimuthDeg: 200, elevationDeg: 18 }, key: "side" },
    [view, extent, reach, top],
  );
  const rings = ringsFor(Math.max(...landed.map((f) => numberOf(f, "drift")), reach / 2));
  return (
    <Viewer label="Landing points around the pad" framing={framing} imageName="landing points" tools={<Segmented size="sm" label="View" options={VIEWS} value={view} onChange={setView} />}>
      <LaunchSite figure={false} compass={false} haze={2.5 * Math.max(reach, top)} />
      <Rings radii={rings} />
      {rings.map((radius) => (
        <SceneLabel key={radius} at={() => [0, -radius, 0]}>
          {formatNumber(radius)} m
        </SceneLabel>
      ))}
      {outlines.map((outline, i) => (
        <Outline key={i} points={outline} opacity={1 - 0.25 * i} />
      ))}
      {view === "map" && outlines.map((outline, i) => (
        <SceneLabel key={i} at={() => [...northernmost(outline), 0] as Vec3}>
          {i + 1}σ
        </SceneLabel>
      ))}
      {view === "side" && paths && <Paths {...paths} flights={paths.flights} outcomes={flights} />}
      <Landings flights={landed} selected={selected} onOpen={onOpen} />
      <SceneLabel at={() => [0, 0, 0]}>
        <span className={styles.padMark}>Pad</span>
      </SceneLabel>
      <WindRose wind={wind} />
      <Legend flights={landed} />
    </Viewer>
  );
}

function extentOf(landed: readonly BatchFlight[], outline: readonly [number, number][]): { min: Vec3; max: Vec3 } {
  const points = [[0, 0], ...outline, ...landed.map((f) => [numberOf(f, "landing_east"), numberOf(f, "landing_north")])] as [number, number][];
  const [east, north] = [points.map((p) => p[0]), points.map((p) => p[1])];
  const [west, south, right, top] = [Math.min(...east), Math.min(...north), Math.max(...east), Math.max(...north)];
  const margin = Math.max(10, 0.07 * Math.max(right - west, top - south));
  return { min: [west - margin, south - margin, 0], max: [right + margin, top + margin, 0] };
}

const northernmost = (outline: readonly [number, number][]): [number, number] => outline.reduce((best, p) => (p[1] > best[1] ? p : best));

/** Lines on the ground lie a little above it. */
const ABOVE = 0.05;

function Rings({ radii }: { radii: readonly number[] }) {
  const key = radii.join();
  useSceneObject(() => {
    const group = new Group();
    const material = new LineBasicMaterial({ color: theme.textDisabled });
    for (const radius of radii) {
      const points = Array.from({ length: 120 }, (_, i) => (i / 60) * Math.PI).flatMap((a) => [radius * Math.cos(a), radius * Math.sin(a), ABOVE]);
      group.add(new LineLoop(new BufferGeometry().setAttribute("position", new Float32BufferAttribute(points, 3)), material));
    }
    return group;
  }, [key]);
  return null;
}

function Outline({ points, opacity }: { points: readonly [number, number][]; opacity: number }) {
  useSceneObject(() => {
    const position = new Float32BufferAttribute(points.flatMap(([x, y]) => [x, y, 2 * ABOVE]), 3);
    return new LineLoop(new BufferGeometry().setAttribute("position", position), new LineBasicMaterial({ color: theme.text, transparent: true, opacity }));
  }, [points, opacity]);
  return null;
}

/** The saved flights as thin lines. */
function Paths({ flights, positions, instants, outcomes }: { flights: readonly number[]; positions: ArrayLike<number>; instants: number; outcomes: readonly BatchFlight[] }) {
  const failed = useMemo(() => new Set(outcomes.filter((f) => !isSuccess(f.row.outcome)).map((f) => f.n)), [outcomes]);
  useSceneObject(() => {
    const [points, colors]: [number[], number[]] = [[], []];
    flights.forEach((n, k) => {
      const color = new Color(failed.has(n) ? theme.danger : LANDED).toArray();
      for (let t = 1; t < instants; t++) {
        const at = 3 * (k * instants + t);
        if (!Number.isFinite(positions[at]!)) break;
        for (const i of [at - 3, at]) {
          points.push(positions[i]!, positions[i + 1]!, positions[i + 2]!);
          colors.push(...color);
        }
      }
    });
    const geometry = new BufferGeometry().setAttribute("position", new Float32BufferAttribute(points, 3)).setAttribute("color", new Float32BufferAttribute(colors, 3));
    return new LineSegments(geometry, new LineBasicMaterial({ vertexColors: true, transparent: true, opacity: 0.32, depthWrite: false }));
  }, [flights, positions, instants, failed]);
  return null;
}

/** Where north is and where the wind comes from, however the view is turned. */
function WindRose({ wind }: { wind: LandingMapProps["wind"] }) {
  const turning = useRef<SVGGElement>(null);
  useSceneFrame(({ camera }) => {
    // Seen from above the camera has no direction to look in, but its upper edge has.
    const up = new Vector3(0, 1, 0).applyQuaternion(camera.quaternion);
    turning.current?.setAttribute("transform", `rotate(${(-Math.atan2(up.x, up.y) * 180) / Math.PI})`);
  });
  return (
    <div className={styles.rose}>
      <svg viewBox="-24 -24 48 48" aria-hidden>
        <circle r={17} className={styles.dial} />
        <g ref={turning}>
          <path d="M-3.5-17L0-23L3.5-17Z" className={styles.north} />
          {wind && (
            <g transform={`rotate(${wind.from})`} className={styles.needle}>
              <path d="M0-13V6" />
              <path d="M-4 2L0 11L4 2Z" data-head />
            </g>
          )}
        </g>
      </svg>
      {wind && (
        <span>
          <span className="num">{formatNumber(wind.speed, 2)} m/s</span> from {compassPoint(wind.from)}
        </span>
      )}
    </div>
  );
}

// --- the landing points ------------------------------------------------------------------------------------

/** How close the pointer has to come to a point, px. */
const REACH = 14;

function Landings({ flights, selected, onOpen }: { flights: readonly BatchFlight[]; selected: number | null; onOpen: (n: number) => void }) {
  const view = useSceneView();
  const [near, setNear] = useState<{ flight: BatchFlight; x: number; y: number } | null>(null);
  const dense = flights.length > 400;
  useSceneObject(() => {
    // Failures are drawn last, on top of the others.
    const order = flights.toReversed();
    const geometry = new BufferGeometry()
      .setAttribute("position", new Float32BufferAttribute(order.flatMap((f) => [numberOf(f, "landing_east"), numberOf(f, "landing_north"), 3 * ABOVE]), 3))
      .setAttribute("color", new Float32BufferAttribute(order.flatMap((f) => new Color(colorOf(f.row.outcome)).toArray()), 3))
      .setAttribute("chosen", new Float32BufferAttribute(order.map((f) => (f.n === selected ? 2 : f.n === 0 ? 1 : 0)), 1));
    const points = new Points(geometry, dotMaterial(dense ? 6 : 10));
    points.frustumCulled = false;
    points.renderOrder = 4;
    return points;
  }, [flights, selected, dense]);

  useEffect(() => {
    const canvas = view.renderer.domElement;
    const find = (event: PointerEvent) => {
      const box = canvas.getBoundingClientRect();
      const [px, py] = [event.clientX - box.left, event.clientY - box.top];
      let best: { flight: BatchFlight; x: number; y: number } | null = null;
      let reach = REACH ** 2;
      const p = new Vector3();
      for (const flight of flights) {
        p.set(numberOf(flight, "landing_east"), numberOf(flight, "landing_north"), 0).project(view.camera);
        const [x, y] = [((p.x + 1) / 2) * box.width, ((1 - p.y) / 2) * box.height];
        const d = (x - px) ** 2 + (y - py) ** 2;
        if (p.z < 1 && d < reach) [best, reach] = [{ flight, x, y }, d];
      }
      return best;
    };
    let pressed = { x: 0, y: 0 };
    const onMove = (event: PointerEvent) => {
      const found = event.buttons === 0 ? find(event) : null;
      canvas.style.cursor = found?.flight.saved ? "pointer" : "";
      setNear(found);
    };
    const onDown = (event: PointerEvent) => (pressed = event);
    const onUp = (event: PointerEvent) => {
      const found = Math.hypot(event.clientX - pressed.x, event.clientY - pressed.y) < 4 && find(event);
      if (found && found.flight.saved) onOpen(found.flight.n);
    };
    const onLeave = () => setNear(null);
    const listeners = { pointermove: onMove, pointerdown: onDown, pointerup: onUp, pointerleave: onLeave };
    for (const [name, listener] of Object.entries(listeners)) canvas.addEventListener(name, listener as EventListener);
    return () => {
      canvas.style.cursor = "";
      for (const [name, listener] of Object.entries(listeners)) canvas.removeEventListener(name, listener as EventListener);
    };
  }, [view, flights, onOpen]);

  if (!near) return null;
  const { flight, x, y } = near;
  /** Below the point, or above it where there is no room, and never over an edge. */
  const place = (tip: HTMLDivElement | null) => {
    if (!tip) return;
    const { clientWidth, clientHeight } = view.renderer.domElement;
    const left = Math.max(4, Math.min(x - tip.offsetWidth / 2, clientWidth - tip.offsetWidth - 4));
    const top = y + 14 + tip.offsetHeight > clientHeight ? y - 14 - tip.offsetHeight : y + 14;
    tip.style.transform = `translate(${left}px, ${top}px)`;
  };
  return (
    <div ref={place} className={styles.mapTip}>
      <strong>{flight.n === 0 ? "Nominal flight" : `Flight ${flight.n}`}</strong> {OUTCOMES[flight.row.outcome].label}
      <br />
      <span className="num">{formatNumber(numberOf(flight, "drift"), 3)} m</span> from the pad, at <span className="num">{formatNumber(numberOf(flight, "landing_speed"), 2)} m/s</span>
      {flight.saved && <span className="dim"> · click to replay</span>}
    </div>
  );
}

/** Round dots of one size on the screen with a dark rim; `chosen` ones are larger with a white rim. */
function dotMaterial(size: number): ShaderMaterial {
  return new ShaderMaterial({
    transparent: true,
    depthTest: false,
    uniforms: { size: { value: size * Math.min(devicePixelRatio, 2) }, rim: { value: new Color(theme.bg) }, mark: { value: new Color(theme.text) } },
    vertexShader: /* glsl */ `
      uniform float size;
      attribute vec3 color;
      attribute float chosen;
      varying vec3 tint;
      varying float marked;
      void main() {
        tint = color;
        marked = chosen;
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
        gl_PointSize = size * (chosen > 1.5 ? 1.7 : chosen > 0.5 ? 1.35 : 1.0);
      }`,
    fragmentShader: /* glsl */ `
      uniform vec3 rim, mark;
      varying vec3 tint;
      varying float marked;
      void main() {
        float r = length(gl_PointCoord - 0.5) * 2.0;
        if (r > 1.0) discard;
        gl_FragColor = vec4(r > 0.72 ? (marked > 0.5 ? mark : rim) : tint, 1.0);
        #include <colorspace_fragment>
      }`,
  });
}

function Legend({ flights }: { flights: readonly BatchFlight[] }) {
  const counts = new Map<Outcome, number>();
  for (const { row } of flights) counts.set(row.outcome, (counts.get(row.outcome) ?? 0) + 1);
  return (
    <ul className={styles.mapLegend}>
      {[...counts].map(([outcome, count]) => (
        <li key={outcome}>
          <span className={styles.dotKey} style={{ background: colorOf(outcome) }} />
          {OUTCOMES[outcome].label} <span className="num dim">{count}</span>
        </li>
      ))}
      <li>
        <span className={styles.dotKey} data-nominal />
        Nominal
      </li>
    </ul>
  );
}
