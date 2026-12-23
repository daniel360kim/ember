import { useEffect, useMemo, useRef, useState } from "react";
import type { GrainMotor } from "../../../api/specs";
import type { GrainMotorResult } from "../../../api/types";
import { parseHex, type Rgb } from "../../../lib/color";
import { useSize } from "../../../lib/dom";
import { theme } from "../../../lib/theme";
import type { Playback } from "../../../playback";
import { Segmented } from "../../../ui";
import { depthAt, piecesAt, raster, webOf } from "./burn";
import styles from "./motors.module.css";

const PROPELLANT = "#6B4A38";
const CONTOUR = "#8A6450";
const PORT = theme.bg;

/** The propellant that is left, across and along the motor, at the time of the clock. */
export function BurnView({ motor, result, playback }: { motor: GrainMotor; result: GrainMotorResult; playback: Playback }) {
  const [chosen, setChosen] = useState(0);
  const kind = Math.min(chosen, result.sections.length - 1);
  return (
    <div className={styles.burn}>
      <h4 className="section">Propellant left</h4>
      <Lengthwise motor={motor} result={result} playback={playback} />
      {result.sections.length > 1 && <Segmented label="Grain" size="sm" options={result.sections.map((_, i) => ({ value: i, label: `Grain ${i + 1}` }))} value={kind} onChange={setChosen} />}
      <Across motor={motor} result={result} kind={kind} playback={playback} />
    </div>
  );
}

/** A canvas as sharp as the screen, drawn again whenever the clock moves. */
function useDrawing(playback: Playback, height: (width: number) => number, draw: (ctx: CanvasRenderingContext2D, width: number, height: number, time: number) => void, dependencies: readonly unknown[]) {
  const host = useRef<HTMLDivElement>(null);
  const canvas = useRef<HTMLCanvasElement>(null);
  const size = useSize(host);
  const width = size?.width ?? 0;
  useEffect(() => {
    const element = canvas.current;
    if (!element || width === 0) return;
    const ratio = Math.min(devicePixelRatio, 2);
    element.width = Math.round(width * ratio);
    element.height = Math.round(height(width) * ratio);
    const ctx = element.getContext("2d")!;
    const update = () => draw(ctx, element.width, element.height, playback.time);
    update();
    return playback.onTime(update);
  }, [width, playback, ...dependencies]);
  return { host, canvas };
}

/** Section through the grain: port, burning surface and the lines it will reach in equal steps. */
function Across({ motor, result, kind, playback }: { motor: GrainMotor; result: GrainMotorResult; kind: number; playback: Playback }) {
  const section = result.sections[kind]!;
  const cache = useRef<{ size: number; section: typeof section; field: Float32Array } | null>(null);
  const web = useMemo(() => webOf(section), [section]);
  const { host, canvas } = useDrawing(playback, (width) => width, (ctx, size, _, time) => {
    const wall = motor.case_diameter / section.diameter;
    const inner = Math.round(size / Math.max(wall, 1.02));
    if (cache.current?.size !== inner || cache.current.section !== section) cache.current = { size: inner, section, field: raster(section, inner) };
    const { field } = cache.current;
    const burned = depthAt(result, time);
    const pixel = section.diameter / inner;
    const step = web / 8;
    const image = ctx.createImageData(inner, inner);
    for (let i = 0; i < field.length; i++) {
      const depth = field[i]!;
      if (Number.isNaN(depth)) continue;
      const [r, g, b] = shade(depth, burned, pixel, step);
      image.data.set([255 * r, 255 * g, 255 * b, 255], 4 * i);
    }
    ctx.clearRect(0, 0, size, size);
    ctx.beginPath();
    ctx.arc(size / 2, size / 2, size / 2 - 1, 0, 2 * Math.PI);
    ctx.fillStyle = theme.borderStrong;
    ctx.fill();
    const layer = new OffscreenCanvas(inner, inner);
    layer.getContext("2d")!.putImageData(image, 0, 0);
    ctx.drawImage(layer, (size - inner) / 2, (size - inner) / 2);
  }, [motor.case_diameter, result, section, web]);
  return (
    <div ref={host} className={styles.across}>
      <canvas ref={canvas} role="img" aria-label="Cross-section of the grain with the burning surface" />
    </div>
  );
}

const [propellant, contour, port, flame] = [PROPELLANT, CONTOUR, PORT, theme.ember].map(parseHex) as [Rgb, Rgb, Rgb, Rgb];
const mix = (a: Rgb, b: Rgb, t: number): Rgb => [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t];

function shade(depth: number, burned: number, pixel: number, step: number): Rgb {
  const past = (burned - depth) / pixel;
  if (past > 0) return mix(port, flame, 0.75 * Math.exp(-past / 9) + (past < 1.6 ? 0.25 : 0));
  const line = Math.abs(depth / step - Math.round(depth / step)) * (step / pixel);
  return mix(propellant, contour, Math.max(0, 1 - line));
}

/** The whole stack from the side, nozzle to the right as in the side view of the rocket. */
function Lengthwise({ motor, result, playback }: { motor: GrainMotor; result: GrainMotorResult; playback: Playback }) {
  const { throat_diameter: throat, exit_diameter: exit, divergence_deg: divergence } = motor.nozzle;
  const bore = Math.max(...motor.grains.map((g) => g.outer_diameter));
  const cone = Math.max(0, (exit - throat) / 2 / Math.tan((Math.max(divergence, 3) * Math.PI) / 180));
  const converging = Math.max(0, (bore - throat) / 2);
  const total = motor.case_length + converging + cone;
  const { host, canvas } = useDrawing(playback, (width) => Math.min(110, Math.max(26, (width * motor.case_diameter) / total + 2)), (ctx, width, height, time) => {
    const scale = Math.min(width / total, height / motor.case_diameter);
    const x = (station: number) => (motor.case_length - station) * scale;
    const middle = height / 2;
    const burned = depthAt(result, time);
    ctx.clearRect(0, 0, width, height);
    ctx.fillStyle = theme.borderStrong;
    ctx.fillRect(0, middle - (motor.case_diameter * scale) / 2, motor.case_length * scale, motor.case_diameter * scale);
    ctx.fillStyle = PORT;
    ctx.fillRect(2, middle - (bore * scale) / 2, motor.case_length * scale - 2, bore * scale);
    for (const piece of piecesAt(motor, burned)) {
      const section = result.sections[piece.kind];
      if (!section || piece.fore <= piece.aft) continue;
      const [left, length] = [x(piece.fore), (piece.fore - piece.aft) * scale];
      const rows = Math.max(1, Math.round(section.diameter * scale));
      for (let row = 0; row < rows; row++) {
        const depth = section.depth ? sampleRow(section.depth, (row + 0.5) / rows) : Infinity;
        if (depth <= burned) continue;
        ctx.fillStyle = depth - burned < 1.6 * (section.diameter / rows) ? theme.ember : PROPELLANT;
        ctx.fillRect(left, middle - rows / 2 + row, length, 1);
      }
      ctx.fillStyle = theme.ember;
      const { geometry, inhibited_ends: inhibited } = motor.grains[piece.kind]!;
      const faces = [...(geometry === "endburner" || inhibited < 2 ? [x(piece.aft) - 1] : []), ...(geometry !== "endburner" && inhibited < 1 ? [left] : [])];
      if (burned > 0) for (const face of faces) facePixels(ctx, section.depth, burned, rows, middle, face);
    }
    // The nozzle, outside the case so that it hides nothing.
    const end = x(0);
    ctx.fillStyle = theme.textDisabled;
    for (const side of [-1, 1]) {
      ctx.beginPath();
      ctx.moveTo(end, middle + (side * motor.case_diameter * scale) / 2);
      ctx.lineTo(end, middle + (side * bore * scale) / 2);
      ctx.lineTo(end + converging * scale, middle + (side * throat * scale) / 2);
      ctx.lineTo(end + (converging + cone) * scale, middle + (side * exit * scale) / 2);
      ctx.lineTo(end + (converging + cone) * scale, middle + side * ((exit * scale) / 2 + 3));
      ctx.lineTo(end + converging * scale, middle + side * ((throat * scale) / 2 + 4));
      ctx.closePath();
      ctx.fill();
    }
  }, [motor, result]);
  return (
    <div ref={host} className={styles.lengthwise}>
      <canvas ref={canvas} role="img" aria-label="Section along the motor with the grains that are left" />
    </div>
  );
}

/** Depth along the vertical diameter of a section, `v` from 0 at the top. */
function sampleRow(depth: number[][], v: number): number {
  const n = depth.length;
  const at = (1 - v) * (n - 1);
  const i = Math.min(n - 2, Math.floor(at));
  const column = (n - 1) / 2;
  return depth[i]![column]! + (at - i) * (depth[i + 1]![column]! - depth[i]![column]!);
}

function facePixels(ctx: CanvasRenderingContext2D, depth: number[][] | null, burned: number, rows: number, middle: number, x: number): void {
  for (let row = 0; row < rows; row++) if (!depth || sampleRow(depth, (row + 0.5) / rows) > burned) ctx.fillRect(x, middle - rows / 2 + row, 1.5, 1);
}
