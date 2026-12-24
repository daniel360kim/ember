import { useEffect, useRef, type PointerEvent, type ReactNode } from "react";
import { colormap } from "../../../lib/color";
import { useSize } from "../../../lib/dom";
import { MONO, SANS, theme, withAlpha } from "../../../lib/theme";
import styles from "../train.module.css";
import { isoline, type Law } from "./law";

const DEG = 180 / Math.PI;

/** A place in the picture, rad and rad/s. */
export interface Place {
  tilt: number;
  rate: number;
}

interface LawMapProps {
  title: ReactNode;
  law: Law;
  /** Largest angle of the nozzle, rad, where the colours end. */
  limit: number;
  /** Its line of no action is drawn for comparison. */
  against?: Law;
  /** Tilt and rate of rockets, as pairs, at the moment that `onChange` calls back for. */
  dots?: { read: () => number[]; onChange: (listener: () => void) => () => void };
  /** The place that somebody points at, in this picture or the one next to it. */
  pointed: Place | null;
  onPoint: (place: Place | null) => void;
}

/** Space for the numbers at the left and the lower edge, px. */
const MARGIN = { left: 30, right: 6, top: 4, bottom: 30 };

/** Nozzle angle over tilt and tilt rate, as colours. */
export function LawMap({ title, law, limit, against, dots, pointed, onPoint }: LawMapProps) {
  const host = useRef<HTMLDivElement>(null);
  const picture = useRef<HTMLCanvasElement>(null);
  const layer = useRef<HTMLCanvasElement>(null);
  const size = useSize(host);
  const width = size?.width ?? 0;
  const height = Math.round(width * 0.92);
  const frame = frameOf(law, width, height);

  useEffect(() => {
    if (width > 0) drawLaw(prepared(picture.current!, width, height), frame, law, limit, against);
  }, [law, limit, against, width, height]);

  useEffect(() => {
    if (!dots || width === 0) return;
    // The clock may tick once more for a picture that has just gone.
    const draw = () => layer.current && drawDots(prepared(layer.current, width, height), frame, dots.read());
    draw();
    return dots.onChange(draw);
  }, [dots, width, height, law.tilt, law.rate]);

  const onMove = (event: PointerEvent) => {
    const box = event.currentTarget.getBoundingClientRect();
    const place = { tilt: frame.tiltAt(event.clientX - box.left), rate: frame.rateAt(event.clientY - box.top) };
    onPoint(Math.abs(place.tilt) <= frame.tilt && Math.abs(place.rate) <= frame.rate ? place : null);
  };
  return (
    <figure className={styles.law}>
      <figcaption>{title}</figcaption>
      <div ref={host} style={{ height }} onPointerMove={onMove} onPointerLeave={() => onPoint(null)}>
        <canvas ref={picture} role="img" aria-label="Nozzle angle over tilt and tilt rate" />
        <canvas ref={layer} aria-hidden />
        {pointed && width > 0 && <span className={styles.cross} style={{ transform: `translate(${frame.x(pointed.tilt)}px, ${frame.y(pointed.rate)}px)` }} />}
      </div>
    </figure>
  );
}

/** Where values are in the picture, px. */
interface Frame {
  width: number;
  height: number;
  /** Ends of the axes, rad and rad/s. */
  tilt: number;
  rate: number;
  x: (tilt: number) => number;
  y: (rate: number) => number;
  tiltAt: (x: number) => number;
  rateAt: (y: number) => number;
}

function frameOf(law: Law, width: number, height: number): Frame {
  const [tilt, rate] = [law.tilt[law.tilt.length - 1]!, law.rate[law.rate.length - 1]!];
  const [across, down] = [width - MARGIN.left - MARGIN.right, height - MARGIN.top - MARGIN.bottom];
  return {
    width, height, tilt, rate,
    x: (v) => MARGIN.left + ((v / tilt + 1) / 2) * across,
    y: (v) => MARGIN.top + ((1 - v / rate) / 2) * down,
    tiltAt: (x) => (2 * ((x - MARGIN.left) / across) - 1) * tilt,
    rateAt: (y) => (1 - 2 * ((y - MARGIN.top) / down)) * rate,
  };
}

/** A clean canvas of the right size, which draws in pixels of the page. */
function prepared(canvas: HTMLCanvasElement, width: number, height: number): CanvasRenderingContext2D {
  const ratio = Math.min(devicePixelRatio, 2);
  if (canvas.width !== Math.round(width * ratio) || canvas.height !== Math.round(height * ratio)) {
    canvas.width = Math.round(width * ratio);
    canvas.height = Math.round(height * ratio);
  }
  const ctx = canvas.getContext("2d")!;
  ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
  ctx.clearRect(0, 0, width, height);
  return ctx;
}

function drawLaw(ctx: CanvasRenderingContext2D, frame: Frame, law: Law, limit: number, against: Law | undefined): void {
  const { x, y, tilt, rate } = frame;
  const [columns, rows] = [law.tilt.length, law.rate.length];
  const [left, right, top, bottom] = [x(-tilt), x(tilt), y(rate), y(-rate)];
  const map = colormap("diverging");
  const image = new ImageData(columns, rows);
  for (let j = 0; j < rows; j++) {
    for (let i = 0; i < columns; i++) {
      const rgb = map.at((law.command[(rows - 1 - j) * columns + i]! / limit + 1) / 2);
      image.data.set([...rgb.map((c) => Math.round(255 * c)), 255], 4 * (j * columns + i));
    }
  }
  const small = document.createElement("canvas");
  [small.width, small.height] = [columns, rows];
  small.getContext("2d")!.putImageData(image, 0, 0);
  ctx.save();
  ctx.beginPath();
  ctx.rect(left, top, right - left, bottom - top);
  ctx.clip();
  // The outermost points of the law lie on the edges, so half a cell sticks out on every side.
  const [cw, ch] = [(right - left) / (columns - 1), (bottom - top) / (rows - 1)];
  ctx.globalAlpha = 0.82;
  ctx.drawImage(small, left - cw / 2, top - ch / 2, columns * cw, rows * ch);
  ctx.globalAlpha = 1;
  const line = (of: Law, level: number, style: string, lineWidth: number, dash: number[]) => {
    ctx.strokeStyle = style;
    ctx.lineWidth = lineWidth;
    ctx.setLineDash(dash);
    ctx.beginPath();
    for (const [a, b, c, d] of isoline(of, level)) {
      ctx.moveTo(x(a), y(b));
      ctx.lineTo(x(c), y(d));
    }
    ctx.stroke();
  };
  line(law, 0.95 * limit, withAlpha(theme.bg, 0.6), 1, []);
  line(law, -0.95 * limit, withAlpha(theme.bg, 0.6), 1, []);
  if (against) line(against, 0, withAlpha(theme.text, 0.7), 1.25, [4, 3]);
  line(law, 0, theme.text, 1.75, []);
  ctx.setLineDash([]);
  ctx.restore();

  ctx.fillStyle = theme.textDim;
  ctx.font = `10.5px ${MONO}`;
  ctx.textAlign = "center";
  ctx.textBaseline = "top";
  for (const t of [-10, -5, 0, 5, 10]) if (Math.abs(t) <= tilt * DEG) ctx.fillText(String(t), x(t / DEG), bottom + 4);
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  for (const r of [-50, -25, 0, 25, 50]) if (Math.abs(r) <= rate * DEG) ctx.fillText(String(r), left - 5, y(r / DEG));
  ctx.font = `10.5px ${SANS}`;
  ctx.textBaseline = "alphabetic";
  ctx.fillText("Tilt (°)", right, frame.height - 3);
  ctx.textAlign = "left";
  ctx.fillText("Rate (°/s)", 0, frame.height - 3);
}

function drawDots(ctx: CanvasRenderingContext2D, { x, y, tilt, rate }: Frame, states: readonly number[]): void {
  ctx.fillStyle = withAlpha(theme.bg, 0.85);
  ctx.strokeStyle = withAlpha(theme.text, 0.9);
  ctx.lineWidth = 0.8;
  for (let i = 0; i < states.length; i += 2) {
    const [a, b] = [states[i]!, states[i + 1]!];
    if (Math.abs(a) > tilt || Math.abs(b) > rate) continue;
    ctx.beginPath();
    ctx.arc(x(a), y(b), 1.9, 0, 2 * Math.PI);
    ctx.fill();
    ctx.stroke();
  }
}
