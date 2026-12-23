import type uPlot from "uplot";
import { colormap, type ColormapName } from "../lib/color";
import { SANS, theme } from "../lib/theme";
import { alignPane, columnsOf, shownUnit, type LineSeries } from "./data";

/** What is on screen as rows: one column per series, in display units. */
export interface Table {
  headers: string[];
  /** One array per header. */
  columns: ArrayLike<number | null | undefined>[];
}

export function toTable(xLabel: string, x: ArrayLike<number>, series: readonly LineSeries[]): Table {
  const headers = [xLabel];
  const plain = series.map(({ above: _, ...s }) => s);
  for (const s of plain) {
    const unit = shownUnit(s.unit);
    const name = (what: string) => (unit ? `${what} (${unit})` : what);
    headers.push(name(s.label));
    if (columnsOf(s) > 1) headers.push(name(`${s.label}, low`), name(`${s.label}, high`));
  }
  return { headers, columns: alignPane(x, plain) as Table["columns"] };
}

const quote = (text: string): string => (/[",\n]/.test(text) ? `"${text.replaceAll('"', '""')}"` : text);

export function toCsv({ headers, columns }: Table): string {
  const lines = [headers.map(quote).join(",")];
  for (let i = 0; i < columns[0]!.length; i++) lines.push(columns.map((c) => c[i] ?? "").join(","));
  return lines.join("\n") + "\n";
}

/** An entry of the legend: a line or a dot in one colour, or a whole colour map. */
type LegendKey = { label: string } & ({ color: string; dashed?: boolean; dot?: boolean } | { map: ColormapName });

/** Draws the sample of colour in front of a legend entry and returns its width, px. */
function drawKey(ctx: CanvasRenderingContext2D, key: LegendKey, left: number, middle: number, ratio: number): number {
  if ("map" in key) {
    const width = 72;
    for (let i = 0; i < width; i++) {
      ctx.fillStyle = colormap(key.map).css(i / (width - 1));
      ctx.fillRect(left + i * ratio, middle - 4 * ratio, ratio, 8 * ratio);
    }
    return width * ratio;
  }
  ctx.fillStyle = key.color;
  if (key.dot) {
    ctx.beginPath();
    ctx.arc(left + 6 * ratio, middle, 4 * ratio, 0, 2 * Math.PI);
    ctx.fill();
    return 12 * ratio;
  }
  const strokes = key.dashed ? [[0, 5], [7, 5]] as const : [[0, 12]] as const;
  for (const [from, width] of strokes) ctx.fillRect(left + from * ratio, middle - ratio, width * ratio, 2 * ratio);
  return 12 * ratio;
}

/** The chart as an image: title, legend, panes and the name of the x axis on the page background. */
export function toImage(title: string, xLabel: string, keys: readonly LegendKey[], panes: readonly uPlot[]): Promise<Blob> {
  const ratio = devicePixelRatio;
  const margin = 12 * ratio;
  const header = 44 * ratio;
  const canvases = panes.map((p) => p.ctx.canvas);
  const canvas = document.createElement("canvas");
  canvas.width = Math.max(...canvases.map((c) => c.width)) + 2 * margin;
  canvas.height = header + canvases.reduce((sum, c) => sum + c.height, 0) + margin;
  const ctx = canvas.getContext("2d")!;
  ctx.fillStyle = theme.bg;
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  ctx.textBaseline = "middle";
  ctx.fillStyle = theme.text;
  ctx.font = `600 ${13 * ratio}px ${SANS}`;
  ctx.fillText(title, margin, 14 * ratio);
  ctx.font = `${11 * ratio}px ${SANS}`;
  let left = margin;
  for (const key of keys) {
    left += drawKey(ctx, key, left, 33 * ratio, ratio) + 5 * ratio;
    ctx.fillStyle = theme.textDim;
    ctx.fillText(key.label, left, 33 * ratio);
    left += ctx.measureText(key.label).width + 16 * ratio;
  }
  let top = header;
  for (const c of canvases) {
    ctx.drawImage(c, margin, top);
    top += c.height;
  }
  // On the page this is an element over the canvas, at the same place.
  ctx.fillStyle = theme.textDim;
  ctx.textAlign = "right";
  ctx.fillText(xLabel, canvas.width - 2 * margin, top - 13 * ratio);
  return new Promise((resolve, reject) => canvas.toBlob((blob) => (blob ? resolve(blob) : reject(new Error("the image could not be created")))));
}
