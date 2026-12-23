/** Placement of tooltips, menus and lists next to what they belong to. */

export type Side = "top" | "bottom" | "left" | "right";
export type Align = "start" | "center" | "end";

interface Box {
  left: number;
  top: number;
  width: number;
  height: number;
}

interface Placement {
  side?: Side;
  align?: Align;
  gap?: number;
}

const MARGIN = 8;
const OPPOSITE: Record<Side, Side> = { top: "bottom", bottom: "top", left: "right", right: "left" };

/** Position in the viewport: on the wanted side if it fits, else opposite, and never off screen. */
export function place(anchor: Box, size: { width: number; height: number }, view: { width: number; height: number }, options: Placement = {}): { left: number; top: number } {
  const { side = "bottom", align = "start", gap = 4 } = options;
  const room: Record<Side, number> = {
    top: anchor.top - gap - MARGIN,
    bottom: view.height - (anchor.top + anchor.height) - gap - MARGIN,
    left: anchor.left - gap - MARGIN,
    right: view.width - (anchor.left + anchor.width) - gap - MARGIN,
  };
  const need = side === "top" || side === "bottom" ? size.height : size.width;
  const actual = room[side] >= need || room[side] >= room[OPPOSITE[side]] ? side : OPPOSITE[side];

  const along = (start: number, length: number, own: number) =>
    align === "start" ? start : align === "end" ? start + length - own : start + (length - own) / 2;
  const vertical = actual === "top" || actual === "bottom";
  const left = vertical ? along(anchor.left, anchor.width, size.width) : actual === "left" ? anchor.left - gap - size.width : anchor.left + anchor.width + gap;
  const top = vertical ? (actual === "top" ? anchor.top - gap - size.height : anchor.top + anchor.height + gap) : along(anchor.top, anchor.height, size.height);
  return {
    left: Math.max(MARGIN, Math.min(left, view.width - size.width - MARGIN)),
    top: Math.max(MARGIN, Math.min(top, view.height - size.height - MARGIN)),
  };
}
