/** Geometry of the Level: small angles get much room, large ones still fit. */

/** Angle, deg, up to which the scale is about even. */
const EVEN = 3;
const EDGE = 90;

/** Distance from the middle, 0 to 1, at which an angle is drawn. Everything beyond 90° lies on the rim. */
export const radiusOf = (angle: number): number => Math.asinh(Math.min(Math.abs(angle), EDGE) / EVEN) / Math.asinh(EDGE / EVEN);

/** The angle that is drawn at a distance from the middle. */
export const angleAt = (radius: number): number => EVEN * Math.sinh(Math.min(Math.max(radius, 0), 1) * Math.asinh(EDGE / EVEN));

/** Where a lean [x, y], deg, is drawn, seen from the nose: x to the right and y up, within a circle of radius 1. */
export function leanToPoint([x, y]: readonly [number, number]): [number, number] {
  const tilt = Math.hypot(x, y);
  if (!(tilt > 1e-9)) return [0, 0];
  const r = radiusOf(tilt) / tilt;
  return [x * r, y * r];
}

/** The lean that belongs to a point of the picture. */
export function pointToLean([x, y]: readonly [number, number]): [number, number] {
  const r = Math.hypot(x, y);
  if (!(r > 1e-9)) return [0, 0];
  const scale = angleAt(r) / r;
  return [x * scale, y * scale];
}
