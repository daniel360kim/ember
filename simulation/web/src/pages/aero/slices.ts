import { quantitiesIn, sliceSets, type FlowQuantity, type FlowSlice, type SliceSet } from "./flow";
import type { FlowLook } from "./page";

/** A set of slices as it is drawn. */
export interface ShownSet extends SliceSet {
  on: boolean;
  /** Of the slice in use. */
  index: number;
}

export interface ShownSlices {
  /** What the slices can be coloured by. */
  quantities: FlowQuantity[];
  quantity: FlowQuantity | null;
  sets: ShownSet[];
  /** One of every set that is on. */
  slices: FlowSlice[];
}

/** Cuts across the body start out near the tail, where the flow has seen all of it. */
const NEAR_TAIL = 0.2;

/** Applies the choices of a person to what a solution has. Slices along the body are on unless switched off, others the other way round. */
export function shownSlices(slices: readonly FlowSlice[], look: Pick<FlowLook, "quantity" | "planes" | "position">): ShownSlices {
  const quantities = quantitiesIn(slices);
  const found = sliceSets(slices);
  const onlyAcross = found.every((s) => s.across);
  const sets = found.map((set): ShownSet => ({
    ...set, on: look.planes[set.id] ?? (!set.across || onlyAcross), index: Math.round((look.position[set.id] ?? NEAR_TAIL) * (set.slices.length - 1)),
  }));
  return {
    quantities,
    quantity: look.quantity && quantities.includes(look.quantity) ? look.quantity : (quantities[0] ?? null),
    sets,
    slices: sets.filter((s) => s.on).map((s) => s.slices[s.index]!),
  };
}
