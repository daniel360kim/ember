import { create } from "zustand";
import type { ColorScale } from "../../lib/color";
import type { Slots } from "../../domain/slots";
import type { FlowQuantity } from "./flow";
import type { RunSetup } from "./solvers";

/** How flow solutions are drawn. */
export interface FlowLook {
  /** On slices; null for the first one a solution has. */
  quantity: FlowQuantity | null;
  /** Sets of slices somebody has switched on or off, by id. */
  planes: Record<string, boolean>;
  /** Where in each set, from 0 at one end to 1 at the other. */
  position: Record<string, number>;
  streamlines: boolean;
  forces: boolean;
  /** Colour scales kept while other conditions are looked at. The one of the skin is called "skin". */
  held: Partial<Record<FlowQuantity | "skin", ColorScale>>;
}

/** Choices on this page. They outlast a visit to another page, but not another vehicle. */
interface PageChoices {
  /** Condition at which the coefficients are read; null for one that suits the vehicle and the samples. */
  mach: number | null;
  alphaDeg: number | null;
  /** m above sea level */
  altitude: number;
  /** Ends of the axes, chosen in the same way. */
  machEnd: number | null;
  alphaEnd: number | null;
  /** Runs whose samples are in the charts, by colour; `picked` once somebody has made a choice. */
  slots: Slots;
  picked: boolean;
  /** The flow solution being set up. */
  setup: RunSetup | null;
}

const FRESH: PageChoices = { mach: null, alphaDeg: null, altitude: 0, machEnd: null, alphaEnd: null, slots: [], picked: false, setup: null };

interface PageState extends PageChoices {
  vehicle: string | null;
  look: FlowLook;
}

export const usePage = create<PageState>(() => ({
  ...FRESH,
  vehicle: null,
  look: { quantity: null, planes: {}, position: {}, streamlines: true, forces: true, held: {} },
}));

export const setPage = (changes: Partial<PageChoices>): void => usePage.setState(changes);

export const setLook = (changes: Partial<FlowLook>): void => usePage.setState((s) => ({ look: { ...s.look, ...changes } }));

/** Forgets what was chosen for the vehicle before. */
export function enterVehicle(id: string | null): void {
  if (usePage.getState().vehicle !== id) usePage.setState({ ...FRESH, vehicle: id });
}
