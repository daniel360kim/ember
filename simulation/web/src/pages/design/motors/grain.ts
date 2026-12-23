import type { Grain, GrainMotor } from "../../../api/specs";
import type { JsonSchema, MotorCurve } from "../../../api/types";
import { modelShape, newValue } from "../../../form";
import { clean } from "../../../lib/units";
import type { Bay } from "./choose";

/** Extra dimensions each port shape needs, as ember_sim.propulsion.GRAIN_PARAMETERS names them, with fractions of the grain diameter to start from. */
export const GRAIN_PARAMETERS: Record<Grain["geometry"], Record<string, { start: number; length: boolean }>> = {
  bates: {},
  endburner: {},
  star: { points: { start: 5, length: false }, point_diameter: { start: 0.62, length: true } },
  finocyl: { fins: { start: 4, length: false }, fin_width: { start: 0.08, length: true }, fin_length: { start: 0.18, length: true } },
  moonburner: { core_offset: { start: 0.2, length: true } },
  c_slot: { slot_width: { start: 0.12, length: true }, slot_depth: { start: 0.5, length: true } },
  rod_tube: { rod_diameter: { start: 0.2, length: true } },
};

const mm = (metres: number, step = 0.1): number => clean((Math.round((metres * 1000) / step) * step) / 1000);

/**
 * After another port shape was chosen: the dimensions it needs, those it shares with the old
 * one kept, and a core that suits it.
 */
export function reshaped(grain: Grain): Grain {
  const wanted = GRAIN_PARAMETERS[grain.geometry];
  const params = Object.fromEntries(Object.entries(wanted).map(([name, { start, length }]) => [name, grain.params[name] ?? (length ? mm(start * grain.outer_diameter) : start)]));
  if (grain.geometry === "endburner") return { ...grain, params, core_diameter: 0, count: 1 };
  if (grain.geometry === "c_slot") return { ...grain, params, core_diameter: 0 };
  const core = grain.geometry === "rod_tube" ? 0.6 : 0.35;
  return { ...grain, params, core_diameter: grain.core_diameter > (params.rod_diameter ?? 0) ? grain.core_diameter : mm(core * grain.outer_diameter) };
}

/** Kn at which the default propellant burns at a few megapascals. */
const START_KN = 230;
const WALL = 0.0025;

/** A plain motor of the size of the one in the mount now, or as large as the bay allows. */
export function startingGrain(schema: JsonSchema, current: MotorCurve | null, bay: Bay | null): GrainMotor {
  const case_diameter = current?.diameter ?? mm(Math.min(bay?.diameter ?? 0.029, 0.038));
  const case_length = current?.length ?? mm(4 * case_diameter);
  const outer = mm(case_diameter - 2 * WALL);
  const count = Math.max(1, Math.min(4, Math.round((0.85 * case_length) / (1.6 * outer))));
  const length = mm((0.85 * case_length) / count);
  const core = mm(0.35 * outer);
  const area = count * (Math.PI * core * length + (2 * Math.PI * (outer ** 2 - core ** 2)) / 4);
  const throat = Math.max(0.0015, mm(Math.sqrt((4 * area) / (Math.PI * START_KN))));
  const fresh = newValue(modelShape(schema, "GrainMotor")) as GrainMotor;
  const grain = newValue(modelShape(schema, "Grain")) as Grain;
  return {
    ...fresh,
    name: "my motor",
    grains: [{ ...grain, outer_diameter: outer, length, core_diameter: core, count }],
    nozzle: { ...(newValue(modelShape(schema, "NozzleSpec")) as GrainMotor["nozzle"]), throat_diameter: throat, exit_diameter: mm(2 * throat) },
    // Half a millimetre of steel or a stouter aluminium tube, with closures.
    case_mass: Number((Math.PI * case_diameter * case_length * 5).toPrecision(2)),
    case_diameter, case_length,
  };
}

/** Another kind of grain takes the place of the last one, or of half of it, so that the stack still fits into the case. `spacing` is the gap between grains. */
export function withAnother(grains: readonly Grain[], spacing: number): Grain[] {
  const last = grains.at(-1)!;
  const others = grains.slice(0, -1);
  if (last.count > 1) return [...others, { ...last, count: last.count - 1 }, { ...last, count: 1 }];
  const half = { ...last, length: clean(Math.max(0.25 * last.length, (last.length - spacing) / 2)) };
  return [...others, half, half];
}
