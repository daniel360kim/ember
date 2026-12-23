import type { MotorSummary } from "../../../api/types";
import { formatNumber } from "../../../lib/format";
import type { Column } from "../../../ui";
import { thrustToWeight, type Rest } from "./choose";

/** Columns of a list of motors. The last one says what each would do to this rocket. */
export const motorColumns = (rest: Rest | null): Column<MotorSummary>[] => [
  { id: "name", header: "Motor", value: (m) => `${m.name} ${m.manufacturer}`, cell: (m) => <>{m.name} <span className="dim">{m.manufacturer}</span></> },
  { id: "class", header: "Class", width: "52px", value: (m) => m.impulse, cell: (m) => m.class },
  { id: "diameter", header: "Ø mm", width: "56px", numeric: true, value: (m) => m.diameter, cell: (m) => formatNumber(m.diameter * 1000, 3) },
  { id: "impulse", header: "N s", width: "66px", numeric: true, hint: "Total impulse", value: (m) => m.impulse, cell: (m) => formatNumber(m.impulse, 3) },
  { id: "thrust", header: "Thrust, N", width: "78px", numeric: true, hint: "Average over the burn", value: (m) => m.average_thrust, cell: (m) => formatNumber(m.average_thrust, 3) },
  { id: "burn", header: "Burn, s", width: "68px", numeric: true, value: (m) => m.burn_time, cell: (m) => formatNumber(m.burn_time, 3) },
  { id: "lift", header: "T / W", width: "60px", numeric: true, hint: "Average thrust over the weight of this rocket with that motor", value: (m) => rest && thrustToWeight(rest, m), cell: (m) => formatNumber(rest && thrustToWeight(rest, m), 3) },
];
