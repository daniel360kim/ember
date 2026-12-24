import { useMemo } from "react";
import { MAX_TILT } from "../../../domain/figures";
import { formatNumber } from "../../../lib/format";
import { DataTable, IconButton, PlayIcon, StatusDot, type Column } from "../../../ui";
import styles from "../fly.module.css";
import { numberOf, OUTCOMES, type BatchFlight } from "./batch";

interface FlightTableProps {
  /** In the order in which they are listed at first. */
  flights: readonly BatchFlight[];
  steered: boolean;
  selected: number | null;
  onSelect: (n: number) => void;
  onOpen: (n: number) => void;
}

const DEG = 180 / Math.PI;

/** Every flight of a batch, failures first. Those with a time history can be replayed. */
export function FlightTable({ flights, steered, selected, onSelect, onOpen }: FlightTableProps) {
  const columns = useMemo((): Column<BatchFlight>[] => {
    const figure = (name: string, header: string, unit: string, hint: string, scale = 1, digits = 3): Column<BatchFlight> => ({
      id: name, header: `${header}, ${unit}`, hint, numeric: true, value: (f) => numberOf(f, name) * scale, cell: (f) => formatNumber(numberOf(f, name) * scale, digits),
    });
    return [
      { id: "n", header: "Flight", numeric: true, width: "68px", value: (f) => f.n, cell: (f) => (f.n === 0 ? <span className={styles.nominal}>nominal</span> : f.n) },
      { id: "outcome", header: "Outcome", width: "116px", value: (f) => OUTCOMES[f.row.outcome].label, cell: (f) => <StatusDot tone={OUTCOMES[f.row.outcome].tone}>{OUTCOMES[f.row.outcome].label}</StatusDot> },
      figure("apogee", "Apogee", "m", "Greatest height above the pad"),
      steered ? figure("max_tilt", "Max tilt", "°", MAX_TILT, DEG, 2) : figure("rail_exit_speed", "Leaves at", "m/s", "Speed at which it leaves the rail or rod"),
      figure("deployment_speed", "Opens at", "m/s", "Speed when the first recovery device opens", 1, 2),
      figure("landing_speed", "Lands at", "m/s", "Speed at which it meets the ground", 1, 2),
      figure("drift", "From pad", "m", "Distance of the landing point from the pad"),
      { id: "replay", header: "", width: "36px", sortable: false, value: () => null, cell: (f) => f.saved && <IconButton icon={PlayIcon} size="sm" label={`Replay flight ${f.n}`} onClick={(event) => (event.stopPropagation(), onOpen(f.n))} /> },
    ];
  }, [steered, onOpen]);
  return (
    <div
      className={styles.table}
      onDoubleClick={() => selected !== null && flights.some((f) => f.n === selected && f.saved) && onOpen(selected)}
      onKeyDown={(event) => event.key === "Enter" && selected !== null && flights.some((f) => f.n === selected && f.saved) && onOpen(selected)}
    >
      <DataTable label="Flights of the batch" columns={columns} rows={flights} rowKey={(f) => String(f.n)} selected={selected === null ? null : String(selected)} onSelect={(key) => onSelect(Number(key))} rowHeight={26} />
    </div>
  );
}
