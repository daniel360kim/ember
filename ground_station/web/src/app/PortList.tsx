import { cx } from "@studio/lib/dom";
import { AvionicsIcon, LinkIcon, Notice, Select } from "@studio/ui";
import type { Port } from "../api/types";
import type { Connect } from "./ports";
import { useSettings } from "./settings";
import styles from "./connect.module.css";

const RATES = [9600, 19_200, 38_400, 57_600, 115_200, 230_400, 460_800, 921_600].map((value) => ({ value, label: String(value) }));

interface PortListProps {
  ports: readonly Port[] | null;
  connect: Connect;
  /** The port that is open now. */
  current?: string | null;
  onDone?: () => void;
}

/** Why something could not be opened, below what was pressed for it. */
export function Problem({ of, connect: { problem } }: { of: string; connect: Connect }) {
  return problem?.at === of && <Notice tone="danger">{problem.why}</Notice>;
}

/** One press connects. The baud rate has no effect on a Teensy, so it is asked only for other ports. */
export function PortList({ ports, connect, current = null, onDone }: PortListProps) {
  const { baud, set } = useSettings();
  const boards = ports?.filter((p) => p.board) ?? [];
  const others = ports?.filter((p) => !p.board) ?? [];
  const open = async (port: Port) => {
    if (await connect.open({ source: "serial", port: port.device, ...(!port.board && { baud }) })) onDone?.();
  };
  const row = (port: Port) => {
    const Shape = port.board ? AvionicsIcon : LinkIcon;
    return (
      <div key={port.device}>
        <button type="button" className={cx(styles.port, port.board && styles.board)} disabled={connect.busy !== null || port.device === current} onClick={() => void open(port)}>
          <Shape size={18} />
          <span className={styles.portName}>{port.name}</span>
          <span className={cx("num", styles.device)}>{port.device}</span>
          <span className={styles.portAction}>{port.device === current ? "Connected" : connect.busy === port.device ? "Connecting" : "Connect"}</span>
        </button>
        <Problem of={port.device} connect={connect} />
      </div>
    );
  };
  return (
    <div className={styles.ports}>
      {boards.map(row)}
      {boards.length === 0 && <p className={styles.none}>{ports ? "No flight computer found. Plug it in; it appears here by itself." : "Looking for flight computers"}</p>}
      {others.length > 0 && (
        <>
          <div className={styles.othersHead}>
            <span className="section">Other ports</span>
            <span className={styles.baud}>
              Baud rate
              <Select size="sm" aria-label="Baud rate" options={RATES} value={baud} onChange={(value) => set({ baud: value })} />
            </span>
          </div>
          {others.map(row)}
        </>
      )}
    </div>
  );
}
