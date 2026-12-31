import { NothingConnected, useConnected } from "@/app/NothingConnected";
import { Lamp, Lamps } from "@/domain/Lamp";
import { Timeline } from "@/domain/Timeline";
import { run, useBoard, useLive, useRefusal } from "@/live";
import { toast, useCommands } from "@studio/ui";
import { Charts } from "./Charts";
import { Events } from "./Events";
import styles from "./flight.module.css";
import { lampsOf } from "./lamps";
import { Numbers } from "./Numbers";
import { Pictures } from "./Pictures";
import { Stage } from "./Stage";

/** What matters while something is about to fly, flies or has flown. Every part keeps its place through all phases. */
export default function FlightPage() {
  return useConnected() ? <Flight /> : <NothingConnected />;
}

function Flight() {
  const refusal = useRefusal("zero");
  useCommands([
    { id: "flight.zero", section: "Flight computer", title: "Set zero here", keywords: "altitude gyro reset", disabled: refusal !== null, run: () => void zero() },
  ]);
  return (
    <div className={styles.page}>
      <div className={`panes ${styles.flight}`}>
        <Pictures />
        <Numbers />
        <Phases />
        <Charts />
        <div className={`panes ${styles.side}`}>
          <Stage />
          <Events />
        </div>
        <Status />
      </div>
    </div>
  );
}

async function zero(): Promise<void> {
  const { ok, message } = await run("zero");
  if (ok) toast.success(message);
  else toast.error(message);
}

function Phases() {
  const phases = useBoard((b) => b.phases);
  const now = useBoard((b) => (b.t === null ? null : Math.floor(b.t * 10) / 10));
  return <Timeline phases={phases ?? []} now={now} className={styles.phases} />;
}

function Status() {
  const lamps = useLive(lampsOf) ?? [];
  return (
    <div className={styles.status}>
      <Lamps>
        {lamps.map((lamp) => (
          <Lamp key={lamp.title} {...lamp} />
        ))}
      </Lamps>
    </div>
  );
}
