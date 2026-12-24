import type { VehicleSpec } from "../../../api/specs";
import { formatAgo } from "../../../lib/format";
import { Badge, Button, FileDrop, FlyIcon } from "../../../ui";
import styles from "../calibrate.module.css";
import { flyExample, LOG_FILES, openLog, useLogs } from "../data";
import { chooseLog, usePage } from "../page";
import type { Day } from "../setup/setup";

/** What the page is for, and the ways to a log. */
export function OpenLog({ vehicle, day }: { vehicle: VehicleSpec; day: Day }) {
  const { data: logs } = useLogs();
  const busy = usePage((s) => s.busy);
  return (
    <div className={styles.open}>
      <section>
        <h2>What does a flight say about the rocket?</h2>
        <p className={styles.lead}>Open the log of a flight. Ember flies {vehicle.name} on the same day, compares the two, and finds how much thrust, drag and the rest have to differ from the vehicle file for the simulation to do what the rocket did.</p>
        <FileDrop accept={LOG_FILES} label="Drop a flight log here" hint="CSV of any altimeter, .bin from the SD card of the flight computer, or .embr of the ground station" busy={busy === "reading"} onFiles={([file]) => void openLog(file!)} />
      </section>
      <section>
        <h3 className="section">No flight yet</h3>
        <div className={styles.example}>
          <p>Ember can simulate one: with a rocket that differs from the file of {vehicle.name} in a known way, recorded by its sensors with all their noise. Then you see what a calibration finds, and how sure it is.</p>
          <Button icon={FlyIcon} busy={busy === "flying"} disabled={busy !== null} onClick={() => void flyExample(vehicle, day)}>
            {busy === "flying" ? "Flying the example" : "Fly an example"}
          </Button>
        </div>
      </section>
      {logs && logs.length > 0 && (
        <section>
          <h3 className="section">Logs in this workspace</h3>
          <ul className={styles.logs}>
            {logs.map(({ id, modified, simulated }) => (
              <li key={id}>
                <button type="button" onClick={() => chooseLog(id)}>
                  <span className="truncate">{id}</span>
                  {simulated && <Badge>simulated</Badge>}
                  <time dateTime={modified}>{formatAgo(modified)}</time>
                </button>
              </li>
            ))}
          </ul>
        </section>
      )}
    </div>
  );
}
