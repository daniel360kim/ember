import { figureOf } from "../../../domain/figures";
import { useSettled } from "../../../lib/dom";
import { quantity } from "../../../lib/format";
import { Readout, StatusDot, tip } from "../../../ui";
import { OUTCOMES } from "../batch/batch";
import styles from "../fly.module.css";
import { outcomeOf } from "../replay/facts";
import type { Mission } from "./mission";
import type { Preview } from "./preview";

interface Shown {
  name: string;
  label: string;
  digits: number;
  hint: string;
}

const APOGEE: Shown = { name: "apogee", label: "Apogee", digits: 3, hint: "Greatest height of the centre of gravity above the pad" };
const OFF_THE_ROD: Shown = { name: "rail_exit_speed", label: "Off rod", digits: 2, hint: "Speed when it leaves the rail or rod" };
const TOP_SPEED: Shown = { name: "max_speed", label: "Speed", digits: 3, hint: "Highest speed" };
const TILT: Shown = { name: "max_tilt", label: "Max tilt", digits: 2, hint: "Largest angle to vertical between leaving the ground and burnout" };
const DRIFT: Shown = { name: "drift", label: "Drift", digits: 3, hint: "Distance of the landing point from the pad" };

/** ms; what comes sooner replaces the old numbers without another word. */
const NOTICED = 250;
const LONG = 1000;

/** What the settings above lead to, in one line. */
export function PreviewLine({ preview: { flight, stale, problem }, mission }: { preview: Preview; mission: Pick<Mission, "launch"> }) {
  const old = useSettled(stale, NOTICED) && stale;
  const long = useSettled(stale, LONG) && stale;
  const outcome = flight && OUTCOMES[outcomeOf(flight.events)];
  return (
    <section className={styles.preview} aria-label="Preview of the flight" aria-busy={stale}>
      <header>
        <h3 {...tip("The flight with these settings, computed while you change them, with every property of the rocket and the air at its nominal value. It is what the first flight of a run would be.")}>
          <span className="section">Preview</span> nominal flight
        </h3>
        {long ? (
          <StatusDot tone="neutral" pulse>
            Computing
          </StatusDot>
        ) : (
          outcome && !problem && <StatusDot tone={outcome.tone}>{outcome.label}</StatusDot>
        )}
      </header>
      {problem ? (
        <p className={styles.hint}>{problem}</p>
      ) : (
        <div className={styles.previewNumbers}>
          {[APOGEE, mission.launch.mode === "rail" ? OFF_THE_ROD : TOP_SPEED, TILT, DRIFT].map(({ name, label, digits, hint }) => (
            <Readout key={name} size="sm" label={label} {...quantity(flight?.summary[name], figureOf(name).meta, digits)} hint={hint} stale={old} />
          ))}
        </div>
      )}
    </section>
  );
}
