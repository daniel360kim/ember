import type { JsonSchema, RunInfo } from "../../../api/types";
import { changesBetween, changesText } from "../../../domain/changes";
import { percentText, resultOf, type Training } from "../../../domain/training";
import { cx } from "../../../lib/dom";
import { formatDuration, formatNumber, NO_VALUE } from "../../../lib/format";
import { CloseIcon, IconButton, tip } from "../../../ui";
import styles from "../train.module.css";
import { stepsText } from "../words";
import { reached, type Drawn } from "./curves";

/** A training among several, with everything that is known about it. */
export interface Compared extends Drawn {
  info: RunInfo;
  training: Training | null;
}

interface ComparisonProps {
  /** The one on screen first. */
  runs: readonly Compared[];
  schema: JsonSchema;
  onRemove: (id: string) => void;
}

/** How it is tested and watched. The policy learns nothing from that. */
const NO_LESSON = ["eval_every", "eval_episodes", "snapshot_envs", "device", "init_from"];

/** What has to be the same for two costs to mean the same. */
const FLOWN = ["task", "environment", "randomization", "estimator", "vehicle"];

/** Results of several trainings below each other, and which settings set them apart from the first. */
export function Comparison({ runs, schema, onRemove }: ComparisonProps) {
  const [main] = runs as [Compared];
  return (
    <div className={styles.comparison}>
      <table>
        <thead>
          <tr>
            <th scope="col">Training</th>
            <th scope="col" className={styles.right} {...tip("Of the best policy. The PID on the same flights in brackets.")}>Cost</th>
            <th scope="col" className={styles.right}>{main.training?.task.type === "landing" ? "Landed" : "Held"}</th>
            <th scope="col" className={styles.right} {...tip("Largest tilt that 19 of 20 flights stay below")}>Tilt</th>
            <th scope="col" className={styles.right} {...tip("Control steps of all rockets until it was as good as the PID")}>Beats the PID after</th>
            <th scope="col" className={styles.right}>Trained for</th>
            <th scope="col">Trained with</th>
            <th aria-label="Remove" />
          </tr>
        </thead>
        <tbody>
          {runs.map((run) => {
            const { best, reference, minutes } = resultOf(run.info);
            const pid = reference?.pid.cost;
            const steps = pid === undefined ? null : reached(run.table, "env_steps", pid);
            const changes = main.training && run.training && run !== main ? changesBetween(schema, main.training, run.training).filter(({ path }) => !NO_LESSON.includes(path)) : [];
            // With other flights or other weights a cost is another quantity.
            const other = changes.some(({ path }) => FLOWN.some((part) => path === part || path.startsWith(`${part}.`)));
            return (
              <tr key={run.id}>
                <th scope="row">
                  <span className={styles.key} style={{ background: run.color }} />
                  <span className="truncate" {...tip(run.name)}>{run.name}</span>
                </th>
                <td className={cx("num", styles.right)} {...tip(other ? "Trained and evaluated on other flights than the first one. Compare it with its own PID." : undefined)}>
                  {best ? formatNumber(best.cost, 3) : NO_VALUE} <span className="dim">({formatNumber(pid, 3)}{other && ", other flights"})</span>
                </td>
                <td className={cx("num", styles.right)}>{best ? `${percentText(best.success_rate)} %` : NO_VALUE}</td>
                <td className={cx("num", styles.right)}>{best ? `${formatNumber(best.tilt_p95, 2)}°` : NO_VALUE}</td>
                <td className={cx("num", styles.right)}>{steps === null ? <span className="dim">not yet</span> : stepsText(steps)}</td>
                <td className={cx("num", styles.right)}>{formatDuration(minutes === undefined ? null : 60 * minutes)}</td>
                <td className={cx("dim truncate", styles.differs)} {...tip(changesText(changes, 12))}>
                  {run === main ? "" : changes.length > 0 ? changesText(changes) : run.training ? "the same settings" : ""}
                </td>
                <td>{run !== main && <IconButton icon={CloseIcon} size="sm" label={`Stop comparing with ${run.name}`} onClick={() => onRemove(run.id)} />}</td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}
