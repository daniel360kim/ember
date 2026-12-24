import type { RunInfo } from "../api/types";
import { formatNumber } from "../lib/format";
import styles from "./savedpolicies.module.css";
import { percentText, type Checkpoint, type SavedPolicy } from "./training";

interface SavedPoliciesProps {
  run: Pick<RunInfo, "id">;
  policies: Record<Checkpoint, SavedPolicy | null>;
  /** The task was to land, not to climb. */
  landing: boolean;
  chosen: Checkpoint;
  onChoose: (checkpoint: Checkpoint) => void;
}

const NAMES: Record<Checkpoint, string> = { "best.pt": "Best", "last.pt": "Last" };

/** The policies that a training has saved, with what their evaluation measured, to choose one. */
export function SavedPolicies({ run, policies, landing, chosen, onChoose }: SavedPoliciesProps) {
  const same = policies["best.pt"]?.iteration === policies["last.pt"]?.iteration;
  const saved = (Object.keys(NAMES) as Checkpoint[]).filter((name) => policies[name] && !(same && name === "last.pt"));
  return (
    <table className={styles.saved}>
      <thead>
        <tr>
          <th scope="col">Saved policies</th>
          <th scope="col">Cost</th>
          <th scope="col">{landing ? "Landed" : "Held"}</th>
          <th scope="col">Tilt</th>
        </tr>
      </thead>
      <tbody>
        {saved.map((name) => {
          const { iteration, cost, success_rate, tilt_p95 } = policies[name]!;
          return (
            <tr key={name} data-chosen={name === chosen || undefined}>
              <th scope="row">
                <label>
                  <input type="radio" name={`checkpoint ${run.id}`} checked={name === chosen || saved.length === 1} onChange={() => onChoose(name)} />
                  {same ? "Best and last" : NAMES[name]} <span className="dim">iteration <span className="num">{iteration}</span></span>
                </label>
              </th>
              <td className="num">{formatNumber(cost, 3)}</td>
              <td className="num">{percentText(success_rate)} %</td>
              <td className="num">{formatNumber(tilt_p95, 2)}°</td>
            </tr>
          );
        })}
      </tbody>
    </table>
  );
}
