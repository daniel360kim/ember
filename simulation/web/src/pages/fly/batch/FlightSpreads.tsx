import { useMemo, type CSSProperties } from "react";
import type { Analysis } from "../../../api/types";
import { parametersFor, typicalDispersions } from "../../../domain/parameters";
import { useParameters } from "../../../state/catalog";
import type { Flown } from "../replay/facts";
import styles from "../fly.module.css";
import { deviationsOf } from "./batch";

const MOST = 6;

/** What chance dealt to one flight of a batch: the parameters that were furthest from the middle. `analysis`: of its vehicle. */
export function FlightSpreads({ flown, analysis }: { flown: Flown; analysis: Analysis | null }) {
  const { data: known } = useParameters();
  const { dispersions } = flown.mission;
  const deviations = useMemo(() => (known && analysis ? deviationsOf(flown.flight.parameters, known, dispersions?.parameters ?? typicalDispersions(parametersFor(known, analysis))) : []), [flown, known, analysis]);
  if (deviations.length === 0) return null;
  return (
    <section className={styles.spreads}>
      <h3 className="section">Most unusual about this flight</h3>
      <dl>
        {deviations.slice(0, MOST).map(({ name, text, position }) => (
          <div key={name}>
            <dt className="truncate">{name}</dt>
            <dd className={styles.range} aria-hidden>
              <span style={{ "--at": `${50 + 50 * Math.max(-1, Math.min(1, position))}%` } as CSSProperties} />
            </dd>
            <dd className="num">{text}</dd>
          </div>
        ))}
      </dl>
    </section>
  );
}
