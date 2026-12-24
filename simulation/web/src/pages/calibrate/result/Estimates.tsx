import type { SimulatedFlight } from "../../../api/types";
import { cx } from "../../../lib/dom";
import { tip } from "../../../ui";
import styles from "../calibrate.module.css";
import { estimatesOf, type Calibration, type Estimate } from "../calibration";
import { unknownLabel } from "../unknowns";
import { differenceText, intervalText, isSurprising, putIn, readingText, saying, verdictOf } from "../words";
import { SpreadTrack } from "./SpreadTrack";

/** Another calibration laid over the one on screen. */
export interface Compared {
  id: string;
  name: string;
  color: string;
  result: Calibration;
}

interface EstimatesProps {
  estimates: readonly Estimate[];
  title: string;
  /** What was different in a flight that was simulated. */
  simulated?: SimulatedFlight | null;
  others?: readonly Compared[];
  /** Says in a sentence what each estimate means. */
  explained?: boolean;
}

/** Every estimate with its uncertainty, against what is usual. */
export function Estimates({ estimates, title, simulated = null, others = [], explained = false }: EstimatesProps) {
  return (
    <table className={styles.estimates}>
      <thead>
        <tr>
          <th scope="col" className="section">{title}</th>
          <th scope="col">Found</th>
          {simulated && <th scope="col" {...tip("What the simulated rocket had, and what this should find")}>Put in</th>}
          <th scope="col" {...tip("The middle is the vehicle file. Two of three rockets lie in the shaded part. The bar holds the true value with 95 percent probability.")}>Usual</th>
        </tr>
      </thead>
      {estimates.map((e) => {
        const verdict = verdictOf(e);
        const odd = verdict === "different" && isSurprising(e);
        const truth = simulated && (putIn(simulated, e.name) ?? e.usual);
        const same = others.flatMap(({ result, color, name }) => [...estimatesOf(result), ...result.instruments].filter((o) => o.name === e.name).map((estimate) => ({ estimate, color, name })));
        return (
          <tbody key={e.name} data-verdict={verdict}>
            <tr>
              <th scope="row">{unknownLabel(e.name).replace(/^[a-z]/, (first) => first.toUpperCase())}</th>
              <td className="num">{readingText(e)}</td>
              {simulated && <td className="num dim">{differenceText(e, truth!)}</td>}
              <td className={styles.trackCell} style={{ height: same.length > 0 ? 24 + 9 * same.length : undefined }} {...tip(intervalText(e))}>
                <SpreadTrack estimate={e} truth={truth} others={same} />
              </td>
            </tr>
            {explained && (
              <tr>
                <td colSpan={simulated ? 4 : 3} className={cx(styles.saying, odd && styles.surprising)}>
                  {saying(e)}
                  {odd && " That is very unusual. Look for an error in the vehicle file or in the log."}
                </td>
              </tr>
            )}
          </tbody>
        );
      })}
    </table>
  );
}
