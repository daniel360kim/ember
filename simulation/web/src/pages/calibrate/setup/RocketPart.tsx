import type { VehicleSpec } from "../../../api/specs";
import type { Analysis } from "../../../api/types";
import { href } from "../../../app/router";
import { formatNumber } from "../../../lib/format";
import styles from "../calibrate.module.css";

/** "Estes F15", "2 × D12 and 1 × E9" */
export const motorsText = (analysis: Analysis | null): string => (analysis?.motors ?? []).map(({ name, count }) => (count > 1 ? `${count} × ${name}` : name)).join(" and ");

/** What the vehicle file has to say right for the comparison to make sense: the rocket as it flew. */
export function RocketPart({ vehicle, analysis }: { vehicle: VehicleSpec; analysis: Analysis | null }) {
  const measured = vehicle.stages.every((stage) => stage.measured !== null);
  return (
    <div className={styles.rocket}>
      {analysis && (
        <dl>
          <dt>Motor</dt>
          <dd>{motorsText(analysis) || "none"}</dd>
          <dt>At liftoff</dt>
          <dd className="num">{formatNumber(analysis.mass.total * 1000, 4)} g</dd>
        </dl>
      )}
      <p className={styles.hint}>
        The file should describe the rocket as it flew, with the motor of that day. {measured ? "Its mass was measured, so it is taken as good to 1 %." : "Its mass was computed, so 3 % of doubt is allowed for."} <a href={href("design")}>Open the design</a>
      </p>
    </div>
  );
}
