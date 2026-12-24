import type { Analysis } from "../../api/types";
import { formatNumber } from "../../lib/format";
import { useSavedAnalysis, useVehicle } from "../../state/vehicle";
import { Readout, ReadoutRow, type Tone } from "../../ui";
import styles from "./design.module.css";

/** What an edit is judged by, with the difference to the saved design. */
export function KeyFigures({ analysis, steered }: { analysis: Analysis; steered: boolean }) {
  const stale = useVehicle((s) => s.analysing || s.errors.length > 0 || s.analysisError !== null);
  const saved = useSavedAnalysis();
  const { length, diameter, mass, cg, cp, stability, thrust_to_weight: ratio, steering } = analysis;
  const margin = stability.loaded;
  const delta = (now: number | null, before: number | null | undefined, digits = 3) => (saved && now !== null && before != null ? change(now, before, digits) : undefined);
  const mm = 1000;
  return (
    <div className={styles.figures}>
      <ReadoutRow className={styles.figureRow}>
        <Readout label="Length" value={formatNumber(length * mm, 4)} unit="mm" delta={delta(length * mm, saved && saved.length * mm, 4)} stale={stale} />
        <Readout label="Diameter" value={formatNumber(diameter * mm, 3)} unit="mm" delta={delta(diameter * mm, saved && saved.diameter * mm)} stale={stale} />
        <Readout
          label="Liftoff mass" value={formatNumber(mass.total * mm, 4)} unit="g" delta={delta(mass.total * mm, saved && saved.mass.total * mm, 4)} stale={stale}
          hint={`${formatNumber(mass.dry * mm, 4)} g after burnout`}
        />
        <Readout
          label="CG" value={formatNumber(cg.loaded * mm, 4)} unit="mm" delta={delta(cg.loaded * mm, saved && saved.cg.loaded * mm, 4)} stale={stale}
          hint={`Centre of gravity from the tail with full motors; ${formatNumber(cg.empty * mm, 4)} mm after burnout`}
        />
        <Readout label="CP" value={formatNumber(cp === null ? null : cp * mm, 4)} unit="mm" delta={delta(cp === null ? null : cp * mm, saved?.cp == null ? null : saved.cp * mm, 4)} stale={stale} hint="Centre of pressure at small angles of attack, from the tail" />
        <Readout
          label="Static margin" value={formatNumber(margin, 3)} unit="cal" delta={delta(margin, saved?.stability.loaded)} stale={stale} status={marginStatus(margin, steered)}
          hint={`How far the CG lies ahead of the CP, in diameters. ${steered ? "Negative is unstable; the gimbal has to overcome it." : "One to two is usual."}${
            stability.doubt === null ? "" : ` Wind tunnels put the CP of similar rockets about ${formatNumber(stability.doubt, 2)} diameters from the computed one.`
          }`}
        />
        <Readout label="Thrust / weight" value={formatNumber(ratio, 3)} delta={delta(ratio, saved?.thrust_to_weight)} stale={stale} status={ratio !== null && ratio < 1.2 ? "danger" : undefined} hint="Average thrust over weight on the pad" />
        {steering && (
          <Readout
            label="Minimum gain" value={formatNumber(steering.min_gain, 2)} unit="°/°" delta={delta(steering.min_gain, saved?.steering?.min_gain, 2)} stale={stale}
            hint="Degrees of gimbal per degree of tilt that hold the rocket at burnout. The view on thrust vectoring shows where it comes from."
          />
        )}
      </ReadoutRow>
    </div>
  );
}

/** Difference to another value with the decimals the value itself is shown with; nothing when that rounds to zero. */
export function change(now: number, before: number, digits: number): string | undefined {
  const decimals = formatNumber(now, digits).split(".")[1]?.length ?? 0;
  const text = Math.abs(now - before).toFixed(Math.max(decimals, now === 0 ? 2 : 0));
  return Number(text) === 0 ? undefined : `${now > before ? "+" : "-"}${text}`;
}

/** Only a rocket that nothing steers has to be stable by itself. */
function marginStatus(margin: number | null, steered: boolean): Tone | undefined {
  if (margin === null || steered) return undefined;
  return margin >= 1 ? "ok" : margin > 0 ? "warn" : "danger";
}
