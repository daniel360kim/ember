import { sentence } from "../../../lib/format";
import { useParameters } from "../../../state/catalog";
import styles from "../calibrate.module.css";
import { doubtsOf, givensOf, knownOf } from "../advice";
import type { Calibration, CalibrationConfig } from "../calibration";
import { spreadText, unknownLabel } from "../unknowns";
import { listed } from "../words";

/** What this log cannot tell, and what would. */
export function OpenQuestions({ result, config }: { result: Calibration; config: CalibrationConfig }) {
  const { data: parameters } = useParameters();
  const known = knownOf(result, config);
  const doubts = doubtsOf(result, known);
  const { names, remedies } = givensOf(result, known);
  const given = [...new Set(names.map((name) => name.split(".")[0]!))].map((name) => {
    const usual = parameters?.find((p) => p.name === name);
    const [first] = result.given.filter((g) => g.name.startsWith(name));
    // What the server allows for depends on what was measured, so the numbers of this calibration count.
    const spread = first && usual ? spreadText({ nominal: 0, unit: first.unit === "x" ? "x" : first.unit, spread: [-first.spread, first.spread] }) : "";
    return `${unknownLabel(name).toLowerCase()} (${spread})`;
  });
  return (
    <section className={styles.questions}>
      {doubts.map(({ names: about, text, remedies: help }, i) => (
        <div key={about.join()}>
          {i === 0 && <h3 className="section">What this log cannot tell</h3>}
          <p>{text}</p>
          <Remedies items={help} />
        </div>
      ))}
      {given.length > 0 && (
        <div>
          <h3 className="section">In doubt, but not asked for</h3>
          <p>
            {sentence(`${listed(given)} ${given.length > 1 ? "are" : "is"} taken as set. What they may be off by is part of every uncertainty above.`)}
          </p>
          <Remedies items={remedies} />
        </div>
      )}
    </section>
  );
}

function Remedies({ items }: { items: readonly string[] }) {
  if (items.length === 0) return null;
  return (
    <ul>
      {items.map((text) => (
        <li key={text}>{text}</li>
      ))}
    </ul>
  );
}
