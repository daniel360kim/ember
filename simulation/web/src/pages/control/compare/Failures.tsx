import { parameterLabel, parameterUnit } from "../../../domain/parameters";
import { formatNumber, formatQuantity, plural } from "../../../lib/format";
import { useParameters } from "../../../state/catalog";
import { StatusDot, tip } from "../../../ui";
import styles from "../control.module.css";
import { angleOf, type Comparison } from "./comparison";
import { ANGLES, type Ranked } from "./ranking";

const MOST = 6;

/** Where the marked controller fails, or what costs it most if it never does. */
export function Failures({ comparison, picked: { contender } }: { comparison: Comparison; picked: Ranked }) {
  const { data: known } = useParameters();
  const angle = angleOf(comparison.measures);
  const { outcome, lost_at: lostAt } = comparison.results[contender.name]!;
  const lost = outcome.flatMap((o, n) => (o === "held" ? [] : [n]));
  const first = Math.min(...lost.map((n) => lostAt[n] ?? Infinity));
  const doc = (name: string) => known?.find((p) => p.name === name)?.doc;
  return (
    <section className={styles.failures}>
      <header>
        <h3 className="section">{lost.length > 0 ? `Where ${contender.name} fails` : `What costs ${contender.name} most`}</h3>
      </header>
      {lost.length > 0 ? (
        <>
          <p>
            <StatusDot tone="danger">Lost {lost.length} of {plural(comparison.flights, "flight")}</StatusDot>
            {Number.isFinite(first) && <span className="dim"> the earliest {formatNumber(first, 2)} s after ignition</span>}
          </p>
          {contender.causes ? (
            <>
              <h4>Would have been held with a nominal</h4>
              <ul>
                {contender.causes.saved_by.map(({ parameter, share }) => (
                  <Bar key={parameter} name={parameterLabel(parameter)} doc={doc(parameter)} share={share} text={`${Math.round(share * contender.causes!.examined.length)} of ${contender.causes!.examined.length}`} />
                ))}
              </ul>
              {contender.causes.saved_by.length === 0 && <p className={styles.hint}>No single one would have saved them. It took several bad ones together.</p>}
              <WorstFlight comparison={comparison} n={lost[0]!} causes={contender.causes.saved_by.map((c) => c.parameter)} />
            </>
          ) : (
            <p className={styles.hint}>The lost flights have not been looked into.</p>
          )}
        </>
      ) : (
        <>
          <p>
            <StatusDot tone="ok">Held all {comparison.flights} flights</StatusDot>
          </p>
          <Costs angle={ANGLES[angle]} influences={contender.influences[`${angle}_rms_deg`] ?? []} doc={doc} />
        </>
      )}
    </section>
  );
}

function Costs({ angle, influences, doc }: { angle: string; influences: { parameter: string; correlation: number }[]; doc: (name: string) => string | undefined }) {
  if (influences.length === 0) return <p className={styles.hint}>No parameter stands out from chance.</p>;
  return (
    <>
      <h4>Goes together with more {angle}</h4>
      <ul>
        {influences.slice(0, MOST).map(({ parameter, correlation }, i) => (
          <Bar key={`${parameter} ${i}`} name={parameterLabel(parameter)} doc={doc(parameter)} share={Math.abs(correlation)} text={correlation > 0 ? "when high" : "when low"} />
        ))}
      </ul>
    </>
  );
}

/** What was off in one of the lost flights, for the parameters that mattered. */
function WorstFlight({ comparison, n, causes }: { comparison: Comparison; n: number; causes: readonly string[] }) {
  const { data: known } = useParameters();
  const given = comparison.parameters[n] ?? {};
  const facts = causes.slice(0, 4).flatMap((name) => {
    const value = given[name];
    const info = known?.find((p) => p.name === name);
    if (value === undefined || !info) return [];
    const text = [value].flat().map((v) => formatQuantity(v, parameterUnit(info), 2)).join(", ");
    return [`${parameterLabel(name).toLowerCase()} ${text}`];
  });
  return facts.length > 0 ? <p className={styles.hint}>In flight {n}, for example: {facts.join("; ")}.</p> : null;
}

function Bar({ name, doc, share, text }: { name: string; doc: string | undefined; share: number; text: string }) {
  return (
    <li {...tip(doc)}>
      <span className="truncate">{name}</span>
      <span className={styles.shareBar}>
        <span style={{ width: `${100 * share}%` }} />
      </span>
      <span className="dim">{text}</span>
    </li>
  );
}
