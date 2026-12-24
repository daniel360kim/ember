import { useMemo, useState } from "react";
import type { BatchStatistics } from "../../../api/types";
import { plural } from "../../../lib/format";
import { useParameters } from "../../../state/catalog";
import { Select, tip } from "../../../ui";
import styles from "../fly.module.css";
import { parameterName, questionsOf } from "./batch";

/** Which of the parameters that varied go together with a result. */
export function Influences({ statistics: { influences, count, landed_rate } }: { statistics: Pick<BatchStatistics, "influences" | "count" | "landed_rate"> }) {
  const { data: known } = useParameters();
  const land = landed_rate !== undefined;
  const questions = useMemo(() => questionsOf(influences, land), [influences, land]);
  const [chosen, choose] = useState<string | null>(null);
  const question = questions.find((q) => q.value === chosen) ?? questions[0];
  return (
    <section className={styles.influences}>
      <header>
        <h2 className="section">What drives</h2>
        {question && <Select size="sm" aria-label="Result" options={questions} value={question.value} onChange={choose} />}
      </header>
      {question ? (
        <>
          <ul>
            {influences[question.value]!.map(({ parameter, component, correlation }) => {
              const size = Math.abs(correlation);
              return (
                <li key={`${parameter} ${component}`} {...tip(known?.find((p) => p.name === parameter)?.doc)}>
                  <span className="truncate">{parameterName(parameter, component)}</span>
                  <span className={styles.strength} role="img" aria-label={`Rank correlation ${correlation.toFixed(2)}`}>
                    <span style={{ width: `${100 * size}%` }} />
                  </span>
                  <span className="dim">{question.value === "went_well" ? (correlation > 0 ? "helps" : "hurts") : correlation > 0 ? "raises it" : "lowers it"}</span>
                </li>
              );
            })}
          </ul>
          <p className={styles.footnote}>The longer the bar, the closer the two go together (rank correlation). Weaker effects cannot be told from chance with {plural(count, "flight")}.</p>
        </>
      ) : (
        <p className={styles.nothing}>Nothing stands out from chance. More flights, or wider spreads, would show weaker effects.</p>
      )}
    </section>
  );
}
