import type { CadFinding } from "../../api/types";
import { formatNumber } from "../../lib/format";
import { StatusDot } from "../../ui";
import styles from "./design.module.css";

/** What the importer concluded, and how sure it is. */
export function CadFindings({ findings }: { findings: readonly CadFinding[] }) {
  return (
    <ul className={styles.findings}>
      {findings.map((f, i) => (
        <li key={i}>
          <span className="section">{f.topic === findings[i - 1]?.topic ? "" : f.topic}</span>
          <span>{f.text}</span>
          {f.confidence < 0.995 && (
            <StatusDot tone={f.confidence >= 0.9 ? "ok" : f.confidence >= 0.6 ? "warn" : "danger"}>
              <span className="num">{formatNumber(f.confidence * 100, 2)}%</span> sure
            </StatusDot>
          )}
        </li>
      ))}
    </ul>
  );
}
