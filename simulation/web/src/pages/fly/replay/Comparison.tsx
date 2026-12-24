import type { JsonSchema } from "../../../api/types";
import { changesBetween, changesText } from "../../../domain/changes";
import { cx } from "../../../lib/dom";
import { CloseIcon, IconButton, Readout, ReadoutRow, tip } from "../../../ui";
import type { Compared } from "../data";
import styles from "../fly.module.css";
import { factsOf, type Flown } from "./facts";
import { headlineOf, type Figure } from "./headline";

/** The numbers of one flight. */
export function Headline({ figures }: { figures: readonly Figure[] }) {
  return (
    <div className={styles.headline}>
      <ReadoutRow>
        {figures.map(({ id, label, value, unit, beside, hint, status }) => (
          <Readout key={id} label={label} value={value} unit={unit} delta={beside} hint={hint} status={status} />
        ))}
      </ReadoutRow>
    </div>
  );
}

interface ComparisonProps {
  main: { name: string; color: string; flown: Flown; figures: readonly Figure[] };
  others: readonly Compared[];
  schema: JsonSchema;
  onRemove: (id: string) => void;
}

/** The numbers of several flights below each other, and which settings set them apart from the first. */
export function Comparison({ main, others, schema, onRemove }: ComparisonProps) {
  const rows = [
    { id: "", name: main.name, color: main.color, figures: main.figures, differs: "" },
    ...others.map(({ id, name, color, flown }) => ({ id, name, color, figures: headlineOf(flown, factsOf(flown)), differs: changesText(changesBetween(schema, main.flown.mission, flown.mission)) })),
  ];
  return (
    <div className={styles.comparison}>
      <table>
        <thead>
          <tr>
            <th scope="col">Flight</th>
            {main.figures.map((f) => (
              <th key={f.id} scope="col" className={styles.right} {...tip(f.hint)}>
                {f.label}
              </th>
            ))}
            <th scope="col">Flown with</th>
            <th aria-label="Remove" />
          </tr>
        </thead>
        <tbody>
          {rows.map((row) => (
            <tr key={row.id}>
              <th scope="row">
                <span className={styles.key} style={{ background: row.color }} />
                <span className="truncate" {...tip(row.name)}>{row.name}</span>
              </th>
              {main.figures.map((f) => {
                const own = row.figures.find((g) => g.id === f.id);
                return (
                  <td key={f.id} className={cx("num", styles.right)}>
                    {own?.value ?? "—"} <span className="dim">{own?.unit}</span>
                  </td>
                );
              })}
              <td className={cx("dim truncate", styles.differs)} {...tip(row.differs)}>
                {row.id ? row.differs || "the same settings" : ""}
              </td>
              <td>{row.id && <IconButton icon={CloseIcon} size="sm" label={`Stop comparing with ${row.name}`} onClick={() => onRemove(row.id)} />}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
