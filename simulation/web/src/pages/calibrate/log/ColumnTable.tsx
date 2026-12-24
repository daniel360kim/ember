import type { HowToRead, LogReading } from "../../../api/types";
import { cx } from "../../../lib/dom";
import { plural } from "../../../lib/format";
import { Checkbox, ResetIcon, IconButton, Select, tip } from "../../../ui";
import styles from "../calibrate.module.css";
import { assign, columnRows, hasDirection, quantityOptions, rescale, unitChoice, unitOptions, type ColumnRow } from "./columns";

interface ColumnTableProps {
  log: LogReading;
  how: HowToRead;
  onChange: (how: HowToRead) => void;
}

/** What each column of the file is taken for, to be corrected. */
export function ColumnTable({ log, how, onChange }: ColumnTableProps) {
  const rows = columnRows(log, how);
  const used = rows.filter((r) => r.quantity !== null).length;
  const corrected = Object.keys(how.columns).length > 0;
  return (
    <section className={styles.columns} aria-label="Columns of the file">
      <header>
        <h3 className="section">Columns</h3>
        <span className="dim">
          {used} of {plural(rows.length, "column")} used
        </span>
        {corrected && <IconButton icon={ResetIcon} label="Back to what was recognised" size="sm" onClick={() => onChange({ ...how, columns: {}, scales: {} })} />}
      </header>
      <div className={styles.columnScroll}>
        <table>
          <thead>
            <tr>
              <th scope="col">In the file</th>
              <th scope="col">First values</th>
              <th scope="col">Is</th>
              <th scope="col">In</th>
              <th scope="col">Reversed</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((row) => (
              <Row key={row.title} row={row} log={log} how={how} onChange={onChange} />
            ))}
          </tbody>
        </table>
      </div>
    </section>
  );
}

function Row({ row, log, how, onChange }: ColumnTableProps & { row: ColumnRow }) {
  const { title, first, quantity, scale } = row;
  const flip = Math.sign(scale) || 1;
  const units = unitOptions(row);
  return (
    <tr data-unused={quantity === null || undefined}>
      <th scope="row" className="truncate" {...tip(title)}>
        {title}
      </th>
      <td className={cx("num truncate", styles.firstValues)}>{first.join("  ")}</td>
      <td>
        <Select size="sm" aria-label={`What ${title} is`} options={quantityOptions(log.quantities, quantity)} value={quantity ?? ""} onChange={(next) => onChange(assign(log, how, title, next || null))} />
      </td>
      <td>{quantity && units.length > 1 && <Select size="sm" aria-label={`Unit of ${title}`} options={units} value={unitChoice(row)} onChange={(next) => onChange(rescale(log, how, quantity, flip * next))} />}</td>
      <td>{quantity && hasDirection(quantity) && <Checkbox hideLabel label={`${title} points the other way`} checked={flip < 0} onChange={(on) => onChange(rescale(log, how, quantity, (on ? -1 : 1) * Math.abs(scale)))} />}</td>
    </tr>
  );
}
