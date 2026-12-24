import { useState, type KeyboardEvent } from "react";
import type { AeroSolution } from "../../api/types";
import { cx } from "../../lib/dom";
import { formatNumber, sentence } from "../../lib/format";
import { Notice, Segmented, tip } from "../../ui";
import styles from "./aero.module.css";
import { conditionsOf, failuresByReason, isStraight, neighbour, solutionAt } from "./conditions";
import { DEG } from "./curves";
import type { FlowRun } from "./data";

/** What the arrow keys mean when the table lies down. */
const TURNED: Record<string, string> = { ArrowRight: "ArrowDown", ArrowLeft: "ArrowUp", ArrowDown: "ArrowRight", ArrowUp: "ArrowLeft" };

interface ConditionTableProps {
  run: FlowRun;
  /** The run is still at work, so what is missing may yet come. */
  active: boolean;
  selected: AeroSolution | null;
  onSelect: (n: number) => void;
}

/** Every condition of a run; a click or the arrow keys show its solution. */
export function ConditionTable({ run, active, selected, onSelect }: ConditionTableProps) {
  const [turned, setTurned] = useState<number | null>(null);
  if (!run.found) return null;
  const { solutions, failures } = run.found;
  const table = conditionsOf(run.found);
  // A solution of straight flight stands in the table of every roll angle, so it does not say which one is open.
  const phi = selected && !isStraight(selected) ? selected.phi * DEG : (turned ?? table.phis[0] ?? 0);
  const select = (n: number) => {
    setTurned(phi);
    onSelect(n);
  };
  // Mach numbers go down and angles across. With a single angle they lie down, to take a line instead of a column.
  const lying = table.alphas.length === 1 && table.machs.length > 1;
  const names = { mach: (v: number) => formatNumber(v), alpha: (v: number) => `${formatNumber(v)}°` };
  const [rows, columns] = lying ? [table.alphas, table.machs] : [table.machs, table.alphas];
  const [rowName, columnName] = lying ? [names.alpha, names.mach] : [names.mach, names.alpha];

  const onKeyDown = (event: KeyboardEvent<HTMLTableElement>) => {
    const next = selected && neighbour(table, solutions, selected, phi, lying ? (TURNED[event.key] ?? event.key) : event.key);
    if (!next) return;
    event.preventDefault();
    select(next.n);
    event.currentTarget.querySelector<HTMLElement>(`[data-n="${next.n}"]`)?.focus();
  };
  const turn = (wanted: number) => {
    setTurned(wanted);
    const same = selected && solutionAt(solutions, selected.mach, selected.alpha * DEG, wanted);
    const next = same ?? solutions.find((s) => Math.abs(s.phi * DEG - wanted) < 0.06);
    if (next) onSelect(next.n);
  };
  return (
    <div className={styles.conditions}>
      <div>
        <table onKeyDown={onKeyDown}>
          <thead>
            <tr>
              <th scope="col">Mach</th>
              {columns.map((column) => (
                <th key={column} scope="col" className="num">
                  {columnName(column)}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {rows.map((row) => (
              <tr key={row}>
                <th scope="row" className="num">
                  {rowName(row)}
                </th>
                {columns.map((column) => {
                  const [mach, alpha] = lying ? [column, row] : [row, column];
                  return (
                    <td key={column}>
                      <Cell solution={solutionAt(solutions, mach, alpha, phi)} active={active} current={selected} name={`Mach ${names.mach(mach)}, ${names.alpha(alpha)}`} onSelect={select} />
                    </td>
                  );
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {table.phis.length > 1 && (
        <label className={styles.roll}>
          Roll angle
          <Segmented size="sm" label="Roll angle" options={table.phis.map((p) => ({ value: p, label: `${formatNumber(p)}°` }))} value={table.phis.find((p) => Math.abs(p - phi) < 0.06) ?? phi} onChange={turn} />
        </label>
      )}
      {failuresByReason(failures).map(({ reason, where }) => (
        <Notice key={reason} tone="danger">
          {where} could not be solved. {sentence(reason)}
        </Notice>
      ))}
    </div>
  );
}

interface CellProps {
  solution: AeroSolution | null;
  active: boolean;
  current: AeroSolution | null;
  name: string;
  onSelect: (n: number) => void;
}

function Cell({ solution, active, current, name, onSelect }: CellProps) {
  if (!solution) return <span className={styles.unsolved} {...tip(`${name}: ${active ? "not solved yet" : "not solved"}`)} />;
  const failed = solution.converged === false;
  const doubtful = failed || solution.warnings.length > 0;
  const chosen = solution.n === current?.n;
  return (
    <button
      type="button"
      data-n={solution.n}
      aria-label={`${name}${failed ? ", not converged" : doubtful ? ", with warnings" : ""}`}
      aria-pressed={chosen}
      tabIndex={chosen || (!current && solution.n === 0) ? 0 : -1}
      className={cx(styles.solved, failed && styles.failed)}
      onClick={() => onSelect(solution.n)}
      {...tip(failed ? "Not converged" : doubtful ? `${solution.warnings.length === 1 ? "A warning" : `${solution.warnings.length} warnings`}` : undefined)}
    >
      {doubtful && <span className={styles.doubt} />}
    </button>
  );
}
