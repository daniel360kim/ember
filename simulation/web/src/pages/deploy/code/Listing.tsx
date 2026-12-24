import { memo, useCallback, useMemo, useState } from "react";
import { plural } from "../../../lib/format";
import styles from "../deploy.module.css";
import { foldsOf, tokensOf, type Fold } from "./highlight";

/** Source code to read, with its tables of numbers put away until somebody wants to see them. */
export function Listing({ text, label }: { text: string; label: string }) {
  const lines = useMemo(() => text.replace(/\n$/, "").split("\n"), [text]);
  const folds = useMemo(() => new Map(foldsOf(lines).map((fold) => [fold.first, fold])), [lines]);
  const [open, setOpen] = useState<ReadonlySet<number>>(new Set());
  const toggle = useCallback((first: number) => {
    setOpen((before) => {
      const after = new Set(before);
      if (!after.delete(first)) after.add(first);
      return after;
    });
  }, []);
  const shown = [];
  for (let i = 0; i < lines.length; i++) {
    const fold = folds.get(i);
    shown.push(<Line key={i} number={i + 1} text={lines[i]!} fold={fold} open={open.has(i)} onToggle={toggle} />);
    if (fold && !open.has(i)) i = fold.last;
  }
  return (
    <div className={styles.listing} role="region" aria-label={label} tabIndex={0}>
      <table>
        <tbody>{shown}</tbody>
      </table>
    </div>
  );
}

interface LineProps {
  number: number;
  text: string;
  /** The table that begins here. */
  fold?: Fold;
  open: boolean;
  onToggle: (first: number) => void;
}

const Line = memo(function Line({ number, text, fold, open, onToggle }: LineProps) {
  return (
    <tr>
      <td className={styles.lineNumber}>{number}</td>
      <td>
        <Code text={text} />
        {fold && (
          <>
            <button type="button" className={styles.fold} aria-expanded={open} onClick={() => onToggle(fold.first)}>
              {open ? "hide" : plural(fold.count, "number")}
            </button>
            {!open && "};"}
          </>
        )}
      </td>
    </tr>
  );
});

/** A line of C++ in its colours. */
export const Code = ({ text }: { text: string }) => tokensOf(text).map(({ kind, text: piece }, i) => (kind === "plain" ? piece : <span key={i} data-token={kind}>{piece}</span>));
