import { useState } from "react";
import { equal } from "@studio/lib/equal";
import { Badge, Button, confirm, IconButton, Panel, SaveIcon, TextField, TrashIcon } from "@studio/ui";
import { api, errorMessage } from "@/api/client";
import type { GainsInfo } from "@/api/types";
import { GAINS, gainText, load, nameOf, sameOnBoth, type Axes } from "./edit";
import styles from "./gains.module.css";

interface SetsProps {
  board: Axes | null;
  wanted: Axes | null;
  info: GainsInfo;
}

/** Sets of gains on this computer, because the board forgets its own. */
export function Sets({ board, wanted, info: { sets, defaults } }: SetsProps) {
  const [name, setName] = useState("");
  const [problem, setProblem] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const act = async (what: () => Promise<void>) => {
    setProblem(null);
    setBusy(true);
    try {
      await what();
    } catch (error) {
      setProblem(errorMessage(error));
    }
    setBusy(false);
  };
  const title = name.trim();
  const known = sets.some((s) => s.name === title);
  const save = () => act(async () => {
    if (!wanted || !title) return;
    await api.gains.save(title, wanted);
    setName("");
  });
  const remove = async (set: string) => {
    const sure = await confirm({ title: `Delete “${set}”`, message: "It is deleted on this computer. The board keeps what it has.", action: "Delete", danger: true });
    if (sure) await act(() => api.gains.remove(set));
  };
  const kept = wanted && nameOf(wanted, sets);
  const tuned = wanted && !sameOnBoth(wanted, defaults);
  const note =
    known ? "Replaces the set that has this name now."
    : kept ? `The fields show “${kept}”.`
    : tuned ? "What the fields show is in no set yet."
    : "Saves what the fields under New show.";
  return (
    <Panel title="Sets on this computer" flush className={styles.sets}>
      <p className={styles.forgets}>
        <strong>The board forgets its gains when it is switched off.</strong> Save them here, and write them again after you have switched it on.
      </p>
      <form
        className={styles.save}
        onSubmit={(event) => {
          event.preventDefault();
          void save();
        }}
      >
        <TextField value={name} maxLength={60} placeholder="Name for the new gains" aria-label="Name of the set" onChange={(next) => (setName(next), setProblem(null))} />
        <Button type="submit" icon={SaveIcon} busy={busy} disabled={!wanted || !title}>
          {known ? "Replace" : "Save"}
        </Button>
        <p data-failed={problem !== null || undefined} role={problem ? "alert" : undefined}>
          {problem ?? note}
        </p>
      </form>
      <ul>
        {sets.map((set) => (
          <SetRow key={set.name} title={set.name} note={date(set.saved)} set={set} board={board} wanted={wanted} onRemove={() => void remove(set.name)} />
        ))}
        <SetRow title="First gains of the firmware" note="Not tuned for a rocket" set={{ x: defaults, y: defaults }} board={board} wanted={wanted} />
      </ul>
    </Panel>
  );
}

const date = (iso: string): string => new Date(`${iso}T12:00`).toLocaleDateString("en-US", { day: "numeric", month: "short", year: "numeric" });

interface SetRowProps {
  title: string;
  note: string;
  set: Axes;
  board: Axes | null;
  wanted: Axes | null;
  onRemove?: () => void;
}

function SetRow({ title, note, set: { x, y }, board, wanted, onRemove }: SetRowProps) {
  const is = (axes: Axes | null) => axes !== null && equal(axes.x, x) && equal(axes.y, y);
  const [written, shown] = [is(board), is(wanted)];
  return (
    <li className={styles.set} data-shown={shown || undefined}>
      <div className={styles.setHead}>
        <strong>{title}</strong>
        {written && <Badge tone="ok">On the board</Badge>}
      </div>
      <span className={styles.setNote}>{note}</span>
      <div className={styles.setActions}>
        <Button size="sm" disabled={!board || shown} onClick={() => board && load(board, { x, y })}>
          {shown ? "Loaded" : "Load"}
        </Button>
        {onRemove && <IconButton icon={TrashIcon} label={`Delete ${title}`} size="sm" onClick={onRemove} />}
      </div>
      <table>
        <tbody>
          {(equal(x, y) ? ([["X, Y", x]] as const) : ([["X", x], ["Y", y]] as const)).map(([axis, gains]) => (
            <tr key={axis}>
              <th scope="row">{axis}</th>
              {GAINS.map((name) => (
                <td key={name}>
                  {name} <span className="num">{gainText(gains[name])}</span>
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </li>
  );
}
