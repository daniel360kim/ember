import { useRef, useState, type KeyboardEvent } from "react";
import { ArrowDownIcon, ArrowUpIcon, Button, Checkbox, IconButton, Panel, PencilIcon, PlusIcon, ResetIcon, TextArea, TrashIcon } from "@studio/ui";
import { api, errorMessage } from "@/api/client";
import { OverrideButton } from "@/domain/overrides";
import { useLive } from "@/live";
import styles from "./preflight.module.css";

const NONE: never[] = [];
/** As the station cuts them. */
const LONGEST = 200;

/** What only a person can see. The list is kept on this computer; its ticks belong to one connection. */
export function Checklist() {
  const items = useLive((s) => s.checks.manual) ?? NONE;
  const [editing, setEditing] = useState(false);
  const [problem, setProblem] = useState<string | null>(null);
  const done = items.filter((i) => i.done);
  const tick = async (ids: readonly string[], ticked: boolean) => {
    setProblem(null);
    try {
      for (const id of ids) await api.checklist.tick(id, ticked);
    } catch (error) {
      setProblem(errorMessage(error));
    }
  };
  if (editing) return <Editor items={items.map((i) => i.text)} onClose={() => setEditing(false)} />;
  return (
    <Panel
      title="Your list"
      meta={`${done.length} of ${items.length} done`}
      flush
      className={styles.list}
      actions={
        <>
          {done.length > 0 && <IconButton icon={ResetIcon} label="Take all ticks away" size="sm" onClick={() => void tick(done.map((i) => i.id), false)} />}
          <IconButton icon={PencilIcon} label="Edit the list" size="sm" onClick={() => setEditing(true)} />
        </>
      }
    >
      <ul>
        {items.map(({ id, text, done: ticked, overridden }) => (
          <li key={id} className={styles.row} data-overridden={overridden || undefined}>
            <label className={styles.item} data-done={ticked || undefined}>
              <Checkbox hideLabel label={text} checked={ticked} onChange={(next) => void tick([id], next)} />
              <span>
                {text}
                {overridden && <strong>Overridden</strong>}
              </span>
            </label>
            {!ticked && <OverrideButton id={id} title={text} on={overridden} short />}
          </li>
        ))}
      </ul>
      {items.length === 0 && <p className={styles.listNote}>The list is empty. Write down what you have to look at yourself before every flight.</p>}
      {problem ? (
        <p className={styles.problem} role="alert">
          {problem}
        </p>
      ) : (
        items.length > 0 && <p className={styles.listNote}>Ticks and overrides are cleared when you connect again.</p>
      )}
    </Panel>
  );
}

interface Line {
  key: number;
  text: string;
}

/** The list as fields. Nothing counts before it is saved, so that a slip can be taken back. */
export function Editor({ items, onClose }: { items: readonly string[]; onClose: () => void }) {
  const keys = useRef(items.length);
  const [lines, setLines] = useState<Line[]>(() => items.map((text, key) => ({ key, text })));
  const [added, setAdded] = useState("");
  const [problem, setProblem] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  const rename = (key: number, text: string) => setLines(lines.map((l) => (l.key === key ? { key, text } : l)));
  const move = (from: number, by: -1 | 1) => {
    const to = from + by;
    if (to < 0 || to >= lines.length) return;
    const next = [...lines];
    [next[from], next[to]] = [next[to]!, next[from]!];
    setLines(next);
  };
  const onKey = (event: KeyboardEvent, index: number) => {
    if (event.key === "Enter") {
      event.preventDefault();
      return void save();
    }
    if (!event.altKey || (event.key !== "ArrowUp" && event.key !== "ArrowDown")) return;
    event.preventDefault();
    move(index, event.key === "ArrowUp" ? -1 : 1);
  };
  /** The lines with what stands in the empty field at the end, which is easily forgotten there. */
  const complete = (): Line[] => (added.trim() ? [...lines, { key: keys.current++, text: added.trim() }] : lines);
  const add = () => {
    setLines(complete());
    setAdded("");
  };
  const save = async () => {
    const texts = complete().map((l) => l.text.trim()).filter(Boolean);
    const twice = texts.find((text, i) => texts.indexOf(text) !== i);
    if (twice) return setProblem(`“${twice}” is on the list twice.`);
    setBusy(true);
    try {
      await api.checklist.write(texts);
      onClose();
    } catch (error) {
      setProblem(errorMessage(error));
      setBusy(false);
    }
  };
  return (
    <Panel title="Edit your list" flush className={styles.list}>
      <form
        className={styles.editor}
        onSubmit={(event) => {
          event.preventDefault();
          void save();
        }}
      >
        <ul>
          {lines.map(({ key, text }, i) => (
            <li key={key}>
              <TextArea className={styles.line} rows={2} value={text} maxLength={LONGEST} aria-label={`Item ${i + 1}`} onChange={(next) => rename(key, next)} onKeyDown={(event) => onKey(event, i)} />
              <IconButton icon={ArrowUpIcon} label="Move up" keys="alt+up" size="sm" disabled={i === 0} onClick={() => move(i, -1)} />
              <IconButton icon={ArrowDownIcon} label="Move down" keys="alt+down" size="sm" disabled={i === lines.length - 1} onClick={() => move(i, 1)} />
              <IconButton icon={TrashIcon} label="Delete" size="sm" onClick={() => setLines(lines.filter((l) => l.key !== key))} />
            </li>
          ))}
          <li>
            <TextArea
              className={styles.line} rows={1} value={added} maxLength={LONGEST} placeholder="Something else to look at" aria-label="New item" onChange={setAdded}
              onKeyDown={(event) => {
                if (event.key !== "Enter") return;
                event.preventDefault();
                void (added.trim() ? add() : save());
              }}
            />
            <Button size="sm" icon={PlusIcon} className={styles.add} disabled={!added.trim()} onClick={add}>
              Add
            </Button>
          </li>
        </ul>
        <footer>
          <Button type="submit" busy={busy}>
            Save the list
          </Button>
          <Button variant="quiet" onClick={onClose}>
            Cancel
          </Button>
        </footer>
        <p className={problem ? styles.problem : styles.listNote} role={problem ? "alert" : undefined}>
          {problem ?? "An item with a new text has to be ticked again."}
        </p>
      </form>
    </Panel>
  );
}
