import { useId, useState, type KeyboardEvent, type ReactNode } from "react";
import { cx } from "@studio/lib/dom";
import { Button, NumberField, toast, WarningIcon } from "@studio/ui";
import type { CommandResult, Mount, MountKind } from "@/api/types";
import { CommandButton } from "@/live";
import { useServos } from "./hooks";
import { MountDrawing } from "./MountDrawing";
import styles from "./mount.module.css";

const KINDS: { kind: MountKind; name: string; j6: string; j7: string; limit: string }[] = [
  { kind: "xy", name: "X/Y", j6: "pushes the nozzle towards +X and −X.", j7: "pushes it towards +Y and −Y.", limit: "The limit holds on each axis: a square." },
  { kind: "polar", name: "Polar", j6: "turns the whole tilt mechanism about the long axis.", j7: "tilts the nozzle in that plane, to both sides.", limit: "The limit holds in every direction: a circle." },
];

/** What is usual for a mount, deg and deg/s, to start from when another one is picked. */
const USUAL: Record<MountKind, Pick<Mount, "limit" | "turn">> = { xy: { limit: 5, turn: 400 }, polar: { limit: 5, turn: 400 } };

/** One line once it is settled, and everything about it before that or on request. */
export function MountPanel() {
  const { mount, storable } = useServos();
  const [open, setOpen] = useState(false);
  const { kind, limit, turn, saved } = mount;
  if (storable && (open || !saved)) return <MountChoice key={`${kind} ${limit} ${turn}`} mount={mount} onClose={saved ? () => setOpen(false) : null} />;
  return (
    <section className={styles.line} aria-label="Nozzle mount">
      <MountDrawing kind={kind} size={34} />
      <h2 className="section">Nozzle mount</h2>
      <strong>{KINDS.find((k) => k.kind === kind)!.name}</strong>
      <span className="num">
        {kind === "xy" ? "±" : ""}
        {limit}°{kind === "xy" ? " on each axis" : " in every direction"}
        {kind === "polar" && `, J6 turns ${turn}°/s`}
      </span>
      <span className={cx("truncate", styles.remark)}>
        {!storable ? "The only mount this firmware knows." : kind === "polar" ? "Steers later than X/Y. Fly it in Ember Studio first." : ""}
      </span>
      {storable && (
        <Button size="sm" onClick={() => setOpen(true)}>
          Change
        </Button>
      )}
    </section>
  );
}

/** Telling the board what the nozzle hangs in. */
function MountChoice({ mount, onClose }: { mount: Mount; onClose: (() => void) | null }) {
  const [wanted, setWanted] = useState({ kind: mount.kind, limit: mount.limit, turn: mount.turn });
  const changed = !mount.saved || wanted.kind !== mount.kind || wanted.limit !== mount.limit || (wanted.kind === "polar" && wanted.turn !== mount.turn);
  const pick = (kind: MountKind) => kind !== wanted.kind && setWanted({ kind, ...(kind === mount.kind ? { limit: mount.limit, turn: mount.turn } : USUAL[kind]) });
  const onResult = ({ ok, message }: CommandResult) => {
    if (!ok) return;
    // It folds up now, and what it has to say would be gone.
    toast.success(message);
    onClose?.();
  };
  const onKeyDown = (event: KeyboardEvent<HTMLElement>) => {
    if (!["ArrowRight", "ArrowLeft", "ArrowDown", "ArrowUp"].includes(event.key)) return;
    event.preventDefault();
    const other = wanted.kind === "xy" ? "polar" : "xy";
    pick(other);
    event.currentTarget.querySelector<HTMLElement>(`[data-kind="${other}"]`)?.focus();
  };
  return (
    <section className={styles.choice} data-missing={!mount.saved || undefined} aria-label="Nozzle mount">
      <header>
        {!mount.saved && <WarningIcon size={18} />}
        <div>
          <h2>{mount.saved ? "Nozzle mount" : "Tell the board which mount the nozzle hangs in"}</h2>
          <p>
            {mount.saved
              ? "The board keeps a calibration for each kind of mount. Changing it centers the nozzle and takes the calibration of the other one."
              : `Nobody has done that yet, so the board assumes ${mount.kind === "xy" ? "X/Y" : "Polar"}. With the wrong mount the rocket steers the wrong way.`}
          </p>
        </div>
        {onClose && (
          <Button size="sm" variant="quiet" onClick={onClose}>
            Close
          </Button>
        )}
      </header>
      <div className={styles.kinds} role="radiogroup" aria-label="Kind of mount" onKeyDown={onKeyDown}>
        {KINDS.map(({ kind, name, j6, j7, limit }) => (
          <button key={kind} type="button" role="radio" data-kind={kind} aria-checked={wanted.kind === kind} tabIndex={wanted.kind === kind ? 0 : -1} className={styles.kind} onClick={() => pick(kind)}>
            <MountDrawing kind={kind} />
            <span className={styles.words}>
              <strong>{name}</strong>
              <span>
                <b className={styles.j6}>J6</b> {j6}
              </span>
              <span>
                <b className={styles.j7}>J7</b> {j7}
              </span>
              <span className="dim">{limit}</span>
            </span>
          </button>
        ))}
      </div>
      <form className={styles.settings} onSubmit={(event) => event.preventDefault()}>
        <Setting label="Limit of the nozzle" help={wanted.kind === "polar" ? "Toward the tilt servo its arm touches the body tube at about 5.7°." : "How far it may go to each side."}>
          {(id) => <NumberField id={id} value={wanted.limit} min={1} max={15} meta={{ unit: "deg" }} onChange={(limit) => limit !== null && setWanted({ ...wanted, limit })} />}
        </Setting>
        {wanted.kind === "polar" && (
          <Setting label="J6 turns" help="Not faster than the servo really does. Measured here: 410 to 430°/s.">
            {(id) => <NumberField id={id} value={wanted.turn} min={30} max={2000} meta={{ unit: "deg/s" }} onChange={(turn) => turn !== null && setWanted({ ...wanted, turn })} />}
          </Setting>
        )}
        <CommandButton name="save_mount" type="submit" variant={changed ? "primary" : "default"} args={wanted} unless={changed ? null : "The board has these numbers"} explain="beside" onResult={onResult}>
          Save
        </CommandButton>
      </form>
      {wanted.kind === "polar" && (
        <p className={styles.calm}>
          J6 has to turn before the nozzle pushes the right way, so a polar mount steers later than X/Y. Many simulated flights with one tip over. Fly this rocket in Ember Studio before you fly it for real.
        </p>
      )}
    </section>
  );
}

function Setting({ label, help, children }: { label: string; help: string; children: (id: string) => ReactNode }) {
  const id = useId();
  return (
    <div className={styles.setting}>
      <label htmlFor={id}>{label}</label>
      {children(id)}
      <p>{help}</p>
    </div>
  );
}
