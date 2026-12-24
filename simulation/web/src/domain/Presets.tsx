import { useState } from "react";
import type { DocumentFiles } from "../api/client";
import type { VehicleSpec } from "../api/specs";
import type { DocumentSummary, StoredDocument } from "../api/types";
import { invalidate, useQuery } from "../state/query";
import { useVehicle } from "../state/vehicle";
import { Button, confirm, Dialog, Field, IconButton, Menu, MoreIcon, ResetIcon, SaveIcon, Select, TextField, toast, TrashIcon, type SelectOption } from "../ui";
import { changesText, type Change } from "./changes";
import styles from "./presets.module.css";
import { switchVehicle } from "./vehicle";

/** What settings started from. Without a `preset` it is an earlier run, or the usual settings for the vehicle. */
export interface Origin {
  /** Id of a file. */
  preset: string | null;
  name: string;
}

/** Name of the settings that nobody has chosen. */
export const USUAL_NAME = "Usual settings";

/** Settings without their vehicle, which is the open one. */
type Settings<D> = Omit<D, "vehicle">;

interface PresetsProps<S extends DocumentSummary, D extends StoredDocument> {
  files: DocumentFiles<S, D>;
  /** Where the files are, to be read by people. */
  folder: string;
  origin: Origin;
  /** What was changed since then. */
  changes: readonly Change[];
  settings: Settings<D>;
  /** Goes on with the settings of a file, or with the usual ones. */
  onLoad: (file: (Origin & { settings: Settings<D> }) | null) => void;
  /** Goes back to what the settings started from. */
  onUndo: () => void;
  /** What a file is for, next to its name. */
  hint: (file: S) => string | undefined;
  /** What was done with the settings of an earlier run: "flown". */
  done: string;
  /** Completes the name of a new file: "Atlas" and "flight". */
  noun: string;
}

/** The usual settings, and those of an earlier run, in the list of files. No file is called like this. */
const USUAL = "\0usual";
const EARLIER = "\0earlier";

/** Settings to start from: files of the workspace, and what has been changed about them. */
export function Presets<S extends DocumentSummary, D extends StoredDocument>(props: PresetsProps<S, D>) {
  const { files, folder, origin, changes, settings, onLoad, onUndo, hint, done, noun } = props;
  const id = useVehicle((s) => s.id);
  const vehicle = useVehicle((s) => s.draft?.name ?? "");
  const { data: listed } = useQuery(folder, files.list);
  const [saving, setSaving] = useState(false);
  const value = origin.preset ?? (origin.name === USUAL_NAME ? USUAL : EARLIER);

  const usable = (listed ?? []).filter((f) => !f.error);
  const option = (f: S): SelectOption<string> => ({ value: f.id, label: f.name, hint: hint(f) });
  const options: SelectOption<string>[] = [
    { value: USUAL, label: USUAL_NAME, group: vehicle },
    ...(value === EARLIER ? [{ value: EARLIER, label: origin.name, hint: done, group: vehicle }] : []),
    ...usable.filter((f) => f.vehicle === null || f.vehicle === id).map((f) => ({ ...option(f), group: vehicle })),
    ...usable.filter((f) => f.vehicle !== null && f.vehicle !== id).map((f) => ({ ...option(f), group: "Other vehicles" })),
  ];
  const description = changes.length === 0 ? listed?.find((f) => f.id === origin.preset)?.description : undefined;

  const keep = (document: { id: string; spec: D }) => {
    invalidate(folder);
    const { vehicle: _, ...rest } = document.spec;
    onLoad({ preset: document.id, name: document.spec.name, settings: rest });
  };
  /** Opens a file. If it is about another vehicle, that is opened first. */
  const load = async (file: S) => {
    try {
      const document = await files.get(file.id);
      if (file.vehicle !== null) await switchVehicle(file.vehicle);
      if (file.vehicle === null || useVehicle.getState().id === file.vehicle) keep(document); // else somebody wanted to keep the other one
    } catch (error) {
      toast.error(`${file.name} could not be loaded`, error);
    }
  };
  const save = async () => {
    const document = stored<D>(settings, origin.name);
    try {
      keep(await files.save(origin.preset!, document));
      toast.success(`Saved ${origin.name}`);
    } catch (error) {
      toast.error(`${origin.name} was not saved`, error, document);
    }
  };
  const remove = async () => {
    if (!(await confirm({ title: `Delete ${origin.name}?`, message: "The file moves to the .trash folder of the workspace. Runs made with it are kept.", action: "Delete file", danger: true }))) return;
    try {
      await files.remove(origin.preset!);
      invalidate(folder);
      onLoad(null);
    } catch (error) {
      toast.error(`${origin.name} was not deleted`, error);
    }
  };
  const create = async (name: string) => {
    const document = stored<D>(settings, name);
    try {
      keep(await files.create(document));
      toast.success(`Saved ${name}`);
      setSaving(false);
    } catch (error) {
      toast.error("The settings were not saved", error, document);
    }
  };
  return (
    <div className={styles.presets}>
      <div className={styles.row}>
        <Select options={options} value={value} onChange={(chosen) => (chosen === USUAL ? onLoad(null) : void load(listed!.find((f) => f.id === chosen)!))} aria-label="Settings to start from" searchable={options.length > 8} />
        <Menu
          align="end"
          trigger={<IconButton icon={MoreIcon} label="Save and manage settings" />}
          items={[
            { label: origin.preset ? `Save into ${origin.name}` : "Save into the file", icon: SaveIcon, disabled: !origin.preset || changes.length === 0, onSelect: () => void save() },
            { label: "Save as a new file", icon: SaveIcon, onSelect: () => setSaving(true) },
            "separator",
            { label: "Delete the file", icon: TrashIcon, danger: true, disabled: !origin.preset, onSelect: () => void remove() },
          ]}
        />
      </div>
      {changes.length > 0 ? (
        <p className={styles.changes}>
          <span>Changed: {changesText(changes, 4)}</span>
          <IconButton icon={ResetIcon} label="Undo these changes" size="sm" onClick={onUndo} />
        </p>
      ) : (
        description && <p className={styles.description}>{description}</p>
      )}
      {saving && <SaveDialog folder={folder} suggestion={origin.preset ? `${origin.name} copy` : `${vehicle} ${noun}`} onSave={create} onClose={() => setSaving(false)} />}
    </div>
  );
}

/** The document as it is stored: with the vehicle by its file, or inline as long as it has none. */
function stored<D extends StoredDocument>(settings: Settings<D>, name: string): D {
  const { id, draft } = useVehicle.getState();
  return { ...settings, name, vehicle: id ?? (draft as VehicleSpec) } as D;
}

function SaveDialog({ folder, suggestion, onSave, onClose }: { folder: string; suggestion: string; onSave: (name: string) => Promise<void>; onClose: () => void }) {
  const [name, setName] = useState(suggestion);
  const [busy, setBusy] = useState(false);
  const save = async () => {
    setBusy(true);
    await onSave(name.trim());
    setBusy(false);
  };
  return (
    <Dialog
      title="Save the settings"
      width={420}
      onClose={onClose}
      footer={
        <>
          <Button variant="quiet" onClick={onClose}>
            Cancel
          </Button>
          <Button type="submit" form="save-preset" busy={busy} disabled={!name.trim()}>
            Save
          </Button>
        </>
      }
    >
      <form id="save-preset" onSubmit={(event) => (event.preventDefault(), void save())}>
        <Field label="Name" help={`Becomes a file in ${folder}, which the command line can use as well.`}>
          {(id) => <TextField id={id} data-autofocus value={name} onChange={setName} onFocus={(event) => event.currentTarget.select()} />}
        </Field>
      </form>
    </Dialog>
  );
}
