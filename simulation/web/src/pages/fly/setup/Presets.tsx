import { useState } from "react";
import { api } from "../../../api/client";
import type { MissionSpec } from "../../../api/specs";
import type { MissionSummary } from "../../../api/types";
import { switchVehicle } from "../../../domain/vehicle";
import { invalidate, useQuery } from "../../../state/query";
import { useVehicle } from "../../../state/vehicle";
import { Button, confirm, Dialog, Field, IconButton, Menu, MoreIcon, ResetIcon, SaveIcon, Select, TextField, toast, TrashIcon, type SelectOption } from "../../../ui";
import styles from "../fly.module.css";
import { startFrom, withoutVehicle, type Setup } from "../page";
import { changesText, type Change } from "./changes";
import type { Mission } from "./mission";

const MISSIONS = "missions";

const useMissions = () => useQuery(MISSIONS, api.missions.list);

/** The usual settings, and an earlier flight, in the list of files. No file is called like this. */
const USUAL = "\0usual";
const FLIGHT = "\0flight";

interface PresetsProps {
  setup: Setup;
  /** What was changed since it was loaded. */
  changes: readonly Change[];
}

/** Settings to start from: files of the workspace, and what has been changed about them. */
export function Presets({ setup, changes }: PresetsProps) {
  const { origin } = setup;
  const id = useVehicle((s) => s.id);
  const name = useVehicle((s) => s.draft?.name ?? "");
  const { data: missions } = useMissions();
  const [saving, setSaving] = useState(false);
  const value = origin.preset ?? (origin.name === "Usual settings" ? USUAL : FLIGHT);

  const usable = (missions ?? []).filter((m) => !m.error);
  const option = (m: MissionSummary): SelectOption<string> => ({ value: m.id, label: m.name, hint: (m.flights ?? 1) > 1 ? `${m.flights} flights` : undefined });
  const options: SelectOption<string>[] = [
    { value: USUAL, label: "Usual settings", group: name },
    ...(value === FLIGHT ? [{ value: FLIGHT, label: origin.name, hint: "flown", group: name }] : []),
    ...usable.filter((m) => m.vehicle === null || m.vehicle === id).map((m) => ({ ...option(m), group: name })),
    ...usable.filter((m) => m.vehicle !== null && m.vehicle !== id).map((m) => ({ ...option(m), group: "Other vehicles" })),
  ];
  const description = changes.length === 0 ? missions?.find((m) => m.id === origin.preset)?.description : undefined;
  const choose = (chosen: string) => void (chosen === USUAL ? startFrom(null) : loadMission(missions!.find((m) => m.id === chosen)!));
  return (
    <div className={styles.presets}>
      <div className={styles.presetRow}>
        <Select options={options} value={value} onChange={choose} aria-label="Settings to start from" searchable={options.length > 8} />
        <Menu
          align="end"
          trigger={<IconButton icon={MoreIcon} label="Save and manage settings" />}
          items={[
            { label: origin.preset ? `Save into ${origin.name}` : "Save into the file", icon: SaveIcon, disabled: !origin.preset || changes.length === 0, onSelect: () => void saveMission(setup) },
            { label: "Save as a new file", icon: SaveIcon, onSelect: () => setSaving(true) },
            "separator",
            { label: "Delete the file", icon: TrashIcon, danger: true, disabled: !origin.preset, onSelect: () => void deleteMission(origin.preset!, origin.name) },
          ]}
        />
      </div>
      {changes.length > 0 ? (
        <p className={styles.changes}>
          <span>Changed: {changesText(changes, 4)}</span>
          <IconButton icon={ResetIcon} label="Undo these changes" size="sm" onClick={() => startFrom(origin)} />
        </p>
      ) : (
        description && <p className={styles.hint}>{description}</p>
      )}
      {saving && <SaveDialog setup={setup} suggestion={origin.preset ? `${origin.name} copy` : `${name} flight`} onClose={() => setSaving(false)} />}
    </div>
  );
}

/** The document as it is stored: with the vehicle by its file, or inline as long as it has none. */
function documentOf(mission: Mission, name: string): MissionSpec {
  const { id, draft } = useVehicle.getState();
  return { ...mission, name, vehicle: id ?? draft! };
}

const keep = ({ id, spec }: { id: string; spec: MissionSpec }) => {
  invalidate(MISSIONS);
  startFrom({ preset: id, name: spec.name, mission: { ...withoutVehicle(spec), name: "" } });
};

/** Opens a mission file. If it is about another vehicle, that is opened first. */
async function loadMission({ id, vehicle, name }: MissionSummary): Promise<void> {
  try {
    const document = await api.missions.get(id);
    if (vehicle !== null) await switchVehicle(vehicle);
    if (vehicle === null || useVehicle.getState().id === vehicle) keep(document); // else somebody wanted to keep the other one
  } catch (error) {
    toast.error(`${name} could not be loaded`, error);
  }
}

async function saveMission({ mission, origin }: Setup): Promise<void> {
  const spec = documentOf(mission, origin.name);
  try {
    keep(await api.missions.save(origin.preset!, spec));
    toast.success(`Saved ${origin.name}`);
  } catch (error) {
    toast.error(`${origin.name} was not saved`, error, spec);
  }
}

async function deleteMission(id: string, name: string): Promise<void> {
  if (!(await confirm({ title: `Delete ${name}?`, message: "The file moves to the .trash folder of the workspace. Flights made with it are kept.", action: "Delete file", danger: true }))) return;
  try {
    await api.missions.remove(id);
    invalidate(MISSIONS);
    startFrom(null);
  } catch (error) {
    toast.error(`${name} was not deleted`, error);
  }
}

function SaveDialog({ setup, suggestion, onClose }: { setup: Setup; suggestion: string; onClose: () => void }) {
  const [name, setName] = useState(suggestion);
  const [busy, setBusy] = useState(false);
  const save = async () => {
    setBusy(true);
    const spec = documentOf(setup.mission, name.trim());
    try {
      keep(await api.missions.create(spec));
      toast.success(`Saved ${name.trim()}`);
      onClose();
    } catch (error) {
      toast.error("The settings were not saved", error, spec);
      setBusy(false);
    }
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
          <Button type="submit" form="save-mission" busy={busy} disabled={!name.trim()}>
            Save
          </Button>
        </>
      }
    >
      <form id="save-mission" onSubmit={(event) => (event.preventDefault(), void save())}>
        <Field label="Name" help="Becomes a file in configs/missions, which the command line can fly as well.">
          {(id) => <TextField id={id} data-autofocus value={name} onChange={setName} onFocus={(event) => event.currentTarget.select()} />}
        </Field>
      </form>
    </Dialog>
  );
}
