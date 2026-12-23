import { useState } from "react";
import type { VehicleSpec } from "../../api/specs";
import { api } from "../../api/client";
import { refreshVehicles, useVehicles } from "../../state/catalog";
import { useVehicle, vehicle } from "../../state/vehicle";
import { Button, Dialog, Field, TextField, toast } from "../../ui";
import { closeDialog } from "./design";

interface SaveAsDialogProps {
  spec: VehicleSpec;
  /** Called once the copy is open. */
  onSaved: () => void;
}

/** Stores the draft under another name and goes on with that. The file it came from stays as it is on disk. */
export function SaveAsDialog({ spec, onSaved }: SaveAsDialogProps) {
  const { data: vehicles } = useVehicles();
  const [name, setName] = useState(() => `${spec.name.replace(/ copy( \d+)?$/, "")} copy`);
  const [busy, setBusy] = useState(false);
  const clean = name.trim();
  const taken = vehicles?.some((v) => v.name === clean);
  const save = async () => {
    setBusy(true);
    try {
      const { id } = await api.vehicles.create({ ...useVehicle.getState().draft!, name: clean });
      refreshVehicles();
      await vehicle.open(id);
      onSaved();
      toast.success(`Saved as ${clean}`);
      closeDialog();
    } catch (error) {
      toast.error("The copy was not saved", error, spec);
      setBusy(false);
    }
  };
  return (
    <Dialog
      title="Save as"
      width={420}
      onClose={closeDialog}
      footer={
        <>
          <Button variant="quiet" onClick={closeDialog}>
            Cancel
          </Button>
          <Button type="submit" form="save-as" busy={busy} disabled={!clean}>
            Save
          </Button>
        </>
      }
    >
      <form id="save-as" onSubmit={(event) => (event.preventDefault(), void save())}>
        <Field label="Name" help={taken ? "Another vehicle has this name. The file gets a number, and both are kept." : `${spec.name} stays as it was last saved.`}>
          {(id) => <TextField id={id} data-autofocus value={name} onChange={setName} onFocus={(event) => event.currentTarget.select()} />}
        </Field>
      </form>
    </Dialog>
  );
}
