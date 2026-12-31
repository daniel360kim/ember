import { useState } from "react";
import { plural } from "@studio/lib/format";
import { Button, confirm, Dialog, DownloadIcon, Field, PencilIcon, TableIcon, TextField, toast, TrashIcon, type MenuEntry } from "@studio/ui";
import { api, errorMessage } from "@/api/client";
import type { FlightInfo } from "@/api/types";
import styles from "./flights.module.css";
import { isUnreadable, whenInText } from "./words";

/** The server names the file. */
function save(url: string): void {
  const link = document.createElement("a");
  link.href = url;
  link.download = "";
  link.click();
}

/** What can be done with a file, in the list and where it is open. */
export function flightMenu(flight: FlightInfo, onRename: () => void, onRemove: () => void): MenuEntry[] {
  return [
    { label: "Rename", icon: PencilIcon, onSelect: onRename },
    { label: "Download the file", icon: DownloadIcon, onSelect: () => save(api.flights.fileUrl(flight.id)) },
    { label: "Download a table (CSV)", icon: TableIcon, disabled: isUnreadable(flight), onSelect: () => save(api.flights.csvUrl(flight.id)) },
    "separator",
    { label: "Delete", icon: TrashIcon, danger: true, onSelect: onRemove },
  ];
}

/** Asks first. Resolves to whether something was deleted. */
export async function removeFlights(flights: readonly FlightInfo[]): Promise<boolean> {
  const [one] = flights;
  if (!one) return false;
  const many = flights.length > 1;
  const kind = one.kind === "sd" ? "log" : "recording";
  const agreed = await confirm({
    title: many ? `Delete ${flights.length} flights?` : `Delete "${one.name}"?`,
    message: (
      <>
        {many ? `${plural(flights.length, "file")} with their notes are` : `The ${kind} of ${whenInText(one.created)} and its notes are`} deleted from this computer. This
        cannot be undone.
        {flights.some((f) => f.kind === "sd") && " What is on the SD card stays there."}
      </>
    ),
    action: "Delete", danger: true,
  });
  if (!agreed) return false;
  let removed = false;
  for (const flight of flights) {
    try {
      await api.flights.remove(flight.id);
      removed = true;
    } catch (error) {
      toast.error(`"${flight.name}" was not deleted`, error);
    }
  }
  return removed;
}

interface RenameProps {
  flight: FlightInfo;
  onRenamed: () => void;
  onClose: () => void;
}

export function Rename({ flight, onRenamed, onClose }: RenameProps) {
  const [name, setName] = useState(flight.name);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const save = async () => {
    setBusy(true);
    try {
      await api.flights.change(flight.id, { name });
      onRenamed();
      onClose();
    } catch (e) {
      setError(errorMessage(e));
      setBusy(false);
    }
  };
  return (
    <Dialog
      title="Rename" width={420} onClose={onClose}
      footer={
        <>
          <Button variant="quiet" onClick={onClose}>
            Cancel
          </Button>
          <Button type="submit" form="rename" busy={busy}>
            Rename
          </Button>
        </>
      }
    >
      <form
        id="rename" className={styles.rename}
        onSubmit={(event) => {
          event.preventDefault();
          void save();
        }}
      >
        <Field label="Name" help="Leave it empty to get the first name back." error={error}>
          {(id) => <TextField id={id} data-autofocus value={name} maxLength={120} onChange={setName} onFocus={(event) => event.currentTarget.select()} />}
        </Field>
      </form>
    </Dialog>
  );
}
