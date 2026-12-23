import { api, type ExportFormat } from "../../api/client";
import { download, slug } from "../../lib/dom";
import { useVehicle, vehicle } from "../../state/vehicle";
import { confirm, toast } from "../../ui";

export const EXPORTS: { format: ExportFormat; label: string }[] = [
  { format: "yaml", label: "Vehicle file, .yaml" },
  { format: "ork", label: "OpenRocket design, .ork" },
  { format: "step", label: "Every component as a solid, .step" },
  { format: "stl", label: "Outer skin, .stl" },
];

/** Downloads the draft, saved or not, and says what the format had to leave out. */
export async function exportVehicle(format: ExportFormat): Promise<void> {
  const { draft } = useVehicle.getState();
  if (!draft) return;
  const patience = setTimeout(() => toast.info(`Writing ${draft.name} as ${format.toUpperCase()}, which takes a moment`), 1500);
  try {
    const { file, notes } = await api.vehicles.export(draft, format);
    download(file, `${slug(draft.name)}.${format}`);
    if (notes.length > 0) {
      await confirm({
        title: format === "ork" ? "What OpenRocket will do differently" : "Left out or simplified",
        message: (
          <ul>
            {notes.map((note) => (
              <li key={note}>{note}</li>
            ))}
          </ul>
        ),
        action: "OK",
      });
    }
  } catch (error) {
    toast.error(`${draft.name} could not be exported as ${format.toUpperCase()}`, error, draft);
  } finally {
    clearTimeout(patience);
  }
}

/** Back to the file on disk; undo brings the edits back. */
export function revertVehicle(): void {
  vehicle.revert();
  toast.info("Back to the saved version", { action: { label: "Undo", run: () => vehicle.undo() } });
}
