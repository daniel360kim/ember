import { api } from "../../../api/client";
import type { Change } from "../../../domain/changes";
import { Presets as FilePresets } from "../../../domain/Presets";
import { startFrom, type Setup } from "../page";

interface PresetsProps {
  setup: Setup;
  /** What was changed since it was loaded. */
  changes: readonly Change[];
}

/** Mission files to start from. */
export function Presets({ setup: { mission, origin }, changes }: PresetsProps) {
  return (
    <FilePresets
      files={api.missions} folder="configs/missions" noun="flight" done="flown" hint={({ flights }) => ((flights ?? 1) > 1 ? `${flights} flights` : undefined)}
      origin={origin} changes={changes} settings={mission} onUndo={() => startFrom(origin)}
      onLoad={(file) => startFrom(file && { preset: file.preset, name: file.name, mission: { ...file.settings, name: "" } })}
    />
  );
}
