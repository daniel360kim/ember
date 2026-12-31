import { Button, toast, type ButtonProps } from "@studio/ui";
import { api } from "../api/client";
import type { Check, Checks } from "../api/types";

/**
 * An override takes a check that is not in order off the list of what is not ready. The station decides what it covers; here it is
 * only set, taken back and shown. It hides nothing: what is overridden stays in sight, with what is wrong.
 */
export const isOverridden = ({ override }: Pick<Check, "override">): boolean => override?.on ?? false;

export async function setOverride(ids: readonly string[], on: boolean): Promise<void> {
  try {
    await api.override(ids, on);
  } catch (error) {
    toast.error(on ? "Not overridden" : "The override is still on", error);
  }
}

/** The names of everything that is overridden, the checks of the station first. */
export const overriddenNames = ({ auto, manual }: Pick<Checks, "auto" | "manual">): string[] => [
  ...auto.filter(isOverridden).map((c) => c.title),
  ...manual.filter((m) => m.overridden).map((m) => m.text),
];

const SHOWN = 4;

/** "Battery, SD card and 2 more" */
export function listed(names: readonly string[]): string {
  const rest = names.length - SHOWN;
  if (rest > 0) return `${names.slice(0, SHOWN).join(", ")} and ${rest} more`;
  return names.length < 2 ? (names[0] ?? "") : `${names.slice(0, -1).join(", ")} and ${names.at(-1)}`;
}

interface OverrideButtonProps extends Omit<ButtonProps, "onClick" | "children"> {
  id: string;
  title: string;
  on: boolean;
  /** Where there is little room. */
  short?: boolean;
}

/** Sets the override of one check, or takes it back. */
export function OverrideButton({ id, title, on, short, ...props }: OverrideButtonProps) {
  return (
    <Button size="sm" variant={on ? "default" : "quiet"} {...props} aria-label={on ? `Remove the override: ${title}` : `Override: ${title}`} onClick={() => void setOverride([id], !on)}>
      {!on ? "Override" : short ? "Undo" : "Remove override"}
    </Button>
  );
}
