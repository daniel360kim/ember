import type { ComponentProps } from "react";
import { Part as FormPart } from "../../../form";
import { usePage } from "../page";

type PartProps = Omit<ComponentProps<typeof FormPart>, "open" | "onToggle"> & { id: string };

/** A part of the setup. It remembers whether it is open. */
export function Part({ id, ...props }: PartProps) {
  const open = usePage((s) => s.open[id]);
  return <FormPart {...props} open={open} onToggle={(next) => usePage.setState((s) => ({ open: { ...s.open, [id]: next } }))} />;
}
