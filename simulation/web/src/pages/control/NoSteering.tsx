import { EmptyState } from "../../ui";
import type { Design } from "./page";

/** Stands for the results of a design that cannot steer. */
export function NoSteering({ design }: { design: Design }) {
  return design.controller.type === "policy" ? <EmptyState title="No policy yet">Choose the training that it comes from.</EmptyState> : <EmptyState title="Nothing moves the nozzle">Choose a controller.</EmptyState>;
}
