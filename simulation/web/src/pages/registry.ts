import type { ComponentType } from "react";
import type { RunInfo } from "../api/types";
import type { PageId } from "../app/router";
import { runKind } from "../domain/run";
import { AeroIcon, CalibrateIcon, ControlIcon, DeployIcon, DesignIcon, FlyIcon, OverviewIcon, RunsIcon, TrainIcon, type Icon } from "../ui/icons";

export interface PageEntry {
  id: PageId;
  label: string;
  icon: Icon;
  /** The page is downloaded when it is first opened. Its module exports the component as default. */
  load: () => Promise<{ default: ComponentType }>;
}

/** Every page of the application, one line each. The navigation puts them in its own order. */
export const PAGES: PageEntry[] = [
  { id: "overview", label: "Overview", icon: OverviewIcon, load: () => import("./overview") },
  { id: "design", label: "Design", icon: DesignIcon, load: () => import("./design") },
  { id: "aero", label: "Aero", icon: AeroIcon, load: () => import("./aero") },
  { id: "fly", label: "Fly", icon: FlyIcon, load: () => import("./fly") },
  { id: "control", label: "Control", icon: ControlIcon, load: () => import("./control") },
  { id: "train", label: "Train", icon: TrainIcon, load: () => import("./train") },
  { id: "runs", label: "Runs", icon: RunsIcon, load: () => import("./runs") },
  { id: "deploy", label: "Deploy", icon: DeployIcon, load: () => import("./deploy") },
  { id: "calibrate", label: "Calibrate", icon: CalibrateIcon, load: () => import("./calibrate") },
];

/** Whether a page exists, before offering a link to it. */
export const hasPage = (id: PageId): boolean => PAGES.some((page) => page.id === id);

/** Pages that show a run when its id follows theirs in the address. */
const SHOWS_RUNS: readonly PageId[] = ["design", "fly", "control", "train", "aero", "calibrate"];

/** Where a run is shown best; among all runs if no page shows its kind. */
export function pageOf(run: Pick<RunInfo, "kind">): PageId {
  const { page } = runKind(run);
  return page && SHOWS_RUNS.includes(page) && hasPage(page) ? page : "runs";
}
