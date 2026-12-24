import type { ComponentType } from "react";
import type { PageId } from "../app/router";
import { AeroIcon, ControlIcon, DesignIcon, FlyIcon, OverviewIcon, RunsIcon, TrainIcon, type Icon } from "../ui/icons";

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
];

/** Whether a page exists, before offering a link to it. */
export const hasPage = (id: PageId): boolean => PAGES.some((page) => page.id === id);
