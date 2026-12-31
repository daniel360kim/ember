import type { ComponentType } from "react";
import { FlyIcon, GimbalIcon, LinkIcon, RunsIcon, SlidersIcon, SuccessIcon, type Icon } from "@studio/ui/icons";
import type { PageId } from "../app/router";

export interface PageEntry {
  id: PageId;
  label: string;
  /** Extra words to find it by in the command palette. */
  keywords: string;
  icon: Icon;
  /** The page is downloaded when it is first opened. Its module exports the component as default. */
  load: () => Promise<{ default: ComponentType }>;
}

/** Every page, in the order of the navigation. */
export const PAGES: PageEntry[] = [
  { id: "flight", label: "Flight", keywords: "altitude launch home", icon: FlyIcon, load: () => import("./flight") },
  { id: "preflight", label: "Preflight", keywords: "checks self test checklist arm", icon: SuccessIcon, load: () => import("./preflight") },
  { id: "servos", label: "Servos", keywords: "nozzle gimbal parachute calibration steering", icon: GimbalIcon, load: () => import("./servos") },
  { id: "gains", label: "Gains", keywords: "controller pid", icon: SlidersIcon, load: () => import("./gains") },
  { id: "flights", label: "Flights", keywords: "recordings logs card replay", icon: RunsIcon, load: () => import("./flights") },
  { id: "link", label: "Link", keywords: "frames events errors radio", icon: LinkIcon, load: () => import("./link") },
];
