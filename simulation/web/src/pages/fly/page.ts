import { useMemo } from "react";
import { create } from "zustand";
import { persist } from "zustand/middleware";
import type { FieldError } from "../../api/types";
import { isSteered } from "../../domain/controllers";
import { USUAL_NAME, type Origin as FileOrigin } from "../../domain/Presets";
import { complete, shapeOf } from "../../form/schema";
import { useSchemas } from "../../state/catalog";
import { useVehicle } from "../../state/vehicle";
import { FIRST_CHARTS, type Span } from "./replay/charts";
import { defaultMission, type Mission } from "./setup/mission";

/** What a setup started from: a mission file, an earlier flight, or the usual settings for the vehicle. */
export interface Origin extends FileOrigin {
  mission: Mission;
}

export interface Setup {
  mission: Mission;
  origin: Origin;
}

/** Where the replay is watched from. */
export type CameraMode = "follow" | "pad" | "onboard" | "free";

/** What is looked at before the launch: the rocket on the pad, or the path it will take. */
export type PadView = "rocket" | "path";

/** Choices on this page that are kept between visits. */
interface Kept {
  /** By vehicle, so that going back and forth between two rockets loses nothing. */
  setups: Record<string, Setup>;
  /** Parts of the setup that somebody has opened or closed. */
  open: Record<string, boolean>;
  /** Channels with a chart, for steered flights and for others. */
  charts: { steered: string[]; passive: string[] };
  camera: CameraMode;
  padView: PadView;
  /** Channel that colours the path. */
  colour: string;
}

interface PageState extends Kept {
  /** Side pane: what is shown in it, and whether it is there; null for as it suits the window. */
  pane: "setup" | "flights";
  paneShown: boolean | null;
  /** Part of a flight on screen; null for the one that suits the flight. */
  span: Span | null;
  /** What the server refused about the setup sent last. */
  refused: FieldError[];
  /** A flight started here, which plays by itself as soon as it can be seen. */
  fresh: string | null;
  /** By the id of a flight started here: the flight that was on screen then. */
  before: Record<string, string>;
}

export const usePage = create<PageState>()(
  persist(
    (): PageState => ({ setups: {}, open: {}, charts: FIRST_CHARTS, camera: "follow", padView: "rocket", colour: "speed", pane: "setup", paneShown: null, span: null, refused: [], fresh: null, before: {} }),
    { name: "ember-studio.fly", version: 1, partialize: ({ setups, open, charts, camera, padView, colour }): Kept => ({ setups, open, charts, camera, padView, colour }) },
  ),
);

/** Setups of a vehicle that has no file yet. */
const UNSAVED = "\0unsaved";

const currentKey = (): string => useVehicle.getState().id ?? UNSAVED;

export function setMission(setup: Setup, mission: Mission): void {
  usePage.setState((s) => ({ setups: { ...s.setups, [currentKey()]: { ...setup, mission } }, refused: [] }));
}

/** A name is for one run. Whatever has been changed since that one was started stays. */
export function forgetName(name: string): void {
  const setup = usePage.getState().setups[currentKey()];
  if (setup?.mission.name === name) setMission(setup, { ...setup.mission, name: "" });
}

/** Starts over from other settings; null for the usual ones. */
export function startFrom(origin: Origin | null): void {
  usePage.setState((s) => {
    const { [currentKey()]: _, ...others } = s.setups;
    return { setups: origin ? { ...others, [currentKey()]: { mission: origin.mission, origin } } : others, refused: [] };
  });
}

/** The setup for the open vehicle; null until its schema is known. */
export function useSetup(): Setup | null {
  const { data: schemas } = useSchemas();
  const vehicle = useVehicle((s) => s.draft);
  const id = useVehicle((s) => s.id);
  const length = useVehicle((s) => s.analysis?.length ?? null);
  const kept = usePage((s) => s.setups[id ?? UNSAVED]);
  const steered = vehicle !== null && isSteered(vehicle);
  return useMemo(() => {
    if (!schemas || !vehicle) return null;
    // An older version of the Studio may have kept it, without the fields that are new since.
    if (kept) return { ...kept, mission: { ...kept.mission, ...withoutVehicle(complete(shapeOf(schemas.mission), kept.mission) as Mission & { vehicle?: unknown }) } };
    const mission = defaultMission(schemas.mission, vehicle, length);
    return { mission, origin: { preset: null, name: USUAL_NAME, mission } };
  }, [schemas, kept, id, steered, vehicle === null, length]);
}

export function withoutVehicle({ vehicle: _, ...mission }: Mission & { vehicle?: unknown }): Mission {
  return mission;
}
