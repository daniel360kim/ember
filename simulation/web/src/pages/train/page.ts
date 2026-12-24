import { useMemo } from "react";
import { create } from "zustand";
import { persist } from "zustand/middleware";
import type { FieldError } from "../../api/types";
import { USUAL_NAME, type Origin as FileOrigin } from "../../domain/Presets";
import { complete, shapeOf } from "../../form/schema";
import { useSchemas } from "../../state/catalog";
import { useVehicle } from "../../state/vehicle";
import type { Layout, Watch } from "./gym/GymScene";
import type { Quantity } from "./gym/paint";
import { usualTraining, type TrainingSetup } from "./setup/training";

/** What a setup started from: a training file, an earlier training, or the usual settings. */
export interface Origin extends FileOrigin {
  training: TrainingSetup;
}

export interface Setup {
  training: TrainingSetup;
  origin: Origin;
}

/** Choices on this page that are kept between visits. */
interface Kept {
  /** By vehicle, so that going back and forth between two rockets loses nothing. */
  setups: Record<string, Setup>;
  /** Parts of the setup that somebody has opened or closed. */
  open: Record<string, boolean>;
  layout: Layout;
  watch: Watch;
  /** What the colours of the rockets say. */
  quantity: Quantity;
}

interface PageState extends Kept {
  /** Side pane: what is shown in it, and whether it is there; null for as it suits the window. */
  pane: "setup" | "trainings";
  paneShown: boolean | null;
  /** What the server refused about the setup sent last. */
  refused: FieldError[];
}

export const usePage = create<PageState>()(
  persist(
    (): PageState => ({ setups: {}, open: {}, layout: "grid", watch: "along", quantity: "state", pane: "setup", paneShown: null, refused: [] }),
    { name: "ember-studio.train", version: 1, partialize: ({ setups, open, layout, watch, quantity }): Kept => ({ setups, open, layout, watch, quantity }) },
  ),
);

/** Setups of a vehicle that has no file yet. */
const UNSAVED = "\0unsaved";

const currentKey = (): string => useVehicle.getState().id ?? UNSAVED;

export function setTraining(setup: Setup, training: TrainingSetup): void {
  usePage.setState((s) => ({ setups: { ...s.setups, [currentKey()]: { ...setup, training } }, refused: [] }));
}

/** Starts over from other settings; null for the usual ones. */
export function startFrom(origin: Origin | null): void {
  usePage.setState((s) => {
    const { [currentKey()]: _, ...others } = s.setups;
    return { setups: origin ? { ...others, [currentKey()]: { training: origin.training, origin } } : others, refused: [] };
  });
}

/** The setup for the open vehicle; null until its schema is known. */
export function useSetup(): Setup | null {
  const { data: schemas } = useSchemas();
  const id = useVehicle((s) => s.id);
  const kept = usePage((s) => s.setups[id ?? UNSAVED]);
  return useMemo(() => {
    if (!schemas) return null;
    // An older version of the Studio may have kept it, without the fields that are new since.
    if (kept) return { ...kept, training: withoutVehicle(complete(shapeOf(schemas.training), kept.training) as TrainingSetup) };
    const training = usualTraining(schemas.training);
    return { training, origin: { preset: null, name: USUAL_NAME, training } };
  }, [schemas, kept]);
}

export function withoutVehicle({ vehicle: _, ...training }: TrainingSetup & { vehicle?: unknown }): TrainingSetup {
  return training;
}
