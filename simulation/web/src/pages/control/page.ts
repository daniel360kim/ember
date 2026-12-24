import { useMemo } from "react";
import { create } from "zustand";
import { persist } from "zustand/middleware";
import type { EstimatorSpec } from "../../api/specs";
import type { ControllerSpec, FieldError, JsonSchema } from "../../api/types";
import { USUAL_NAME, type Origin as FileOrigin } from "../../domain/Presets";
import { complete, emptyValue, modelShape } from "../../form/schema";
import { useSchemas } from "../../state/catalog";
import { useVehicle } from "../../state/vehicle";
import { FIRST_COMPARISON, type CompareSettings } from "./compare/entrants";
import { FIRST_CONDITIONS, type Conditions } from "./conditions";
import { FIRST_KICK, type Kick } from "./trial/kick";
import { FIRST_TUNING, type TuneSettings } from "./tune/tuning";

/** The controller being worked on, and the filter that tells it the attitude. */
export interface Design {
  controller: ControllerSpec;
  estimator: EstimatorSpec;
}

/** What a design started from: a file, the result of a run, or the usual gains. */
export interface Origin extends FileOrigin {
  design: Design;
}

export interface Setup {
  design: Design;
  origin: Origin;
}

/** Choices on this page that are kept between visits. */
interface Kept {
  /** By vehicle, so that going back and forth between two rockets loses nothing. */
  setups: Record<string, Setup>;
  /** Parts of the side pane that somebody has opened or closed. */
  open: Record<string, boolean>;
  kick: Kick;
  /** Calibration whose rocket the quick flights are made with; null for the one of the file. */
  calibration: string | null;
  /** Shared by all jobs. */
  conditions: Conditions;
  tuning: TuneSettings;
  comparing: CompareSettings;
}

interface PageState extends Kept {
  /** Instant of the burn looked at closely, s; null for the worst one. */
  time: number | null;
  /** Whether the side pane is there; null for as it suits the window. */
  paneShown: boolean | null;
  /** What the server refused about the last job, by path. */
  refused: FieldError[];
  /** Trials that take too long to be flown with every change but were asked for, by their key. */
  slow: string[];
}

export const usePage = create<PageState>()(
  persist(
    (): PageState => ({ setups: {}, open: {}, kick: FIRST_KICK, calibration: null, conditions: FIRST_CONDITIONS, tuning: FIRST_TUNING, comparing: FIRST_COMPARISON, time: null, paneShown: null, refused: [], slow: [] }),
    { name: "ember-studio.control", version: 1, partialize: ({ setups, open, kick, calibration, conditions, tuning, comparing }): Kept => ({ setups, open, kick, calibration, conditions, tuning, comparing }) },
  ),
);

/** Settings of a vehicle that has no file yet. */
const UNSAVED = "\0unsaved";

const currentKey = (): string => useVehicle.getState().id ?? UNSAVED;

export function setDesign(setup: Setup, design: Design): void {
  usePage.setState((s) => ({ setups: { ...s.setups, [currentKey()]: { ...setup, design } }, refused: [] }));
}

/** Goes on from another design; null for the usual gains. Returns what takes that back. */
export function startFrom(origin: Origin | null): () => void {
  const key = currentKey();
  const before = usePage.getState().setups[key];
  const put = (setup: Setup | undefined) =>
    usePage.setState((s) => {
      const { [key]: _, ...others } = s.setups;
      return { setups: setup ? { ...others, [key]: setup } : others, time: null, refused: [] };
    });
  put(origin ? { design: origin.design, origin } : undefined);
  return () => put(before);
}

/** The PID with the gains and the attitude filter that the flight computer has now. */
const usualDesign = (schema: JsonSchema): Design => ({
  controller: emptyValue(modelShape(schema, "PidSpec")) as ControllerSpec,
  estimator: { ...(emptyValue(modelShape(schema, "EstimatorSpec")) as EstimatorSpec), type: "mahony" },
});

/** The design for the open vehicle; null until its schema is known. */
export function useSetup(): Setup | null {
  const { data: schemas } = useSchemas();
  const id = useVehicle((s) => s.id);
  const kept = usePage((s) => s.setups[id ?? UNSAVED]);
  return useMemo(() => {
    if (!schemas) return null;
    if (kept) return { ...kept, design: completed(schemas.mission, kept.design) };
    const design = usualDesign(schemas.mission);
    return { design, origin: { preset: null, name: USUAL_NAME, design } };
  }, [schemas, kept]);
}

/** With the settings that are new since an older version of the Studio has kept it. */
function completed(schema: JsonSchema, { controller, estimator }: Design): Design {
  const whole = complete(modelShape(schema, "MissionSpec"), { controller, estimator }) as Design;
  return { controller: whole.controller, estimator: whole.estimator };
}
