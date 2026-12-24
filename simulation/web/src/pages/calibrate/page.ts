import { create } from "zustand";
import { persist } from "zustand/middleware";
import type { EnvironmentSpec, LaunchSpec } from "../../api/specs";
import type { FieldError, HowToRead } from "../../api/types";

/** What was set for one log. Null stands for what the page proposes. */
export interface LogSettings {
  /** What somebody has corrected about the way it is read. */
  how: HowToRead;
  /** Weather and launch of that day. */
  environment: EnvironmentSpec | null;
  launch: LaunchSpec | null;
  /** What to estimate, as a calibration asks for it. */
  parameters: string[] | null;
  /** Only the flight until then is fitted, s after liftoff; null for all of it. */
  until: number | null;
  /** Weight of what is usual against what the log says. */
  strength: number;
  name: string;
}

export const FIRST_SETTINGS: LogSettings = { how: { columns: {}, scales: {}, time_offset: null }, environment: null, launch: null, parameters: null, until: null, strength: 1, name: "" };

/** Recorded and simulated values next to each other, or what is between them. */
export type ChartMode = "values" | "differences";

/** Choices on this page that are kept between visits. */
interface Kept {
  /** Id of the log being worked on. */
  log: string | null;
  /** By log, because each is about a day of its own. */
  settings: Record<string, LogSettings>;
  /** Parts of the setup that somebody has opened or closed. */
  open: Record<string, boolean>;
  mode: ChartMode;
}

interface PageState extends Kept {
  /** Side pane: what is shown in it, and whether it is there; null for as it suits the window. */
  pane: "setup" | "runs";
  paneShown: boolean | null;
  /** What is being fetched before there is a log to look at. */
  busy: "reading" | "flying" | null;
  /** What the server refused about the last calibration, by path. */
  refused: FieldError[];
}

export const usePage = create<PageState>()(
  persist(
    (): PageState => ({ log: null, settings: {}, open: {}, mode: "values", pane: "setup", paneShown: null, busy: null, refused: [] }),
    { name: "ember-studio.calibrate", version: 1, partialize: ({ log, settings, open, mode }): Kept => ({ log, settings, open, mode }) },
  ),
);

/** Settings of a log. One that was kept by an older version of the Studio may lack some. */
export const settingsOf = (settings: Record<string, LogSettings>, log: string): LogSettings => ({ ...FIRST_SETTINGS, ...settings[log] });

export function changeSettings(log: string, changes: Partial<LogSettings>): void {
  usePage.setState((s) => ({ settings: { ...s.settings, [log]: { ...settingsOf(s.settings, log), ...changes } }, refused: [] }));
}

/** Goes on with another log. `changes`: what is known about its day. */
export function chooseLog(log: string | null, changes?: Partial<LogSettings>): void {
  if (log !== null && changes) changeSettings(log, changes);
  usePage.setState({ log, refused: [] });
}
