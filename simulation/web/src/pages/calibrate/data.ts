import { api } from "../../api/client";
import type { CalibrationSpec, VehicleSpec } from "../../api/specs";
import type { HowToRead, LogFile, LogReading } from "../../api/types";
import { navigate } from "../../app/router";
import { invalidate, useLasting, useQuery, type Query } from "../../state/query";
import { confirm, toast } from "../../ui";
import { chooseLog, usePage } from "./page";
import { logId, settingsFrom, type Day } from "./setup/setup";

/** Logs of the workspace, and what can be done with them. */

/** What can be opened; mirrors SUFFIXES in ember_sim/sysid/flightlog.py. */
export const LOG_FILES = [".csv", ".txt", ".tsv", ".dat", ".log", ".bin", ".embr"];

const LIST = "logs";

/** Newest first. */
export const useLogs = (): Query<LogFile[]> => useQuery(LIST, async () => (await api.logs.list()).sort((a, b) => b.modified.localeCompare(a.modified)));

const keyOf = (log: string, how: HowToRead): string => `log:${log}:${JSON.stringify(how)}`;

/** A log the way a calibration will read it. While it is read anew after a correction, the last answer stays. */
export const useReading = (log: string | null, how: HowToRead): Query<LogReading> => useLasting(useQuery(log && keyOf(log, how), () => api.logs.read(log!, how)), log ?? "");

function take({ id }: LogReading, day?: Day): void {
  invalidate(LIST);
  chooseLog(id, day);
  navigate("calibrate");
}

/** Copies a file into the workspace and goes on with it. */
export async function openLog(file: File): Promise<void> {
  usePage.setState({ busy: "reading" });
  try {
    take(await api.logs.upload(file));
  } catch (error) {
    toast.error(`${file.name} could not be read`, error);
  }
  usePage.setState({ busy: null });
}

/** A simulated flight of this vehicle on that day, with a rocket that is a little different. */
export async function flyExample(vehicle: VehicleSpec, day: Day): Promise<void> {
  usePage.setState({ busy: "flying" });
  try {
    take(await api.logs.example({ vehicle, ...day }), day);
  } catch (error) {
    toast.error("The example could not be flown", error, { vehicle });
  }
  usePage.setState({ busy: null });
}

/** Goes on with the log and the settings of an earlier calibration. */
export function repeatCalibration(config: CalibrationSpec): void {
  chooseLog(logId(config.log), settingsFrom(config));
  usePage.setState({ pane: "setup", paneShown: true });
  navigate("calibrate");
}

export async function deleteLog(log: string): Promise<void> {
  if (!(await confirm({ title: `Delete ${log}?`, message: "The file moves to the .trash folder of the workspace. Calibrations made with it are kept.", action: "Delete log", danger: true }))) return;
  try {
    await api.logs.remove(log);
    invalidate(LIST);
    chooseLog(null);
  } catch (error) {
    toast.error(`${log} was not deleted`, error);
  }
}
