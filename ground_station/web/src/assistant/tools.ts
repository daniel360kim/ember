/** The tools of the assistant in words, in the order of ground_station/src/ember_gs/assistant/tools.py. */
const TITLES: Record<string, string> = {
  look: "Look at",
  read_log: "Read the event log",
  watch: "Measure",
  run_tests: "Run self tests",
  move_nozzle: "Move the nozzle",
  hold_servo: "Hold a servo",
  write_gains: "Write gains",
  save_nozzle_servo: "Save a calibration",
  set_zero: "Set zero",
  stow_parachute: "Stow the parachute servo",
  list_flights: "List flights",
  read_flight: "Read a flight",
  list_card: "List the SD card",
  download_log: "Download a log",
  disarm: "Disarm",
  propose_arming: "Ask to arm",
  propose_parachute_test: "Ask to test the parachute servo",
};

export const toolTitle = (name: string): string => TITLES[name] ?? name.replaceAll("_", " ");

/** "part checks" says no more than "checks" where there is only one input. */
export const shortInput = (input: string): string => (/^\w+ [^,]+$/.test(input) ? input.slice(input.indexOf(" ") + 1) : input);

/** Results are often JSON without any space, which nobody can read. */
export function readable(output: string): string {
  if (!/^[[{]/.test(output)) return output;
  try {
    return JSON.stringify(JSON.parse(output), null, 2);
  } catch {
    return output;
  }
}
