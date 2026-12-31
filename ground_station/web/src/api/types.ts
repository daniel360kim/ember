/** Everything that crosses the wire between the station (Python) and the browser. Angles in deg, times in s unless a name says otherwise. */

export type Tone = "neutral" | "accent" | "ok" | "warn" | "danger";
export type Source = "serial" | "sim" | "replay";
export type Phase = "IDLE" | "ARMED" | "BOOST" | "COAST" | "APOGEE" | "DESCENT" | "LANDED" | "ERROR";
/** By the connector on the board. `j6` and `j7` move the nozzle; what each of them does depends on the mount. */
export type ServoName = "chute" | "j6" | "j7";
/**
 * "xy": J6 deflects the nozzle in x and J7 in y. "polar": J6 turns the plane in which J7 tilts the nozzle, to both sides.
 * Commands, limits of the controller and telemetry are x and y with both.
 */
export type MountKind = "xy" | "polar";

/* --- live state: one object, sent whole at first and then by the top-level keys that changed --------- */

export interface State {
  link: LinkInfo;
  board: BoardInfo;
  /** Why a command would be refused now, by name; null when it is allowed. */
  can: Record<CommandName, string | null>;
  alerts: Alert[];
  checks: Checks;
  servos: Servos;
  gains: GainsInfo;
  tests: Tests;
  sd: SdCard;
  recording: RecordingInfo | null;
  /** What somebody standing next to the simulated board would see; null with a real one. */
  sim: SimInfo | null;
}

/** The simulated rocket. Its servo linkages are not what the firmware assumes, so that the calibration can be practised. */
export interface SimInfo {
  /** Where the nozzle really is, deg, with the signs of `gimbal`. */
  nozzle: [number, number];
  /** Where the horn of the parachute servo really is, and whether it lets go there. */
  chute: { angle: number; released: boolean };
  /** How far somebody leans it by hand. */
  lean: [number, number];
  battery: boolean;
  card: boolean;
  /** What the nozzle really hangs in, whatever the board has been told. */
  mount: MountKind;
  /** What is broken: a sensor that did not answer when the board started, both repeat their last values, or the battery is not measured. */
  fault: "imu" | "baro" | "frozen" | "gauge" | null;
}

export interface LinkInfo {
  /**
   * closed: nothing connected. waiting: port open, no frame yet. live. stale: no frame for a second.
   * lost: the port has gone and the station keeps trying to open it again.
   */
  status: "closed" | "waiting" | "live" | "stale" | "lost";
  source: Source | null;
  /** "Teensy on COM5", "Simulated board", or the name of the recording. */
  label: string;
  port: string | null;
  error: string | null;
  /** Rows of telemetry per second: 50 over USB. */
  rate: number;
  /** Seconds since the last frame. */
  age: number | null;
  /** Round trip of a ping, ms. */
  rtt: number | null;
  errors: { crc: number; version: number; length: number };
  /** Protocol version that the board speaks. 1: no calibration on the board. */
  protocol: number | null;
  /** Of a replay. */
  progress: { time: number; duration: number } | null;
  /** Of a replay: the recording that is played, also when it is over. */
  flight: string | null;
}

/** What the board says about itself, null before it has said it. Refreshed ten times a second; the tables have every sample. */
export interface BoardInfo {
  /** Session time of the last sample. */
  t: number | null;
  phase: Phase | null;
  /** Session time at which each phase of this flight began, in order. */
  phases: { phase: Phase; t: number }[];
  armed: boolean;
  deployed: boolean;
  sdCard: boolean;
  sensorError: boolean;
  steering: boolean;
  logging: "idle" | "logging" | "no card" | null;
  altitude: number | null;
  /** m/s, from the altitudes of the last half second. */
  climb: number | null;
  /** Highest altitude since connecting, or since arming. */
  highest: number | null;
  tilt: number | null;
  lean: [number, number] | null;
  spin: number | null;
  gyro: [number, number, number] | null;
  /** In g. */
  accel: [number, number, number] | null;
  gimbal: [number, number] | null;
  battery: { volts: number; level: number; state: BatteryState } | null;
  rails: { v6: number; v5: number; v3: number } | null;
  temperature: number | null;
  /** Longest pass of the main loop in the last second, us. */
  loop: number | null;
  /** Seconds since the board started. */
  uptime: number | null;
  /** Restarts seen since connecting. */
  restarts: number;
  /** Whether the gyro has been quiet for two seconds. */
  still: boolean;
  /** In phase ERROR: what is wrong, found out by asking the board, and what to do. */
  problem: { title: string; detail: string } | null;
}

export interface Alert {
  id: string;
  tone: "warn" | "danger";
  title: string;
  detail: string;
}

export type CheckStatus = "ok" | "warn" | "fail" | "busy" | "unknown";

/** unmeasured: the servos have their 6 V, so there is a battery, but its voltage does not reach the board. none: USB only. */
export type BatteryState = "ok" | "low" | "empty" | "unmeasured" | "none";

export interface Check {
  id: string;
  group: string;
  title: string;
  status: CheckStatus;
  /** Measured value with its unit, for the right column. */
  value: string | null;
  /** What it means or what to do. */
  detail: string;
  /** One press that helps. */
  action: { label: string; command?: CommandName; args?: Record<string, unknown>; page?: string } | null;
  /**
   * null: nothing to override. While it is on, the check does not count, but stays in sight. It covers only the problem that it was
   * set for: `on` is false again when something worse or something else is wrong. `refused`: why it cannot be overridden.
   */
  override: { on: boolean; refused: string | null } | null;
}

export interface Checks {
  auto: Check[];
  /** The operator's own list, kept on this computer. Ticks and all overrides are cleared on a new connection. */
  manual: { id: string; text: string; done: boolean; overridden: boolean }[];
  /** These three without what is overridden. */
  fail: number;
  warn: number;
  /** Manual items that are not ticked. */
  open: number;
  /** Everything that is overridden, of both. */
  overridden: number;
}

/** Servo angle = center + sign * ratio * angle of the mount, deg. */
export interface NozzleServo {
  /** Servo angle at which the nozzle is straight; of the rotation servo of a polar mount: tilts in the plane of body x. */
  center: number;
  /** Servo degrees for one degree of the nozzle, or of the rotation. */
  ratio: number;
  sign: 1 | -1;
  /** The servo never goes past these, in tests and in flight. */
  low: number;
  high: number;
  /** Whether the board keeps it, rather than using the defaults of its firmware. */
  saved: boolean;
  /** Whether somebody has measured the numbers. Saving a limit alone also makes the board keep the rest, as they were. */
  calibrated: boolean;
}

export interface ChuteServo {
  stowed: number;
  released: number;
  low: number;
  high: number;
  saved: boolean;
  calibrated: boolean;
}

export interface Mount {
  kind: MountKind;
  /** How far the nozzle may go, deg: on each axis (xy, a square) or in any direction (polar, a circle). */
  limit: number;
  /** deg/s that the rotation servo of a polar mount turns with. */
  turn: number;
  saved: boolean;
  /** Polar: the directions that J6 reaches within its limits, deg from body +x towards +y; [-90, 90] is all of them. Null for xy. */
  range: [number, number] | null;
}

export interface Servos {
  /** "board": read from it. "assumed": this firmware cannot say, these are the constants it was built with by default. */
  known: "board" | "assumed" | "unknown";
  /** Whether the firmware can keep a calibration and knows other mounts. Limits of an older firmware are kept on this computer. */
  storable: boolean;
  mount: Mount;
  j6: NozzleServo;
  j7: NozzleServo;
  chute: ChuteServo;
  /** Which servos stand where `servo_hold` has put them, instead of following the nozzle angle. */
  held: Record<ServoName, boolean>;
  /** Servo angles as commanded now, as far as the station knows. */
  angle: Record<ServoName, number | null>;
  /** Smallest step that the firmware makes, deg. */
  step: number;
  /** The parachute servo is not where it holds the parachute. */
  chuteOpen: boolean;
  /** Seconds for which the parachute servo may still be moved, 0 when locked. */
  chuteUnlocked: number;
  /** The steering check is running: the nozzle follows the lean of the rocket. */
  steering: boolean;
  /** Whether the 6 V rail is up; without a battery servos do not move properly. */
  powered: boolean | null;
}

export interface Gains {
  kp: number;
  ki: number;
  kd: number;
}

export interface GainsInfo {
  /** As read from the board, null before that. */
  x: Gains | null;
  y: Gains | null;
  /** What the firmware starts with. The board forgets changes when it is switched off. */
  defaults: Gains;
  /** What the board had before it was switched off, while it has only the defaults. */
  forgotten: { x: Gains; y: Gains } | null;
  sets: { name: string; x: Gains; y: Gains; saved: string }[];
}

export type Verdict = "pass" | "fail" | "skip" | "running" | "refused" | "lost";

export interface TestInfo {
  id: number;
  name: string;
  /** Plain name and what it tells. */
  title: string;
  about: string;
  group: "Sensors" | "Storage and radio" | "Power" | "Actuators";
  /** Moves or sounds something, and passes whether or not it worked: ask the operator. */
  actuator: boolean;
  verdict: Verdict | null;
  detail: string;
  /** What to do about a failure. */
  help: string;
  /** Session time of the verdict. */
  t: number | null;
  /** For actuators, what the operator said. */
  seen: boolean | null;
}

export interface Tests {
  list: TestInfo[];
  running: number | null;
  queue: number[];
}

export interface SdFile {
  index: number;
  name: string;
  size: number;
  /** Id of the flight it was downloaded to. */
  flight: string | null;
}

export interface SdCard {
  /** Null before the card has been listed. */
  files: SdFile[] | null;
  busy: "listing" | "downloading" | null;
  transfer: { index: number; name: string; received: number; size: number; rate: number } | null;
  error: string | null;
}

export interface RecordingInfo {
  id: string;
  name: string;
  seconds: number;
  bytes: number;
  /** Set when the disk refuses. */
  error: string | null;
}

/* --- live feed, WebSocket /api/live ------------------------------------------------------------------- */

/**
 * JSON text messages are one of these. Binary messages are EMB1 containers with rows of a table: header
 * `Rows`, one f4 array per column, except `t`, which is f8.
 */
export type LiveEvent =
  | { type: "state"; state: Partial<State> }
  /** A new session: forget all rows. */
  | { type: "session"; session: number; started: string }
  | { type: "events"; rows: EventRow[] }
  | { type: "frames"; rows: FrameRow[] }
  | { type: "assistant"; event: AssistantEvent };

/**
 * What a connection gets: `session`, then the whole state, then every row so far, then recent events. Rows of another session are
 * old. `phase` in the table is 0 IDLE, 1 ARMED, 2 BOOST, 3 COAST, 4 APOGEE, 5 DESCENT, 6 LANDED, 7 ERROR. In the row that marks a
 * gap everything but `t` is NaN. While the link is lost `board` keeps what it knew last. A replay that is over becomes "closed" and
 * keeps its label and progress.
 */
export interface Rows {
  table: "fast" | "slow";
  session: number;
}

/** Table "fast", 50 rows a second. A gap in the data is a row of NaN. */
export const FAST = [
  "t", "altitude", "climb", "tilt", "lean_x", "lean_y", "spin", "gyro_x", "gyro_y", "gyro_z", "accel_x", "accel_y", "accel_z", "gimbal_x", "gimbal_y",
  "qx", "qy", "qz", "qw", "phase",
] as const;
/** Table "slow", once a second. */
export const SLOW = ["t", "battery", "v6", "v5", "v3", "temperature", "loop", "board_climb"] as const;
export type FastColumn = (typeof FAST)[number];
export type SlowColumn = (typeof SLOW)[number];

export interface EventRow {
  n: number;
  /** Wall clock, ISO. */
  at: string;
  t: number | null;
  kind: "phase" | "command" | "link" | "alert" | "test" | "app";
  tone: Tone;
  text: string;
  detail: string;
}

export interface FrameRow {
  n: number;
  at: string;
  direction: "in" | "out";
  /** "TELEM_FAST". */
  type: string;
  /** Fields in words. */
  text: string;
  hex: string;
}

/** What the browser sends. Frames come only while `frames` is on. A jog is not acknowledged; end a drag with the command `jog`. */
export type LiveRequest = { frames: boolean } | { jog: [number, number] };

/* --- requests -------------------------------------------------------------------------------------------- */

/**
 * POST /api/command {name, args}. The answer comes when the outcome is known, up to 15 s later.
 *
 * arm {confirm: "ARM"}            disarm {}                      zero {}
 * jog {x, y}                      center {}                      servo_hold {servo, angle}  servo angle, deg
 * chute_unlock {confirm: "DEPLOY"}  chute_lock {}                chute_stow {}
 * deploy_test {confirm: "DEPLOY"}
 * save_servo {servo, center?, ratio?, sign?, stowed?, released?, low?, high?}   what is left out stays as it is
 * save_mount {kind, limit, turn}
 * read_servos {}                  steering {on, j6?: {center, ratio, sign}, j7?: {...}}   the angles only for firmware that cannot keep them
 * read_gains {}                   write_gains {x?: Gains, y?: Gains}
 * run_tests {ids}                 stop_tests {}                  test_seen {id, seen}
 * sd_list {}                      sd_download {index}            sd_cancel {}
 * radio_rate {hz}
 *
 * `run_tests` and `sd_download` answer when they have begun; `tests` and `sd` tell how they go on. A finished download has its `flight`.
 */
export type CommandName =
  | "arm" | "disarm" | "zero" | "jog" | "center" | "servo_hold" | "chute_unlock" | "chute_lock" | "chute_stow" | "deploy_test" | "save_servo" | "save_mount"
  | "read_servos" | "steering" | "read_gains" | "write_gains" | "run_tests" | "stop_tests" | "test_seen" | "sd_list" | "sd_download" | "sd_cancel" | "radio_rate";

export interface CommandResult {
  ok: boolean;
  /** "Armed", or what went wrong and what to do, for the operator. */
  message: string;
}

export interface Port {
  device: string;
  /** "Teensy 4.1 flight computer", "USB serial", ... */
  name: string;
  /** Probably a flight computer, at the other end of the cable or of the radio. */
  board: boolean;
  /** It is reached by radio. */
  radio?: boolean;
}

/** GET /api/meta */
export interface Meta {
  version: string;
  protocols: number[];
  folder: string;
  assistant: { ready: boolean; label: string; problem: string | null };
}

/** POST /api/connect */
export type ConnectRequest =
  | { source: "serial"; port: string; baud?: number }
  /** `firmware` 1 is the released one without calibration, 2 the one of this branch. */
  | { source: "sim"; firmware?: 1 | 2 }
  | { source: "replay"; flight: string; speed?: number };

/** GET /api/flights, newest first */
export interface FlightInfo {
  id: string;
  name: string;
  /** "recording": what the station heard. "sd": the log of the flight computer. */
  kind: "recording" | "sd";
  created: string;
  size: number;
  seconds: number;
  /** Whether the rocket left the pad in it. */
  flew: boolean;
  /** Whether it is of the simulated board. */
  simulated: boolean;
  highest: number | null;
  /** Largest climb rate, m/s. */
  fastest: number | null;
  phases: { phase: Phase; t: number }[];
  notes: string;
  /** Damage that was found while reading. */
  problems: string[];
}

/**
 * GET /api/flights/<id>/data: EMB1 with header {info: FlightInfo, columns: string[]} and one array per column of FAST plus
 * "battery" (recordings) or "pressure" and "temperature" (SD logs). `t` is f8 and starts at 0. Long logs are thinned to at most `n` rows (query, default 20000).
 * GET /api/flights/<id>/csv, GET /api/flights/<id>/file: downloads. PATCH /api/flights/<id> {name?, notes?}. DELETE /api/flights/<id>. POST /api/flights: form with `file`.
 * PUT /api/gains/<name> {x, y}, DELETE /api/gains/<name>. PUT /api/checklist {items: string[]}, POST /api/checklist/<id> {done}.
 * POST /api/override {ids: string[], on: boolean}: checks and items of the own list. 409 with the reason when one of them cannot be overridden.
 * GET /api/ports: Port[]. POST /api/disconnect.
 * POST /api/sim {launch?: true, lean?: [x, y], battery?: boolean, card?: boolean, mount?: MountKind, imu_fault?, baro_fault?, frozen?, gauge_fault?: boolean, restart?: true, unplug?: true}:
 * what one can do to the simulated rocket. An unplugged one is back after five seconds.
 * Errors: status 4xx with {detail: string}.
 */

/* --- assistant: POST /api/assistant {text}, /api/assistant/stop, /api/assistant/reset, /api/assistant/answer {id, ok, word?}; GET /api/assistant: AssistantView --- */

export type AssistantItem =
  | { kind: "user" | "assistant" | "thinking" | "error" | "note"; text: string }
  | { kind: "tool"; name: string; input: string; output: string | null; failed: boolean };

export interface AssistantView {
  items: AssistantItem[];
  busy: boolean;
  /** Something the model wants to do and the operator has to allow. `word` has to be typed when given. */
  question: { id: string; title: string; detail: string; word: string | null } | null;
}

export type AssistantEvent =
  /** Replace everything. */
  | { type: "view"; view: AssistantView }
  /** Append to the last item, which is of this kind; or start a new one. */
  | { type: "delta"; kind: "assistant" | "thinking"; text: string };
