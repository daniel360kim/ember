import { displayUnit, unitLabel, type UnitMeta } from "./units";

export const NO_VALUE = "—";

const formats = new Map<number, Intl.NumberFormat>();

function significant(digits: number): Intl.NumberFormat {
  let f = formats.get(digits);
  if (!f) formats.set(digits, (f = new Intl.NumberFormat("en-US", { maximumSignificantDigits: digits })));
  return f;
}

/**
 * Number for reading: `digits` significant figures, but never fewer than the integer part
 * needs (12,345 stays 12,345), and scientific notation outside 1e-4 to 1e7.
 */
export function formatNumber(value: number | null | undefined, digits = 4): string {
  if (value === null || value === undefined || !Number.isFinite(value)) return NO_VALUE;
  const size = Math.abs(value);
  if (size !== 0 && (size < 1e-4 || size >= 1e7)) return value.toExponential(Math.min(digits - 1, 2)).replace("e+", "e");
  const integer = size >= 1 ? Math.floor(Math.log10(size)) + 1 : 1;
  return significant(Math.max(digits, integer)).format(value || 0); // no negative zero
}

/** Number that keeps its width while it changes, for live readouts and columns. */
export function formatFixed(value: number | null | undefined, decimals: number): string {
  if (value === null || value === undefined || !Number.isFinite(value)) return NO_VALUE;
  const text = value.toFixed(decimals);
  return Number(text) === 0 ? text.replace("-", "") : text;
}

/** Decimals for `formatFixed` with which the largest of these numbers has as many digits, so that they can be compared at a glance. */
export function decimalsFor(values: readonly (number | null | undefined)[], digits = 3): number {
  const largest = Math.max(0, ...values.map((v) => (Number.isFinite(v) ? Math.abs(v!) : 0)));
  return largest === 0 ? 0 : Math.min(Math.max(digits - 1 - Math.floor(Math.log10(largest)), 0), digits + 1);
}

/** An SI value in its display unit, split so that the unit can be set smaller. */
export function quantity(value: number | null | undefined, meta: UnitMeta, digits = 4): { value: string; unit: string } {
  const { unit, scale } = displayUnit(meta);
  return { value: formatNumber(value === null || value === undefined ? value : value * scale, digits), unit: unitLabel(unit) };
}

export function formatQuantity(value: number | null | undefined, meta: UnitMeta, digits = 4): string {
  const q = quantity(value, meta, digits);
  if (q.value === NO_VALUE || !q.unit) return q.value;
  return q.unit === "°" ? `${q.value}°` : `${q.value} ${q.unit}`;
}

/** 42 s, 3 min 05 s, 2 h 14 min. */
export function formatDuration(seconds: number | null | undefined): string {
  if (seconds === null || seconds === undefined || !Number.isFinite(seconds)) return NO_VALUE;
  if (seconds < 10) return `${seconds.toFixed(1)} s`;
  const s = Math.round(seconds);
  if (s < 60) return `${s} s`;
  if (s < 3600) return `${Math.floor(s / 60)} min ${String(s % 60).padStart(2, "0")} s`;
  return `${Math.floor(s / 3600)} h ${String(Math.floor((s % 3600) / 60)).padStart(2, "0")} min`;
}

const dayAndTime = new Intl.DateTimeFormat("en-GB", { day: "numeric", month: "short", hour: "2-digit", minute: "2-digit" });
const dayAndYear = new Intl.DateTimeFormat("en-GB", { day: "numeric", month: "short", year: "numeric" });

/** "just now", "12 min ago", "3 h ago", then the date. */
export function formatAgo(iso: string, now = Date.now()): string {
  const date = new Date(iso);
  const s = (now - date.getTime()) / 1000;
  if (!Number.isFinite(s)) return NO_VALUE;
  if (s < 45) return "just now";
  if (s < 3600) return `${Math.max(1, Math.round(s / 60))} min ago`;
  if (s < 12 * 3600) return `${Math.round(s / 3600)} h ago`;
  return s < 300 * 86400 ? dayAndTime.format(date) : dayAndYear.format(date);
}

export function formatDateTime(iso: string): string {
  const date = new Date(iso);
  return Number.isNaN(date.getTime()) ? NO_VALUE : `${dayAndYear.format(date)}, ${date.toLocaleTimeString("en-GB")}`;
}

export function plural(n: number, singular: string, many = `${singular}s`): string {
  return `${n.toLocaleString("en-US")} ${n === 1 ? singular : many}`;
}

/** Names that are abbreviations, or whose plain spelling would mislead. */
const WORDS: Record<string, string> = {
  bptt: "BPTT", cad: "CAD", cd: "Cd", cg: "CG", cma: "CMA", cn: "Cn", coef: "coefficient", coeff: "coefficient", color: "colour", cp: "CP", dt: "time step",
  ekf: "EKF", elu: "ELU", env: "environment", envs: "environments", es: "ES", eval: "evaluation", grad: "gradient", gru: "GRU",
  id: "ID", imu: "IMU", indi: "INDI", kd: "Kd", ki: "Ki", kl: "KL", kp: "Kp", lam: "lambda", lbm: "LBM", lqr: "LQR", lr: "learning rate",
  mlp: "MLP", mpc: "MPC", mppi: "MPPI", num: "number of", openai: "OpenAI", pid: "PID", ppo: "PPO", relu: "ReLU", rk4: "RK4", rms: "RMS", sa: "SA", sac: "SAC",
  shac: "SHAC", sst: "SST", su2: "SU2", wgs84: "WGS84", xy: "x, y", abs: "ABS", asa: "ASA", pla: "PLA", petg: "PETG", fdm: "FDM",
  "2d": "2D", "3d": "3D",
};

/** "rail_exit_speed" becomes "Rail exit speed", "cg_offset" becomes "CG offset". */
export function humanize(name: string): string {
  if (!/^[a-z0-9_.]+$/.test(name)) return name;
  const text = name.split("_").filter(Boolean).map((w) => WORDS[w] ?? w).join(" ");
  return sentence(text);
}

/** Names of fields, unless they are quoted or part of a path. */
const FIELD_NAME = /(?<!['"‘\w./-])[a-z]+(?:_[a-z0-9]+)+(?!['"’\w./-])/g;

/** Messages of the server start with a small letter and call fields by their names: "throat_diameter is too small". */
export function sentence(text: string): string {
  const plain = text.replace(FIELD_NAME, (name) => name.replaceAll("_", " "));
  const startsWithFile = /^(?:[\w-]+\.\w|g\+\+)/.test(plain); // or with the compiler
  return startsWithFile ? plain : plain.charAt(0).toUpperCase() + plain.slice(1);
}

const UNIT_SUFFIX: Record<string, RegExp> = {
  deg: /_deg$/, "deg/s": /_(deg_s|dps)$/, "deg/s^2": /_deg_s2$/, "deg s": /_deg_s$/, Hz: /_hz$/, g: /_g$/,
};

/** Label of a field: its name in words, without the unit that is shown behind the value. */
export function fieldLabel(name: string, unit = ""): string {
  const suffix = UNIT_SUFFIX[unit];
  return humanize((suffix ? name.replace(suffix, "") : name).replace(/_+$/, ""));
}
