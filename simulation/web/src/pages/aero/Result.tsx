import type { AeroResult } from "../../api/types";
import { formatNumber, humanize, sentence } from "../../lib/format";
import { Notice, Section } from "../../ui";
import styles from "./aero.module.css";
import { DEG } from "./curves";
import { solverFacts } from "./facts";
import type { Flow } from "./flow";
import { sourceName } from "./solvers";

/** A coefficient without the traces a solver leaves of what should be zero. */
const plain = (coefficient: number | null) => coefficient && Number(coefficient.toFixed(4));

interface ResultProps {
  flow: Flow;
  /** What to bear in mind about it. */
  limits: string;
  /** Station of the centre of pressure, m; null at zero incidence. */
  cp: number | null;
  /** The built-in model at the same condition; null until it is known. */
  builtIn: AeroResult | null;
  /** Aerodynamic pressure times reference area, N; null until it is known. */
  force: number | null;
}

/** The numbers of a solution next to those of the built-in model, with everything that speaks against them. */
export function Result({ flow, limits, cp, builtIn, force }: ResultProps) {
  const other = (name: "ca" | "cn" | "cp") => builtIn?.series[name][0]?.[0] ?? null;
  const tilted = flow.alpha * DEG > 0.25;
  const rows: { name: string; ours: number | null; theirs: number | null; digits: number; scale: number }[] = [
    { name: "Axial force", ours: plain(flow.ca), theirs: plain(other("ca")), digits: 3, scale: 1 },
    { name: "Normal force", ours: plain(flow.cn), theirs: plain(other("cn")), digits: 3, scale: 1 },
    { name: "CP, mm from tail", ours: cp, theirs: tilted ? other("cp") : null, digits: 4, scale: 1000 },
  ];
  const failed = flow.info.converged === false;
  return (
    <div className={styles.result}>
      {failed && <Notice tone="danger">Not converged. These numbers are not a result, and the flight model does not use them.</Notice>}
      <table className={styles.numbers}>
        <thead>
          <tr>
            <th />
            <th scope="col">{sourceName(flow.source)}</th>
            <th scope="col">Built-in</th>
            <th scope="col">Differs</th>
          </tr>
        </thead>
        <tbody>
          {rows.map(({ name, ours, theirs, digits, scale }) => (
            <tr key={name}>
              <th scope="row">{name}</th>
              <td className="num">{formatNumber(ours === null ? null : ours * scale, digits)}</td>
              <td className="num dim">{formatNumber(theirs === null ? null : theirs * scale, digits)}</td>
              <td className="num dim">{difference(ours, theirs, scale)}</td>
            </tr>
          ))}
        </tbody>
      </table>
      <Drag parts={flow.parts} total={flow.ca} estimated={texts(flow, "estimated")} />
      {force !== null && builtIn && <Newtons speed={flow.mach * builtIn.air.sound_speed} along={flow.ca === null ? null : flow.ca * force} across={tilted && flow.cn !== null ? flow.cn * force : null} />}
      {texts(flow, "warnings").map((warning) => (
        <Notice key={warning} tone="warn">
          {sentence(warning)}
        </Notice>
      ))}
      {limits && <p className="dim">{limits}</p>}
    </div>
  );
}

/** A list of sentences or names that a solver gave with its solution. */
const texts = (flow: Flow, key: "warnings" | "notes" | "estimated"): string[] => (Array.isArray(flow.info[key]) ? (flow.info[key] as unknown[]).map(String) : []);

/** The forces a coefficient stands for, at the speed and altitude of the run. */
function Newtons({ speed, along, across }: { speed: number; along: number | null; across: number | null }) {
  if (along === null && across === null) return null;
  const newton = (force: number) => `${formatNumber(force, 3)} N`;
  const text = across === null ? `${newton(along!)} along the body` : along === null ? `${newton(across)} across the body` : `${newton(along)} along the body and ${newton(across)} across it`;
  return (
    <p className="dim">
      {text} at {formatNumber(speed, 3)} m/s.
    </p>
  );
}

/** In percent, or in millimetres for a position. */
function difference(ours: number | null, theirs: number | null, scale: number): string {
  if (ours === null || theirs === null) return "";
  const d = scale === 1 ? (100 * (ours - theirs)) / Math.abs(theirs) : (ours - theirs) * scale;
  if (!Number.isFinite(d)) return "";
  const text = formatNumber(Math.abs(d), 2);
  return `${text === "0" ? "" : d > 0 ? "+" : "−"}${text}${scale === 1 ? " %" : ""}`;
}

/** Where the axial force comes from, for solvers that know. `estimated` parts were not solved. */
function Drag({ parts, total, estimated }: { parts: Record<string, number>; total: number | null; estimated: readonly string[] }) {
  const known = Object.entries(parts).filter(([, value]) => typeof value === "number");
  if (total === null || known.length < 2) return null;
  return (
    <dl className={styles.facts}>
      {known.map(([name, value]) => (
        <div key={name}>
          <dt>
            {humanize(name)}
            {estimated.includes(name) && ", from the built-in model"}
          </dt>
          <dd className="num">{formatNumber(plain(value), 3)}</dd>
        </div>
      ))}
    </dl>
  );
}

/** What the solver reports about its own work, and what it does without. */
export function SolverFacts({ flow }: { flow: Flow }) {
  const facts = solverFacts(flow);
  if (facts.length === 0) return null;
  return (
    <Section title="Solver" defaultOpen={false} className={styles.part}>
      <dl className={styles.facts}>
        {facts.map(({ label, text }) => (
          <div key={label}>
            <dt>{label}</dt>
            <dd className="num">{text}</dd>
          </div>
        ))}
      </dl>
      {texts(flow, "notes").map((note) => (
        <p key={note} className={styles.solverNote}>
          {sentence(note)}.
        </p>
      ))}
    </Section>
  );
}
