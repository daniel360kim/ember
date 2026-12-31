import { useCallback, useState, type ReactNode } from "react";
import { cx } from "@studio/lib/dom";
import { Button, ResetIcon, Toggle, tip } from "@studio/ui";
import type { Mount } from "@/api/types";
import { NO_VALUE } from "@/domain/format";
import { CommandButton } from "@/live";
import { INTEGRAL_LIMIT, rateAtLimit, tiltAtLimit, timeToIntegral } from "./controller";
import { changesOf, GAINS, gainText, isLinked, link, revert, setGain, useEdit, type Axes, type Axis, type GainName } from "./edit";
import { GainField } from "./GainField";
import styles from "./gains.module.css";

const AXES: readonly Axis[] = ["x", "y"];
/** The tilt for which the time of ki is given, deg. */
const STEADY = 5;

interface About {
  title: string;
  unit: string;
  text: string;
  step: number;
  /** What this gain alone means for the nozzle. */
  effect: (value: number, limit: number) => string;
}

const ABOUT: Record<GainName, About> = {
  kp: {
    title: "Against the tilt", unit: "degrees of nozzle for each degree of tilt", text: "More steers harder. Too much makes the rocket swing.", step: 0.05,
    effect: (kp, limit) => {
      const tilt = tiltAtLimit(kp, limit);
      return tilt === null ? `Never reaches the limit of ${limit}°` : `At the limit of ${limit}° from ${tilt.toFixed(1)}° of tilt`;
    },
  },
  ki: {
    title: "Against a tilt that stays", unit: "degrees of nozzle per second for each degree of tilt", text: `Takes out a steady push, such as a crooked nozzle. It adds ${INTEGRAL_LIMIT}° at most.`, step: 0.01,
    effect: (ki) => {
      const time = timeToIntegral(ki, STEADY);
      return time === null ? "Adds nothing" : `Has added its ${INTEGRAL_LIMIT}° after ${time < 10 ? time.toFixed(1) : Math.round(time)} s at ${STEADY}° of tilt`;
    },
  },
  kd: {
    title: "Against turning", unit: "degrees of nozzle for each degree per second of turning", text: "More damps the swing. Too much makes the servos tremble.", step: 0.01,
    effect: (kd, limit) => {
      const rate = rateAtLimit(kd, limit);
      return rate === null ? "Does not damp" : `At the limit of ${limit}° from ${rate < 10 ? rate.toFixed(1) : Math.round(rate)}°/s of turning`;
    },
  },
};

interface TableProps {
  /** Null while not all of it has been read. */
  board: Axes | null;
  wanted: Axes | null;
  limit: Mount["limit"];
  onWritten: () => void;
}

/** Both axes side by side: what the board has, what it shall have, and one press that writes it. */
export function Table({ board, wanted, limit, onWritten }: TableProps) {
  const chosen = useEdit((s) => s.linked);
  const round = useEdit((s) => s.round);
  const [unusable, setUnusable] = useState(0);
  const onProblem = useCallback((problem: boolean) => setUnusable((n) => n + (problem ? 1 : -1)), []);
  const linked = wanted !== null && isLinked(wanted, chosen);
  const changes = board && wanted ? changesOf(board, wanted) : {};
  const differs = (axis: Axis, name: GainName) => wanted?.[axis][name] !== board?.[axis][name];
  const count = GAINS.flatMap((name) => (linked ? [AXES.some((axis) => differs(axis, name))] : AXES.map((axis) => differs(axis, name)))).filter(Boolean).length;
  const idle =
    !board ? "The gains have not been read from the board yet."
    : unusable > 0 ? "A field holds something that is not a gain. It is marked red."
    : count === 0 ? "The board has what the fields show."
    : null;
  return (
    <section className={styles.table} aria-label="Gains of both axes">
      <header className={styles.heads}>
        <Toggle checked={linked} label="Same for both axes" disabled={!board} onChange={(on) => board && link(board, on)}>
          <span {...tip("What you change for one axis goes to the other as well. Switching it on gives Y the gains of X.")}>Same for both axes</span>
        </Toggle>
        {AXES.map((axis) => (
          <div key={axis} className={styles.axisHead}>
            <h2>{axis.toUpperCase()}</h2>
            <span className="section">Board</span>
            <span className="section">New</span>
          </div>
        ))}
      </header>
      {GAINS.map((name) => {
        const { title, unit, text, step, effect } = ABOUT[name];
        return (
          <div key={name} className={styles.row}>
            <div className={styles.about}>
              <h3>
                <span className="num">{name}</span> {title}
              </h3>
              <p>
                In {unit}. {text}
              </p>
            </div>
            {AXES.map((axis) => {
              const [was, value] = [board?.[axis][name] ?? null, wanted?.[axis][name] ?? null];
              return (
                <Cell key={axis} was={was} value={value} effect={value === null ? "" : effect(value, limit)}>
                  <GainField
                    key={round} label={`${name} of ${axis.toUpperCase()}`} value={value} step={step} changed={value !== was} onProblem={onProblem}
                    onChange={(next) => board && setGain(board, axis, name, next)}
                  />
                </Cell>
              );
            })}
          </div>
        );
      })}
      <footer className={styles.write}>
        <CommandButton
          name="write_gains" args={changes} variant="primary" explain="beside" onResult={({ ok }) => ok && onWritten()} unless={idle}
        >
          Write to the board
        </CommandButton>
        <span className={styles.count} data-some={count > 0 || undefined} role="status">
          {count === 0 ? "" : count === 1 ? "1 change" : `${count} changes`}
        </span>
        <Button variant="quiet" icon={ResetIcon} disabled={count === 0 && unusable === 0} onClick={revert}>
          Revert
        </Button>
      </footer>
    </section>
  );
}

function Cell({ was, value, effect, children }: { was: number | null; value: number | null; effect: string; children: ReactNode }) {
  return (
    <div className={styles.cell}>
      <span className={cx("num live", styles.was)}>{was === null ? NO_VALUE : gainText(was)}</span>
      {children}
      <span className={cx("num", styles.delta)}>{was !== null && value !== null && was !== value ? change(was, value) : ""}</span>
      <p>{effect}</p>
    </div>
  );
}

/** "+25 %", or the difference where there is nothing to compare with. */
function change(was: number, value: number): string {
  const by = was === 0 ? value : (100 * (value - was)) / was;
  const size = Math.abs(by);
  return `${by < 0 ? "−" : "+"}${was === 0 ? gainText(size) : `${size < 9.95 ? size.toFixed(1) : Math.round(size)} %`}`;
}
