import { useRef, type KeyboardEvent, type PointerEvent } from "react";
import { cx } from "../../../lib/dom";
import { Button, PauseIcon, PlayIcon, tip } from "../../../ui";
import type { Evaluation } from "../data";
import styles from "../train.module.css";
import { percentText } from "../words";

interface StripProps {
  /** Evaluations whose flights were recorded, in order. */
  evaluations: readonly Evaluation[];
  /** Iteration on screen. */
  shown: number | null;
  best: number | null;
  /** Evaluations that are still to come, as far as anybody knows. */
  expected: number;
  /** Share of the same flights that the PID brings through. */
  reference: number | null;
  /** "held", "landed" */
  verb: string;
  onShow: (iteration: number) => void;
  /** One evaluation after the other is being played. */
  touring: boolean;
  onTour: () => void;
}

const percent = (share: number): string => `${percentText(share)} %`;

/** px that an evaluation takes at most. A few of them would otherwise be as wide as buildings. */
const WIDEST = 42;

/** The training as a row of evaluations, each as high as the share of its flights that went well. Dragging along it goes through the training. */
export function Strip({ evaluations, shown, best, expected, reference, verb, onShow, touring, onTour }: StripProps) {
  const row = useRef<HTMLDivElement>(null);
  const current = evaluations.findIndex((e) => e.iteration === shown);
  const evaluation = evaluations[current];
  const go = (index: number) => {
    const next = evaluations[Math.min(Math.max(index, 0), evaluations.length - 1)];
    if (next && next.iteration !== shown) onShow(next.iteration);
  };
  const onKeyDown = (event: KeyboardEvent) => {
    const to = { ArrowRight: current + 1, ArrowUp: current + 1, ArrowLeft: current - 1, ArrowDown: current - 1, Home: 0, End: evaluations.length - 1 }[event.key];
    if (to === undefined) return;
    event.preventDefault();
    go(to);
  };
  const places = Math.max(evaluations.length, expected);
  const scrub = (event: PointerEvent) => {
    const { left, width } = row.current!.getBoundingClientRect();
    go(Math.floor(((event.clientX - left) / width) * places));
  };
  return (
    <div className={styles.strip}>
      <Button size="sm" variant="quiet" icon={touring ? PauseIcon : PlayIcon} disabled={evaluations.length < 2} onClick={onTour} {...tip("Plays the flights of one evaluation after the other. They are the same rockets, starts and gusts every time.")}>
        {touring ? "Stop" : "Watch it learn"}
      </Button>
      <div
        ref={row} className={styles.bars} style={{ maxWidth: WIDEST * places }} role="slider" tabIndex={0} aria-label="Iteration" aria-valuemin={evaluations[0]?.iteration} aria-valuemax={evaluations.at(-1)?.iteration} aria-valuenow={shown ?? undefined}
        aria-valuetext={evaluation && `Iteration ${evaluation.iteration}, ${percent(evaluation.success_rate)} ${verb}`} onKeyDown={onKeyDown}
        onPointerDown={(event) => {
          event.currentTarget.setPointerCapture(event.pointerId);
          scrub(event);
        }}
        onPointerMove={(event) => event.buttons === 1 && scrub(event)}
      >
        {evaluations.map((e, i) => (
          <span key={e.iteration} className={cx(styles.bar, i === current && styles.shown)} data-best={e.iteration === best || undefined} {...tip(`Iteration ${e.iteration}${e.iteration === best ? ", the best" : ""}: ${percent(e.success_rate)} ${verb}`)}>
            <span style={{ height: `${100 * e.success_rate}%` }} />
          </span>
        ))}
        {Array.from({ length: places - evaluations.length }, (_, i) => (
          <span key={`expected ${i}`} className={cx(styles.bar, styles.expected)} />
        ))}
        {reference !== null && <span className={styles.referenceLine} style={{ bottom: `${100 * reference}%` }} {...tip(`The PID of the flight computer: ${percent(reference)} ${verb}`)} />}
      </div>
      <div className={styles.stripText}>
        <span>
          Iteration <span className="num">{shown ?? "–"}</span>
          {shown !== null && shown === best && <span className={styles.bestMark}>best</span>}
        </span>
        <span className="dim">{evaluation && <><span className="num">{percent(evaluation.success_rate)}</span> {verb}</>}</span>
      </div>
    </div>
  );
}
