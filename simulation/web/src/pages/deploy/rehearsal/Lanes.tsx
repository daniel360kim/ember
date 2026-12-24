import { useRef, type CSSProperties, type PointerEvent } from "react";
import { useStore } from "zustand";
import { useHover, type ChartSync } from "../../../charts";
import { RIGHT, Y_AXIS } from "../../../charts/look";
import { spread } from "../../../domain/spread";
import { useSize } from "../../../lib/dom";
import { formatFixed } from "../../../lib/format";
import type { Flight } from "../../../state/flights";
import { tip } from "../../../ui";
import styles from "../deploy.module.css";
import { believedStretches, flownStretches, type Finding, type Stretch } from "./states";

interface LanesProps {
  flight: Flight;
  findings: readonly Finding[];
  /** The part that is shown while nobody has zoomed, s. */
  range: [number, number];
  /** Shared with the charts below. */
  sync: ChartSync;
}

/** px between the lanes, in which lines join what happened with when it was noticed. */
const GAP = 34;
/** px, of a label on such a line, with the name of the event and without. */
const LABEL = 108;
const LAG = 58;
/** px, of a letter and of the margins of a name. */
const LETTER = 7;
const MARGINS = 16;

/** What the rocket did, and below it what its flight computer took that for. Parts that belong together have the same colour. */
export function Lanes({ flight, findings, range, sync }: LanesProps) {
  const host = useRef<HTMLDivElement>(null);
  const width = useSize(host)?.width ?? 0;
  const zoom = useStore(sync.store, (s) => s.range);
  const hover = useHover(sync);
  const [from, to] = zoom ?? range;
  const [left, right] = [Y_AXIS, width - RIGHT];
  const x = (time: number) => left + ((time - from) / (to - from)) * (right - left);
  const visible = (time: number) => time >= from && time <= to;
  const joints = findings.filter((f): f is Finding & { happened: number; noticed: number } => f.happened !== null && f.noticed !== null && (visible(f.happened) || visible(f.noticed)));
  const roomy = joints.length * LABEL <= right - left;
  const wide = roomy ? LABEL : LAG;
  const labels = spread(joints.map((f) => x(Math.max(f.happened, f.noticed)) + 6), wide, left, right - wide);
  const onMove = (event: PointerEvent) => {
    const time = from + ((event.clientX - host.current!.getBoundingClientRect().left - left) / (right - left)) * (to - from);
    sync.setHover(visible(time) ? time : null, host.current);
  };
  const lane = (stretches: readonly Stretch[], own: boolean) => (
    <div className={styles.lane}>
      {stretches.filter((s) => s.to > from && s.from < to).map(({ phase, name, short, ...s }) => {
        const start = Math.max(x(s.from), left);
        const room = Math.max(1, Math.min(x(s.to), right) - start - 1);
        const fits = [name, short].find((text) => LETTER * text.length + MARGINS <= room);
        return (
          <span key={name} data-phase={phase} className={own ? "num" : undefined} style={{ left: start, width: room }} {...tip(`${name}, ${formatFixed(s.from, 2)} to ${formatFixed(s.to, 2)} s`)}>
            {fits}
          </span>
        );
      })}
    </div>
  );
  return (
    <div ref={host} className={styles.lanes} onPointerMove={onMove} onPointerLeave={() => sync.setHover(null, host.current)}>
      <span className={styles.laneName} {...tip("What the rocket did")}>Rocket</span>
      <span className={styles.laneName} {...tip("What the flight computer took it for")}>Board</span>
      {width > 0 && (
        <>
          {lane(flownStretches(flight), false)}
          <div className={styles.joints} style={{ height: GAP }}>
            <svg width={width} height={GAP} aria-hidden>
              {joints.map(({ event, happened, noticed, tone }) => (
                <path key={event} data-tone={tone} d={`M${x(happened)} 0L${x(noticed)} ${GAP}`} />
              ))}
            </svg>
            {joints.map(({ event, happened, noticed, tone }, i) => (
              <span key={event} data-tone={tone} style={{ left: labels[i] }} {...tip(roomy ? undefined : event)}>
                {roomy && event} <span className="num">{signed(noticed - happened)} s</span>
              </span>
            ))}
          </div>
          {lane(believedStretches(flight), true)}
          {hover !== null && visible(hover) && <i className={styles.pointed} style={{ "--at": `${x(hover)}px` } as CSSProperties} />}
        </>
      )}
    </div>
  );
}

const signed = (time: number): string => `${time < -0.005 ? "−" : "+"}${formatFixed(Math.abs(time), 2)}`;
