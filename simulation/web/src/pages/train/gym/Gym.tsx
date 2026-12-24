import { useMemo, useState } from "react";
import { leanOf, NozzlePad } from "../../../domain/NozzlePad";
import { formatFixed } from "../../../lib/format";
import { usePlaybackState, type Playback } from "../../../playback";
import { ColorBar } from "../../../scene";
import { CloseIcon, IconButton, Segmented, Select, StatusDot, tip, type Tone } from "../../../ui";
import { usePage } from "../page";
import styles from "../train.module.css";
import { blankState, endingText, readChannel, stateAt, tallyAt, type Crowd } from "./crowd";
import { GymScene, type Layout, type Watch } from "./GymScene";
import { PHASES, quantitiesOf, type QuantityInfo } from "./paint";
import type { Shape } from "./shape";

interface GymProps {
  crowd: Crowd;
  /** Null for a crowd that waits for the first policy. */
  iteration: number | null;
  best: boolean;
  shape: Shape;
  playback: Playback;
  selected: number | null;
  onSelect: (rocket: number | null) => void;
  /** Other flights are on their way. */
  stale: boolean;
}

const LAYOUTS = [
  { value: "grid", label: "Grid", hint: "Every rocket starts from a pad of its own" },
  { value: "pad", label: "One pad", hint: "All from the same pad, to see how far apart they get" },
] as const;

const WATCHES = [
  { value: "along", label: "Along", hint: "Travels with the crowd. Drag to look from another side, scroll to come closer, click a rocket to follow it." },
  { value: "whole", label: "Whole", hint: "The whole climb from outside" },
] as const;

const DEG = 180 / Math.PI;

/** The flights of one evaluation in three dimensions. */
export function Gym({ crowd, iteration, best, shape, playback, selected, onSelect, stale }: GymProps) {
  const { layout, watch, quantity: name } = usePage();
  const quantities = useMemo(() => quantitiesOf(crowd), [crowd]);
  const quantity = quantities[name] ?? null;
  const tools = (
    <>
      <Segmented label="Pads" size="sm" options={LAYOUTS} value={layout} onChange={(next: Layout) => usePage.setState({ layout: next })} />
      <Segmented label="Camera" size="sm" options={WATCHES} value={watch} onChange={(next: Watch) => usePage.setState({ watch: next })} />
    </>
  );
  return (
    <GymScene crowd={crowd} shape={shape} playback={playback} layout={iteration === null ? "grid" : layout} watch={iteration === null ? "along" : watch} quantity={quantity} selected={selected} onSelect={onSelect} label={iteration === null ? `${crowd.count} rockets on their pads` : `${crowd.count} rockets after iteration ${iteration}`} tools={iteration !== null && tools}>
      {iteration !== null && <Hud crowd={crowd} iteration={iteration} best={best} playback={playback} stale={stale} />}
      {selected !== null && <Followed crowd={crowd} n={selected} playback={playback} onClose={() => onSelect(null)} />}
      {iteration !== null && <Colour quantities={quantities} name={name} quantity={quantity} />}
    </GymScene>
  );
}

const TONES: Record<keyof typeof PHASES, Tone> = { flying: "neutral", lost: "danger", held: "ok", timeout: "warn" };

function Hud({ crowd, iteration, best, playback, stale }: { crowd: Crowd; iteration: number; best: boolean; playback: Playback; stale: boolean }) {
  const time = usePlaybackState(playback, (s) => s.time);
  const tally = tallyAt(crowd, time);
  const joining = useMemo(() => crowd.start.some((start) => start > 0), [crowd]);
  const words = { ...PHASES, ...(crowd.landing && { held: { label: "Landed" }, lost: { label: "Crashed" } }) };
  return (
    <dl className={styles.hud} data-stale={stale || undefined}>
      <div>
        <dt>Iteration{best && ", best"}</dt>
        <dd>{iteration}</dd>
      </div>
      <div>
        <dt>{crowd.landing ? "Time" : "Since ignition"}</dt>
        <dd>{formatFixed(time, 2)} s</dd>
      </div>
      {joining && (
        <div>
          <dt {...tip("They start somewhere in the burn, so that the policy also learns what comes late in it")}>Join later</dt>
          <dd>{tally.waiting}</dd>
        </div>
      )}
      {(["flying", "lost", "held", "timeout"] as const)
        .filter((phase) => phase !== "timeout" || crowd.snapshot.outcome.includes(2 as never))
        .map((phase) => (
          <div key={phase}>
            <dt>
              <StatusDot tone={TONES[phase]}>{words[phase].label}</StatusDot>
            </dt>
            <dd>{tally[phase]}</dd>
          </div>
        ))}
    </dl>
  );
}

/** Readings of the rocket that is followed. */
function Followed({ crowd, n, playback, onClose }: { crowd: Crowd; n: number; playback: Playback; onClose: () => void }) {
  const time = usePlaybackState(playback, (s) => s.time);
  const [state] = useState(blankState);
  const now = stateAt(crowd, n, time, state);
  const tilt = crowd.snapshot.channels.tilt;
  const limit = Number(crowd.snapshot.meta.gimbal_limit);
  const over = Math.min(time, crowd.end[n]!);
  const own = blankState();
  return (
    <div className={styles.followed}>
      <header>
        <strong>Rocket {n}</strong>
        <IconButton icon={CloseIcon} size="sm" label="Back to the crowd" keys="escape" onClick={onClose} />
      </header>
      <p className="dim">{now.phase === "waiting" ? `joins at ${formatFixed(crowd.start[n]!, 2)} s` : now.phase === "flying" ? `tilt ${tilt ? formatFixed(readChannel(crowd, tilt, n, time) * DEG, 1) : "–"}°` : endingText(crowd, n)}</p>
      {limit > 0 && now.phase === "flying" && (
        <div className={styles.followedPad}>
          <NozzlePad time={over} limit={limit} nozzleAt={(t) => [...stateAt(crowd, n, Math.max(t, crowd.start[n]!), own).gimbal]} leanAt={(t) => leanOf(stateAt(crowd, n, t, own).quaternion)} />
        </div>
      )}
    </div>
  );
}

/** What the colours say. */
function Colour({ quantities, name, quantity }: { quantities: Record<string, QuantityInfo>; name: string; quantity: QuantityInfo | null }) {
  const options = [{ value: "state", label: "Outcome" }, ...Object.entries(quantities).map(([value, { label }]) => ({ value, label }))];
  return (
    <div className={styles.colour}>
      <label>
        <span>Colour</span>
        <Select size="sm" options={options} value={quantity ? name : "state"} onChange={(next) => usePage.setState({ quantity: next })} />
      </label>
      {quantity && <ColorBar flat scale={quantity.scale} label="" unit={quantity.unit} />}
    </div>
  );
}
