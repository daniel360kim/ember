import { formatFixed, formatNumber } from "../lib/format";
import { IconButton, LoopIcon, PauseIcon, PlayIcon, Select, Slider, ToStartIcon, useCommands } from "../ui";
import { speedOf, usePlaybackState, type Playback } from "./playback";
import styles from "./playback.module.css";

const SPEEDS = [0.1, 0.25, 0.5, 1, 2, 5, 10].map((value) => ({ value, label: `${value}×` }));

interface PlaybackBarProps {
  playback: Playback;
  /** Shown as marks on the time line. */
  events?: { time: number; name: string }[];
}

/** Transport controls: play, scrub, speed, loop. */
export function PlaybackBar({ playback, events }: PlaybackBarProps) {
  const state = usePlaybackState(playback, (s) => s);
  const { time, start, end, playing, speed, pace, loop } = state;
  const span = end - start;
  // While it changes by itself, the present speed is part of the name.
  const speeds = pace ? [{ value: "auto" as const, label: speed === "auto" ? `Auto ${formatNumber(speedOf(state), 2)}×` : "Auto" }, ...SPEEDS] : SPEEDS;
  useCommands([
    { id: "playback.toggle", section: "Playback", title: playing ? "Pause" : "Play", icon: playing ? PauseIcon : PlayIcon, keys: "space", disabled: span <= 0, run: () => playback.toggle() },
    { id: "playback.start", section: "Playback", title: "Back to the start", icon: ToStartIcon, run: () => playback.seek(start) },
  ]);
  return (
    <div className={styles.bar}>
      <IconButton icon={ToStartIcon} label="Back to the start" size="sm" onClick={() => playback.seek(start)} />
      <IconButton icon={playing ? PauseIcon : PlayIcon} label={playing ? "Pause" : "Play"} keys="space" disabled={span <= 0} onClick={() => playback.toggle()} />
      <Slider
        label="Time"
        min={start}
        max={end}
        step={span > 0 ? span / 1000 : 1}
        value={time}
        valueText={`${formatFixed(time, 2)} seconds`}
        marks={events?.map((e) => ({ value: e.time, label: `${e.name.replaceAll("_", " ")}, ${formatFixed(e.time, 2)} s` }))}
        onChange={(t) => playback.seek(t)}
      />
      <span className={`num ${styles.time}`}>
        {formatFixed(time, 2)} <span className="dim">/ {formatFixed(end, 1)} s</span>
      </span>
      <Select className={pace ? styles.paced : styles.speed} size="sm" aria-label="Playback speed" options={speeds} value={speed} onChange={(s) => playback.setSpeed(s)} />
      <IconButton icon={LoopIcon} label="Loop" size="sm" active={loop} onClick={() => playback.setLoop(!loop)} />
    </div>
  );
}
