import type { ReactNode } from "react";
import { cx } from "@studio/lib/dom";
import { SearchIcon, tip } from "@studio/ui";
import studio from "@studio/app/shell.module.css";
import type { BatteryState } from "../api/types";
import { clockTime, digits, NO_VALUE } from "../domain/format";
import { PHASES, toneColor } from "../domain/phases";
import { useBoard, useLink, useLive, useStaleness } from "../live";
import { openPalette } from "./CommandPalette";
import { ConnectionMenu } from "./ConnectionMenu";
import { Disarm } from "./Disarm";
import { href } from "./router";
import styles from "./shell.module.css";

/** What matters at any time, on every page, to be read from two metres away. */
export function TopBar() {
  return (
    <header className={styles.bar}>
      <a href={href("flight")} className={cx(studio.wordmark, styles.wordmark)} aria-label="Ember ground station, flight page">
        EMBER<span>GROUND STATION</span>
      </a>
      <ConnectionMenu />
      <PhaseCell />
      <BatteryCell />
      <RecordingCell />
      <div className={styles.spacer} />
      <button type="button" className={cx(studio.barButton, styles.search)} onClick={openPalette} aria-label="Search and commands" {...tip("Search and commands", { keys: "mod+k" })}>
        <SearchIcon size={17} />
      </button>
      <Disarm />
    </header>
  );
}

function Cell({ label, className, children, hint }: { label: string; className?: string; children: ReactNode; hint?: string }) {
  return (
    <div className={cx(styles.cell, className)} {...tip(hint)}>
      <span className="section">{label}</span>
      <div className={styles.cellValue}>{children}</div>
    </div>
  );
}

function PhaseCell() {
  const phase = useBoard((b) => b.phase);
  const since = useBoard((b) => {
    const began = b.phases.at(-1)?.t;
    return began === undefined || b.t === null ? null : clockTime(b.t - began);
  });
  const problem = useBoard((b) => b.problem);
  const { gone } = useStaleness();
  const info = phase && PHASES[phase];
  return (
    <Cell label="Phase" className={styles.phase} hint={problem ? `${problem.title}. ${problem.detail}` : info?.about}>
      <strong className="live" style={info && info.tone !== "neutral" ? { color: toneColor(info.tone) } : undefined}>
        {info?.word ?? NO_VALUE}
      </strong>
      {problem && !gone && <span className={styles.problem}>{problem.title}</span>}
      {since && !gone && !problem && <span className={cx("num live", styles.since)}>{since}</span>}
    </Cell>
  );
}

const BATTERY_TONES = { ok: "ok", low: "warn", empty: "danger", unmeasured: "warn", none: "neutral" } as const;
const BATTERY_WORDS = { ok: "", low: "Low", empty: "Empty", unmeasured: "", none: "" } as const;
const BATTERY_HINTS = {
  ok: "Battery of the flight computer",
  low: "The battery is low. Charge it before the next flight.",
  empty: "The battery is empty. Do not fly with it.",
  unmeasured: "A battery is connected, because the servos have their 6 V. But the board does not measure its voltage and will not notice when it runs low.",
  none: "The board runs from the USB cable. Servos need the battery.",
} as const;

function BatteryCell() {
  const battery = useBoard((b) => b.battery && { ...b.battery, volts: digits(b.battery.volts, "volts"), level: Math.round(b.battery.level * 20) / 20 });
  return (
    <Cell label="Battery" className={styles.battery} hint={battery ? BATTERY_HINTS[battery.state] : undefined}>
      {battery ? (
        <span className={cx("live", styles.batteryValue)} data-tone={BATTERY_TONES[battery.state]}>
          <BatteryGlyph level={battery.level} state={battery.state} />
          {battery.state === "none" || battery.state === "unmeasured" ? (
            <span className={styles.batteryWord}>{battery.state === "none" ? "USB only" : "Not measured"}</span>
          ) : (
            <span className="num">
              {battery.volts}
              <small>V</small>
            </span>
          )}
          {BATTERY_WORDS[battery.state] && <span className={styles.batteryWord}>{BATTERY_WORDS[battery.state]}</span>}
        </span>
      ) : (
        <span className="live">{NO_VALUE}</span>
      )}
    </Cell>
  );
}

function BatteryGlyph({ level, state }: { level: number; state: BatteryState }) {
  return (
    <svg width={30} height={16} viewBox="0 0 30 16" aria-hidden className={styles.glyph}>
      <rect x={0.75} y={1.75} width={25.5} height={12.5} rx={2.5} />
      <path d="M28.5 5.5v5" />
      {state === "none" ? <path d="M6 13 21 3" /> : state === "unmeasured" ? <path d="M10.5 6.2a2.7 2.7 0 1 1 3.4 2.4c-.5.2-.7.5-.7 1M13.2 11.6v.4" /> : <rect className={styles.charge} x={3} y={4} width={Math.max(1.5, 21 * Math.min(1, Math.max(0, level)))} height={8} rx={1} />}
    </svg>
  );
}

function RecordingCell() {
  const recording = useLive((s) => s.recording && { name: s.recording.name, time: clockTime(s.recording.seconds), error: s.recording.error });
  const { gone } = useStaleness();
  const replay = useLink((l) => l.source === "replay");
  if (!recording && (gone || replay)) return null;
  const failed = !recording || recording.error !== null;
  return (
    <Cell label="Recording" className={styles.recording} hint={recording ? (recording.error ?? `Everything is recorded, to ${recording.name}`) : "Nothing is being recorded"}>
      <span className={styles.recordingDot} data-tone={failed ? "danger" : "ok"} />
      {failed ? <span className={styles.recordingFailed}>{recording ? "Failed" : "Off"}</span> : <span className="num">{recording.time}</span>}
    </Cell>
  );
}
