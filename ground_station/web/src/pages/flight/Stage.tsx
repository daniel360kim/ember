import { useMemo } from "react";
import { ErrorIcon, KeyHint, Panel, ParachuteIcon, tip, WarningIcon } from "@studio/ui";
import { plural } from "@studio/lib/format";
import type { Check } from "@/api/types";
import { href } from "@/app/router";
import { ArmButton } from "@/domain/ArmButton";
import { clockTime } from "@/domain/format";
import { isOverridden, listed, overriddenNames } from "@/domain/overrides";
import { inFlight, PHASES, toneColor } from "@/domain/phases";
import { Reading } from "@/domain/Value";
import { CommandButton, tables, useBoard, useLink, useLive, useRefusal, useTableVersion } from "@/live";
import styles from "./flight.module.css";
import { summaryOf } from "./summary";

/** What matters in this phase, always in the same place and of the same height. */
export function Stage() {
  const phase = useBoard((b) => b.phase);
  if (phase === "ARMED") return <Armed />;
  if (phase === "LANDED") return <Landed />;
  return inFlight(phase) ? <Flying /> : <Ground />;
}

/** As many as there is room for. */
const SHOWN = 3;

const isOpen = (check: Check): boolean => (check.status === "fail" || check.status === "warn" || check.status === "unknown") && !isOverridden(check);
const URGENCY = { fail: 0, warn: 1, unknown: 2, busy: 3, ok: 4 };

/** On the ground, safe: what is not ready, and arming. */
function Ground() {
  const checks = useLive((s) => s.checks);
  const refusal = useRefusal("arm");
  const open = (checks?.auto ?? []).filter(isOpen).sort((a, b) => URGENCY[a.status] - URGENCY[b.status]);
  const own = checks?.open ?? 0;
  const overridden = checks?.overridden ?? 0;
  const more = open.length - SHOWN;
  return (
    <Panel title="Before arming" className={styles.stage} actions={<a href={href("preflight")}>All checks</a>}>
      <ul className={styles.open}>
        {open.slice(0, SHOWN).map((check) => (
          <Open key={check.id} check={check} />
        ))}
        <li className={styles.rest}>
          {open.length === 0 && (overridden > 0 ? "Nothing else is open. " : "All checks passed. ")}
          {more > 0 && `And ${more} more. `}
          {own > 0 && `${plural(own, "own item")} not ticked.`}
          {overridden > 0 && <strong className={styles.overridden}> {overridden} overridden.</strong>}
        </li>
      </ul>
      <div className={styles.buttons}>
        <ArmButton />
        <CommandButton name="zero">Set zero here</CommandButton>
      </div>
      <p className={styles.about} data-refused={refusal !== null || undefined}>
        {refusal ?? "Set zero on the pad: altitude and gyro start from there. Keep the rocket still for 2 seconds."}
      </p>
    </Panel>
  );
}

function Open({ check: { title, value, status, detail } }: { check: Check }) {
  const Mark = status === "fail" ? ErrorIcon : WarningIcon;
  return (
    <li {...tip(detail)}>
      <Mark size={13} style={{ color: toneColor(status === "fail" ? "danger" : "warn") }} />
      <span className="truncate">{title}</span>
      <span className="truncate dim">{value ?? (status === "fail" ? "Fault" : "Not known")}</span>
    </li>
  );
}

function Armed() {
  const overridden = useLive((s) => overriddenNames(s.checks));
  const waited = useBoard((b) => b.t !== null && b.phases.length > 0 ? clockTime(b.t - b.phases.at(-1)!.t) : null);
  return (
    <Panel title="Armed" className={styles.stage} actions={<a href={href("preflight")}>All checks</a>}>
      <p className={styles.headline} style={{ color: toneColor("warn") }}>
        Waiting for the launch
      </p>
      <p className="dim">
        For <span className="num live">{waited}</span>
      </p>
      {overridden && overridden.length > 0 && (
        <p className={styles.about}>
          <strong className={styles.overridden}>Overridden:</strong> {listed(overridden)}
        </p>
      )}
      <p className={styles.about}>From the launch on the rocket steers. It releases the parachute by itself. Keep away from the rocket.</p>
      <p className={styles.about}>
        To make it safe, press DISARM at the top right or <KeyHint keys="mod+." />
      </p>
    </Panel>
  );
}

function Flying() {
  const phase = useBoard((b) => b.phase)!;
  const deployed = useBoard((b) => b.deployed);
  const time = useBoard((b) => {
    const launch = b.phases.find((p) => p.phase === "BOOST")?.t;
    return launch === undefined || b.t === null ? null : (b.t - launch).toFixed(1);
  });
  return (
    <Panel title="In flight" className={styles.stage}>
      <div>
        <h3 className="section">Since launch</h3>
        <p className={styles.clock}>
          <span className="num live">{time}</span>
          <span className="dim"> s</span>
        </p>
      </div>
      <p className={styles.headline} style={{ color: toneColor(PHASES[phase].tone) }}>
        {PHASES[phase].word}
      </p>
      <p className={styles.about}>{PHASES[phase].about}</p>
      <p className={styles.chute} data-released={deployed || undefined}>
        <ParachuteIcon size={15} />
        {deployed ? "Parachute released" : "Parachute not released yet"}
      </p>
    </Panel>
  );
}

function Landed() {
  const phases = useBoard((b) => b.phases)!;
  const highest = useBoard((b) => b.highest);
  const replay = useLink((l) => l.source === "replay");
  const version = useTableVersion("fast", 1);
  const summary = useMemo(() => summaryOf(tables.fast, phases), [phases, version]);
  return (
    <Panel title="Landed" className={styles.stage} actions={<a href={href("flights")}>Open Flights</a>}>
      <div className={styles.summary}>
        <Reading label="Highest point" value={highest} of="altitude" size="lg" />
        <Reading
          label="In the air" value={summary?.air} of="seconds" size="lg"
          hint="From the launch until the altitude stopped changing. The board reports the landing a few seconds later, once it is sure."
        />
        <Reading label="Fastest climb" value={summary?.fastest} of="climb" size="md" />
        <Reading label="Largest tilt" value={summary?.tilt} of="angle" size="md" hint="On the way up" />
      </div>
      <p className={styles.about}>
        {replay
          ? "This is a replay. The recording itself is under Flights."
          : "The recording is under Flights once you disconnect, the log on the SD card once the board has been switched off and on."}
      </p>
    </Panel>
  );
}
