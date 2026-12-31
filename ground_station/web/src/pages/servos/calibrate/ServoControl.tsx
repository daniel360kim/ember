import { useRef, useState } from "react";
import { useEnduring, useLatest } from "@studio/lib/dom";
import { Button, Notice } from "@studio/ui";
import type { ServoName, Servos } from "@/api/types";
import { show } from "@/domain/format";
import { StepField, type NamedPosition } from "@/domain/StepField";
import { CommandButton, run, useRefusal } from "@/live";
import { RELEASED_FIRMWARE, WHOLE } from "./arithmetic";
import { Outcome } from "./StepView";
import styles from "./calibrate.module.css";

/**
 * Puts a servo to an angle. While one command is under way only the newest wish waits for its turn, so that held buttons
 * neither pile up nor overtake each other. `onStands` hears where it has been put.
 */
export function useHold(servo: ServoName, onStands?: (angle: number) => void): { hold: (angle: number) => void; problem: string | null } {
  const [problem, setProblem] = useState<string | null>(null);
  const wanted = useRef<number | null>(null);
  const busy = useRef(false);
  const stands = useLatest(onStands);
  const hold = async (angle: number) => {
    wanted.current = angle;
    if (busy.current) return;
    busy.current = true;
    while (wanted.current !== null) {
      const next = wanted.current;
      wanted.current = null;
      const { ok, message } = await run("servo_hold", { servo, angle: next });
      setProblem(ok ? null : message);
      if (ok) stands.current?.(next);
    }
    busy.current = false;
  };
  return { hold: (angle) => void hold(angle), problem };
}

/** Longer than a servo and the telemetry need to follow, ms. */
const FOLLOWS = 1500;

/** Whether a servo has been told to stand somewhere else for a while: by somebody else, or because the board was restarted. */
export function useAstray(servos: Servos, servo: ServoName, angle: number): boolean {
  const now = servos.angle[servo];
  return useEnduring(now !== null && Math.abs(now - angle) > servos.step / 2 + 0.05, FOLLOWS);
}

/** A servo that has to stand still at an angle for a step, and a way to put it there when it does not. */
export function Holds({ servos, servo, angle }: { servos: Servos; servo: ServoName; angle: number }) {
  const refusal = useRefusal("servo_hold");
  const { hold, problem } = useHold(servo);
  const astray = useAstray(servos, servo, angle);
  return (
    <div className={styles.control}>
      <Outcome label="The servo stands at" value={show(servos.angle[servo], "servo")} live />
      {(problem ?? refusal) !== null ? (
        <Notice tone="danger">{problem ?? refusal}</Notice>
      ) : (
        astray && (
          <Notice tone="warn" actions={<Button size="sm" onClick={() => hold(angle)}>Put it to {show(angle, "servo")}</Button>}>
            For this step it has to stand at {show(angle, "servo")}.
          </Notice>
        )
      )}
      <Reach servos={servos} servo={servo} needs={[angle, angle]} />
    </div>
  );
}

interface ServoControlProps {
  servos: Servos;
  servo: ServoName;
  label: string;
  /** Where it has to stand for this step; the angle that comes out of it. Without it, the servo is just driven around. */
  value?: number;
  onStands?: (angle: number) => void;
  positions?: readonly NamedPosition[];
  /** How far this step has to go. When the limits on the board are closer, it offers to widen them. */
  needs?: readonly [number, number];
  /** Ends that have been found already, if they are closer than the limits on the board. */
  within?: readonly [number, number];
}

/** The exact angle of one servo, in steps or typed, with everything that can be in its way. */
export function ServoControl({ servos, servo, label, value, onStands, positions, needs, within = WHOLE }: ServoControlProps) {
  const refusal = useRefusal("servo_hold");
  const { hold, problem } = useHold(servo, onStands);
  const now = servos.angle[servo];
  const astray = useAstray(servos, servo, value ?? now ?? 0) && value !== undefined && refusal === null;
  const { low, high } = servos[servo];
  return (
    <div className={styles.control}>
      <StepField
        label={label} size="lg" scale value={value ?? now} actual={now} actualLabel="Servo now"
        min={Math.max(low, within[0])} max={Math.min(high, within[1])} steps={servos.step < 1 ? [5, 1, 0.1] : [10, 5, 1]}
        positions={positions} disabled={refusal} onChange={hold}
      />
      {problem && <Notice tone="danger">{problem}</Notice>}
      {astray && (
        <Notice tone="warn" actions={<Button size="sm" onClick={() => hold(value)}>Put it to {show(value, "servo")}</Button>}>
          The servo does not stand there now.
        </Notice>
      )}
      <Reach servos={servos} servo={servo} needs={needs ?? [low, high]} />
    </div>
  );
}

/** The board stops a servo at its limits during a calibration, too. Where a step has to go further, this says so and offers to allow it. */
export function Reach({ servos, servo, needs }: { servos: Servos; servo: ServoName; needs: readonly [number, number] }) {
  const { low, high } = servos[servo];
  const [least, most] = servos.storable || servo === "chute" ? WHOLE : RELEASED_FIRMWARE;
  const wide = { low: Math.max(least, Math.min(low, needs[0])), high: Math.min(most, Math.max(high, needs[1])) };
  if (wide.low === low && wide.high === high) return null;
  return (
    <Notice
      actions={
        <CommandButton name="save_servo" args={{ servo, ...wide }} size="sm">
          Allow {show(wide.low, "servo")} to {show(wide.high, "servo")}
        </CommandButton>
      }
    >
      The board stops this servo at {show(low, "servo")} and {show(high, "servo")} now. This step has to go further.
    </Notice>
  );
}
