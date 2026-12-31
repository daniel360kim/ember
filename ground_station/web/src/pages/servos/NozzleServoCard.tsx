import { Badge, Segmented, tip } from "@studio/ui";
import type { NozzleServo } from "@/api/types";
import { show } from "@/domain/format";
import { StepField } from "@/domain/StepField";
import { limitWarning, meaningOf, OLD_FIRMWARE, SERVOS, travelOf, workingRange, type NozzleName } from "./angles";
import { useDraft, useHold, useServos } from "./hooks";
import { NumberRow, ServoCard } from "./ServoCard";
import { ServoScale } from "./ServoScale";
import styles from "./servos.module.css";

/** J6 or J7. */
export function NozzleServoCard({ servo }: { servo: NozzleName }) {
  const servos = useServos();
  const { mount, storable, powered } = servos;
  const { saved: _, calibrated: _measured, ...numbers } = servos[servo];
  const draft = useDraft<Omit<NozzleServo, "saved" | "calibrated">>(numbers);
  const hold = useHold(servo);
  const { now, saved, changes, edit } = draft;
  const angle = servos.angle[servo];
  const { title, about } = SERVOS[mount.kind][servo];
  const travel = travelOf(servo, mount);
  const working = workingRange(now, travel);
  const range = storable ? { min: saved.low, max: saved.high } : { min: Math.max(saved.low, OLD_FIRMWARE.low), max: Math.min(saved.high, OLD_FIRMWARE.high) };
  const builtIn = storable ? null : "This firmware has the number in its source and cannot be told another one";
  return (
    <ServoCard
      servo={servo} connector={servo.toUpperCase()} title={title} about={about} draft={draft} hold={hold}
      state={
        servos.held[servo] && (
          <span {...tip("It stays at this angle until the nozzle is moved or centered")}>
            <Badge tone="accent">Held here</Badge>
          </span>
        )
      }
      numbers={
        <>
          <NumberRow
            label="Center" value={now.center} edited={changes?.center !== undefined} locked={builtIn} onChange={(center) => edit({ center })}
            onHere={() => hold.here() !== null && edit({ center: hold.here()! })}
          />
          <NumberRow label="Ratio" value={now.ratio} edited={changes?.ratio !== undefined} locked={builtIn} min={0.2} max={12} unit="" onChange={(ratio) => edit({ ratio })}>
            <span className={styles.help}>{mount.kind === "polar" && servo === "j6" ? "servo degrees for 1° of rotation" : "servo degrees for 1° of the nozzle"}</span>
          </NumberRow>
          <div className={styles.row} data-edited={changes?.sign !== undefined || undefined} {...tip(builtIn ?? undefined)}>
            <span>Direction</span>
            <Segmented
              label="Direction" size="sm" value={now.sign} onChange={(sign) => edit({ sign })}
              options={[{ value: 1, label: "Normal", disabled: !storable }, { value: -1, label: "Reversed", disabled: !storable }]}
            />
          </div>
        </>
      }
      scale={
        <ServoScale
          limits={[saved.low, saved.high]} edited={changes && (changes.low !== undefined || changes.high !== undefined) ? [now.low, now.high] : null} working={working} marks={[now.center]} now={angle}
          warning={limitWarning(servo, mount, now)}
          legend={{
            now: <>Now <span className="num live">{angle === null ? "" : meaningOf(servo, mount.kind, saved, angle)}</span></>,
            working: (
              <>
                {travel === 90 ? "Every direction needs" : `Nozzle ±${mount.limit}° needs`} <span className="num">{show(working[0], "servo")} to {show(working[1], "servo")}</span>
              </>
            ),
          }}
        />
      }
    >
      <StepField
        label="Servo angle" size="lg" value={angle} actual={angle} {...range} integer={!storable} steps={storable ? [5, 1, 0.1] : [5, 1]} disabled={hold.refusal}
        positions={[{ label: "Center", value: saved.center }]} onChange={hold.hold}
        remark={hold.failure ? { text: hold.failure, tone: "danger" } : powered === false ? { text: "No battery: the number changes, the servo does not move", tone: "warn" } : null}
      />
    </ServoCard>
  );
}
