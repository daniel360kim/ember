import { useEffect, useState } from "react";
import { Badge, Button, LockIcon, StatusDot, UnlockIcon } from "@studio/ui";
import type { ChuteServo } from "@/api/types";
import { ConfirmWord } from "@/domain/ConfirmWord";
import { clockTime, show } from "@/domain/format";
import { StepField } from "@/domain/StepField";
import { CommandButton, useBoard, useCommand } from "@/live";
import { useDraft, useHold, useServos } from "./hooks";
import { focusServo, NumberRow, ServoCard } from "./ServoCard";
import { ServoScale } from "./ServoScale";
import styles from "./servos.module.css";

/** The servo that lets the parachute go. It moves only after the word DEPLOY, and back to where it holds without one. */
export function ChuteCard() {
  const servos = useServos();
  const { storable, powered, chuteOpen, chuteUnlocked } = servos;
  const { saved: _, calibrated: _measured, ...numbers } = servos.chute;
  const draft = useDraft<Omit<ChuteServo, "saved" | "calibrated">>(numbers);
  const hold = useHold("chute");
  const unlock = useCommand("chute_unlock");
  const test = useCommand("deploy_test");
  const [asking, setAsking] = useState<"unlock" | "test" | null>(null);
  const { now, saved, changes, edit } = draft;
  const angle = servos.angle.chute;
  const unlocked = chuteUnlocked > 0;
  /** It has let go in flight, as it should. */
  const released = useBoard((b) => b.phase === "APOGEE" || b.phase === "DESCENT" || b.phase === "LANDED") && chuteOpen;
  const builtIn = storable ? null : "This firmware has the number in its source and cannot be told another one";
  const outside = [["stowed", now.stowed], ["released", now.released]].find(([, at]) => (at as number) < now.low || (at as number) > now.high);
  const row = (which: "stowed" | "released", label: string) => (
    <NumberRow
      label={label} value={now[which]} edited={changes?.[which] !== undefined} locked={builtIn} onChange={(v) => edit({ [which]: v })}
      onHere={() => hold.here() !== null && edit({ [which]: hold.here()! })}
    />
  );
  const close = () => setAsking(null);
  // The button that had the keyboard is gone, and what comes next is an angle.
  useEffect(() => {
    if (unlocked && document.activeElement === document.body) focusServo("chute");
  }, [unlocked]);
  return (
    <ServoCard
      servo="chute" connector="J9" title="Parachute servo" about="Holds the parachute and lets it go" alarm={chuteOpen && !released} draft={draft} hold={hold}
      state={!chuteOpen ? <StatusDot tone="ok">Stowed</StatusDot> : released ? <StatusDot tone="ok">Released in flight</StatusDot> : <Badge tone="danger">Not stowed: does not hold the parachute</Badge>}
      numbers={
        <>
          {row("stowed", "Stowed")}
          {row("released", "Released")}
        </>
      }
      scale={
        <ServoScale
          limits={[saved.low, saved.high]} edited={changes && (changes.low !== undefined || changes.high !== undefined) ? [now.low, now.high] : null} working={[now.stowed, now.released]}
          marks={[now.stowed, now.released]} now={angle}
          warning={outside ? { tone: "warn", text: `The ${outside[0]} angle, ${show(outside[1] as number, "servo")}, lies outside the limits.` } : null}
          legend={{
            now: <>Now <span className="num live">{show(angle, "servo")}</span></>,
            working: (
              <span>
                Stowed at <span className="num">{show(now.stowed, "servo")}</span>, released at <span className="num">{show(now.released, "servo")}</span>
              </span>
            ),
          }}
        />
      }
    >
      <StepField
        label="Servo angle" size="lg" value={angle} actual={angle} min={saved.low} max={saved.high} integer={!storable} steps={storable ? [5, 1, 0.1] : [5, 1]}
        disabled={hold.refusal ?? (unlocked ? null : "Locked, because moving it can let the parachute go")}
        positions={[{ label: "Stowed", value: saved.stowed }, { label: "Released", value: saved.released }]} onChange={hold.hold}
        remark={hold.failure ? { text: hold.failure, tone: "danger" } : powered === false ? { text: "No battery: the number changes, the servo does not move", tone: "warn" } : null}
      />
      <div className={styles.chute}>
        {unlocked ? (
          <CommandButton name="chute_lock" icon={LockIcon}>
            Lock <span className="num live">{clockTime(chuteUnlocked)}</span>
          </CommandButton>
        ) : (
          <Button icon={UnlockIcon} disabled={unlock.refusal !== null} onClick={() => setAsking("unlock")}>
            Unlock
          </Button>
        )}
        <CommandButton name="chute_stow" variant={chuteOpen ? "primary" : "default"}>
          Stow
        </CommandButton>
        <Button variant="danger" disabled={test.refusal !== null} onClick={() => setAsking("test")}>
          Release for 3 seconds
        </Button>
      </div>
      {asking === "unlock" && (
        <ConfirmWord title="Unlock the parachute servo" word="DEPLOY" action="Unlock" pointless={unlock.refusal} onConfirm={(confirm) => unlock.run({ confirm })} onClose={close}>
          For ten minutes it can be moved to any angle, here and in the calibration. Moving it can let the parachute go: take it out first, or keep the nose cone on by hand.
        </ConfirmWord>
      )}
      {asking === "test" && (
        <ConfirmWord title="Release the parachute" word="DEPLOY" action="Release" pointless={test.refusal} onConfirm={(confirm) => test.run({ confirm })} onClose={close}>
          The servo goes to {show(saved.released, "servo")} at once and back to {show(saved.stowed, "servo")} after three seconds. A packed parachute comes out. Keep hands and face away from the nose cone.
          {powered === false && " There is no battery now, so nothing will move."}
        </ConfirmWord>
      )}
    </ServoCard>
  );
}
