import { useState } from "react";
import type { Check, Checks } from "../api/types";
import { useCommand, useLive } from "../live";
import { Button, tip, type ButtonProps } from "@studio/ui";
import { ConfirmWord, type NotReady } from "./ConfirmWord";

/** What the checks of the station and the operator's own list still object to, the worst first. */
export function notReadyFrom({ auto, manual }: Pick<Checks, "auto" | "manual">): NotReady[] {
  const of = (status: Check["status"], tone: "warn" | "danger") => auto.filter((c) => c.status === status).map(({ id, title, value, detail }) => ({ id, title, detail: value ? `${value}. ${detail}` : detail, tone }));
  return [
    ...of("fail", "danger"),
    ...of("warn", "warn"),
    ...of("unknown", "warn"),
    ...of("busy", "warn"),
    ...manual.filter((m) => !m.done).map(({ id, text }) => ({ id: `manual.${id}`, title: text, detail: "Not ticked", tone: "warn" as const })),
  ];
}

/** Arms the rocket, after showing what is not ready and asking for the word. */
export function ArmButton({ children = "Arm", ...props }: Omit<ButtonProps, "onClick" | "disabled" | "busy">) {
  const { run, busy, refusal } = useCommand("arm");
  const [asking, setAsking] = useState(false);
  const checks = useLive((s) => s.checks);
  return (
    <span {...tip(refusal ?? undefined)}>
      <Button variant="primary" {...props} busy={busy && !asking} disabled={refusal !== null} style={{ ...props.style, ...(refusal !== null && { pointerEvents: "none" }) }} onClick={() => setAsking(true)}>
        {children}
      </Button>
      {asking && (
        <ConfirmWord title="Arm the rocket" word="ARM" action="Arm" notReady={checks ? notReadyFrom(checks) : []} pointless={refusal} onConfirm={(confirm) => run({ confirm })} onClose={() => setAsking(false)}>
          The flight computer starts to look for the launch. From then on it steers, and it releases the parachute by itself. Keep away from the motor and the parachute.
        </ConfirmWord>
      )}
    </span>
  );
}
