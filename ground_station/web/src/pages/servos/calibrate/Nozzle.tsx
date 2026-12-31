import { useEffect, useState } from "react";
import { useLatest } from "@studio/lib/dom";
import type { Servos } from "@/api/types";
import { show } from "@/domain/format";
import { run } from "@/live";
import { useLiveStore } from "@/live/store";
import { clamp } from "./arithmetic";
import { Frame } from "./Calibrate";
import { EMPTY, isKnown, numbersOf, useDrafts, type ServoDraft } from "./draft";
import { nozzleSteps, placesFor, SERVO_NAMES, type Step } from "./plan";
import type { Session } from "./session";
import { Steps, type StepState } from "./Steps";
import { Horn, Limits, Straight, Travel } from "./steps/Deflecting";
import { batteryGone, Marks, Prepare } from "./steps/Prepare";
import { Along, Ends, Turn, TurnHorn } from "./steps/Rotation";
import { Done, Save, unsaved } from "./steps/Save";
import { Steering } from "./steps/Steering";

interface NozzleProps {
  servos: Servos;
  draftKey: string;
  onClose: () => void;
}

export function Nozzle({ servos, draftKey, onClose }: NozzleProps) {
  const { mount, storable } = servos;
  const { kind } = mount;
  const draft = useDrafts((s) => s.drafts[draftKey]) ?? EMPTY;
  const { change, forget } = useDrafts.getState();
  const steps = nozzleSteps(kind);
  // It always opens with the first step: whether the motor is out has to be asked again each time.
  const [open, setOpen] = useState("prepare");
  const [safe, setSafe] = useState(false);
  const [problem, setProblem] = useState<string | null>(null);
  const at = steps.find((s) => s.id === open) ?? steps[0]!;
  // In that step a key may hold the mount, and the servo would push against it.
  useStraightAfterwards(at.id !== "j6.horn" || kind !== "polar");

  const numbers = {
    j6: numbersOf(kind, "j6", servos.j6, draft.j6, mount.limit, storable),
    j7: numbersOf(kind, "j7", servos.j7, draft.j7, mount.limit, storable),
  };
  const go = (id: string) => {
    const step = steps.find((s) => s.id === id)!;
    setOpen(id);
    if (step.what !== "prepare") change(draftKey, { step: step.what === "done" ? undefined : id });
    void place(step);
  };
  /** Puts both servos where the step begins. */
  const place = async (step: Step) => {
    setProblem(null);
    // What the step before has just noted down is in the store, and not in this rendering yet.
    const latest = useDrafts.getState().drafts[draftKey] ?? EMPTY;
    const of = (servo: "j6" | "j7") => numbersOf(kind, servo, servos[servo], latest[servo], mount.limit, storable);
    for (const [servo, angle] of placesFor(step, kind, of("j6"), of("j7"), step.servo && latest[step.servo][step.what === "horn" ? "horn" : "trying"]) ?? []) {
      const { low, high } = servos[servo];
      const to = clamp(storable ? angle : Math.round(angle), [low, high]);
      if (servos.held[servo] && servos.angle[servo] === to) continue;
      const { ok, message } = await run("servo_hold", { servo, angle: to });
      if (!ok) return setProblem(message);
    }
  };
  const session: Session = {
    steps, at, go, problem: batteryGone(servos, at) ?? problem, kind, servos, draft, numbers,
    change: (part) => change(draftKey, part),
    changeServo: (servo, part) => change(draftKey, { [servo]: { ...(useDrafts.getState().drafts[draftKey] ?? EMPTY)[servo], ...part } }),
  };
  const startOver = () => {
    forget(draftKey);
    setProblem(null);
  };
  return (
    <Frame
      title="Calibrate the nozzle" detail={`${kind === "polar" ? "Polar" : "X/Y"} mount. ${storable ? "Nothing is saved until you press a button that says so." : "This firmware keeps no calibration."}`} onClose={onClose}
      steps={<Steps steps={steps} at={at} stateOf={(step) => stateOf(step, session, at.what !== "prepare")} onOpen={go} />}
    >
      <StepOf key={at.id} session={session} safe={safe} onSafe={setSafe} onStartOver={startOver} onClose={onClose} />
    </Frame>
  );
}

interface StepOfProps {
  session: Session;
  safe: boolean;
  onSafe: (safe: boolean) => void;
  onStartOver: () => void;
  onClose: () => void;
}

function StepOf({ session, safe, onSafe, onStartOver, onClose }: StepOfProps) {
  const { what, servo = "j6" } = session.at;
  switch (what) {
    case "marks":
      return <Marks session={session} />;
    case "horn":
      return session.kind === "polar" && servo === "j6" ? <TurnHorn session={session} /> : <Horn session={session} servo={servo} />;
    case "straight":
      return <Straight session={session} servo={servo} />;
    case "travel":
      return <Travel session={session} servo={servo} />;
    case "limits":
      return <Limits session={session} servo={servo} />;
    case "ends":
      return <Ends session={session} />;
    case "along":
      return <Along session={session} />;
    case "turn":
      return <Turn session={session} />;
    case "save":
      return <Save session={session} />;
    case "steering":
      return <Steering session={session} />;
    case "done":
      return <Done session={session} onClose={onClose} />;
    default:
      return <Prepare session={session} safe={safe} onSafe={onSafe} onStartOver={onStartOver} />;
  }
}

/** Which number a step works out. */
const OUTCOME: Partial<Record<Step["what"], keyof ServoDraft & ("center" | "ratio")>> = { straight: "center", along: "center", travel: "ratio", turn: "ratio" };

/** What the list of steps says about one, and whether it can be opened already. */
function stateOf(step: Step, session: Session, begun: boolean): StepState {
  const { steps, servos, draft, numbers } = session;
  const closed = begun ? closedBecause(steps.slice(0, steps.indexOf(step)), session) : step.what === "prepare" ? null : "Begin first";
  const { servo, what } = step;
  if (!servo) {
    const finished = { save: !closed && !Object.values(unsaved(session)).some(Boolean), steering: draft.seen.x === "away" && draft.seen.y === "away" };
    return { closed, own: what in finished && finished[what as keyof typeof finished] };
  }
  const { center, ratio, low, high } = numbers[servo];
  const outcome = OUTCOME[what];
  if (outcome) {
    const text = outcome === "center" ? show(center, "servo") : ratio.toFixed(2);
    return { closed, own: draft[servo][outcome] !== undefined, result: isKnown(outcome, servos[servo], draft[servo]) ? text : undefined };
  }
  if (what === "horn") return { closed };
  const touched = draft[servo].low !== undefined || draft[servo].high !== undefined;
  const known = what === "ends" ? touched || servos.j6.saved : isKnown("center", servos[servo], draft[servo]) && isKnown("ratio", servos[servo], draft[servo]);
  return { closed, own: touched, result: known ? `${low.toFixed(0)}° to ${high.toFixed(0)}°` : undefined };
}

/** The first thing among earlier steps that is still missing. */
function closedBecause(earlier: Step[], session: Session): string | null {
  const { servos, draft, kind } = session;
  for (const { what, servo, title } of earlier) {
    const outcome = OUTCOME[what];
    if (servo && outcome && !isKnown(outcome, servos[servo], draft[servo])) return `First: ${SERVO_NAMES[kind][servo]}, ${title}`;
    if (what === "save" && servos.storable && Object.values(unsaved(session)).some(Boolean)) return "Save first";
    if (what === "steering" && !(draft.seen.x === "away" && draft.seen.y === "away")) return "Check the steering first";
  }
  return null;
}

/** Whoever leaves in the middle of a step does not leave a servo pressing against something: the nozzle goes back to straight. */
function useStraightAfterwards(may: boolean): void {
  const free = useLatest(may);
  useEffect(
    () => () => {
      if (!free.current) return;
      const state = useLiveStore.getState().state;
      if (state && !state.can.center && (state.servos.held.j6 || state.servos.held.j7)) void run("center");
    },
    [free],
  );
}
