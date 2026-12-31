import type { CheckStatus, State } from "@/api/types";
import { href, type PageId } from "@/app/router";
import { show } from "@/domain/format";
import { inFlight } from "@/domain/phases";
import type { Tone } from "@studio/ui";

export interface LampState {
  title: string;
  word: string;
  tone: Tone;
  hint?: string;
  href?: string;
}

const TONES: Record<CheckStatus, Tone> = { ok: "ok", warn: "warn", fail: "danger", busy: "neutral", unknown: "neutral" };

/**
 * The state of what has to work, in words. What is good and what is not is what the checks of the station say; some of them end
 * with the launch, and then the lamp has no opinion. A lamp leads somewhere only when something can be done there now.
 */
export function lampsOf({ board, checks, servos }: Pick<State, "board" | "checks" | "servos">): LampState[] {
  const flying = inFlight(board.phase);
  const lamp = (id: string, title: string, word: string, page: PageId, tone?: Tone): LampState => {
    const check = checks.auto.find((c) => c.id === id);
    const shown = tone ?? (check ? TONES[check.status] : "neutral");
    const helps = !flying && (shown === "warn" || shown === "danger");
    return { title, word, tone: shown, hint: check?.detail || undefined, href: helps ? href(page) : undefined };
  };
  const { battery } = board;
  const check = (id: string) => checks.auto.find((c) => c.id === id);
  // On the bench a board without a battery is nothing unusual.
  const plain = battery?.state === "none" && !board.armed;
  const unreleased = board.phase === "DESCENT" && !board.deployed;
  return [
    lamp("card", "SD card", cardWord(board, check("card")?.status === "fail"), "preflight"),
    lamp("sensors", "Sensors", check("sensors")?.status === "fail" ? (check("sensors")?.value ?? "Fault") : "Working", "preflight"),
    unreleased ? lamp("chute", "Parachute", "Not released", "servos", "danger")
    : board.deployed ? lamp("chute", "Parachute", "Released", "servos", "accent")
    : lamp("chute", "Parachute", servos.chuteOpen ? "Not stowed" : "Stowed", "servos"),
    lamp("nozzle", "Nozzle", board.steering ? "Steering" : nozzleWord(board, servos), "servos", board.steering ? "accent" : undefined),
    // A sensor that does not answer reports no movement either.
    lamp("still", "Motion", board.sensorError ? "Not known" : board.still ? "Still" : "Moving", "preflight"),
    lamp("battery", "Battery", battery ? BATTERY[battery.state](show(battery.volts, "volts")) : "Not known", "preflight", plain ? "neutral" : undefined),
  ];
}

const BATTERY = { ok: (volts: string) => volts, low: (volts: string) => `Low, ${volts}`, empty: (volts: string) => `Empty, ${volts}`, unmeasured: () => "Not measured", none: () => "USB only" };

function cardWord({ sdCard, logging, phase }: State["board"], failed: boolean): string {
  if (!sdCard) return "Missing";
  if (logging === "logging") return "Logging";
  if (failed) return "Not logging";
  return phase === "LANDED" ? "Log closed" : "Ready";
}

function nozzleWord({ gimbal }: State["board"], { held }: State["servos"]): string {
  if (held.j6 || held.j7) return "Held";
  return gimbal && Math.hypot(...gimbal) > 0.1 ? "Off center" : "Centered";
}
