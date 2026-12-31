import type { Tone } from "@studio/ui";
import type { TestInfo, Tests } from "@/api/types";

/** What the board cannot know about the tests that move or sound something, by the number the firmware gives them. */
interface Actuator {
  /** What is about to happen. */
  warning: string;
  action: string;
  question: string;
}

const ACTUATORS: Record<number, Actuator> = {
  8: {
    warning: "The nozzle swings to both sides, first in x, then in y. Keep fingers and cables away from it.",
    action: "Move the nozzle",
    question: "Did the nozzle move smoothly to both sides, in x and in y?",
  },
  9: { warning: "The buzzer chirps three times. It is loud close to your ear.", action: "Sound the buzzer", question: "Did you hear three chirps?" },
  10: { warning: "The light on the board changes its color four times. Look at it before you start.", action: "Show the colors", question: "Did you see red, green, blue and white?" },
};
const SOME_ACTUATOR: Actuator = { warning: "Something on the rocket will move or sound. Keep your hands away.", action: "Start", question: "Did it work as it should?" };

export const actuatorOf = (test: Pick<TestInfo, "id">): Actuator => ACTUATORS[test.id] ?? SOME_ACTUATOR;

/** Tests whose failure does not stand against a flight. */
const NOT_NEEDED = new Set(["radio init"]);

/** The board has done its part, and only the person knows whether it worked. */
export const isAsking = (test: TestInfo): boolean => test.actuator && test.verdict === "pass" && test.seen === null;

export const hasFailed = (test: TestInfo): boolean => test.verdict === "fail" || test.verdict === "refused" || test.verdict === "lost" || test.seen === false;

/** A failure that has to be looked into before a flight. */
export const countsAgainst = (test: TestInfo): boolean => hasFailed(test) && !NOT_NEEDED.has(test.name);

export const hasPassed = (test: TestInfo): boolean => test.verdict === "pass" && (!test.actuator || test.seen === true);

/** The state of a test in a word or two. */
export function stateOf(test: TestInfo, { running, queue }: Pick<Tests, "running" | "queue">): { word: string; tone: Tone } {
  if (running === test.id || test.verdict === "running") return { word: "Running", tone: "accent" };
  if (queue.includes(test.id)) return { word: "Waiting", tone: "neutral" };
  if (test.seen === false) return { word: "Does not work", tone: "danger" };
  if (isAsking(test)) return { word: "Your answer", tone: "accent" };
  const bad: Tone = NOT_NEEDED.has(test.name) ? "warn" : "danger";
  switch (test.verdict) {
    case null:
      return { word: "Not run", tone: "neutral" };
    case "pass":
      return { word: test.actuator ? "Works" : "Passed", tone: "ok" };
    case "skip":
      return { word: "Skipped", tone: "neutral" };
    case "refused":
      return { word: "Refused", tone: bad };
    case "lost":
      return { word: "No answer", tone: bad };
    default:
      return { word: "Failed", tone: bad };
  }
}

/** Tests by group, in the order of the station. */
export function grouped(list: readonly TestInfo[]): { name: TestInfo["group"]; tests: TestInfo[] }[] {
  const groups = new Map<TestInfo["group"], TestInfo[]>();
  for (const test of list) groups.set(test.group, [...(groups.get(test.group) ?? []), test]);
  return [...groups].map(([name, tests]) => ({ name, tests }));
}
