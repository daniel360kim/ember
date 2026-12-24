import { expect, test } from "vitest";
import { flightsText } from "./Differences";
import type { Against } from "./ranking";

const versus = (onlyThis: number, onlyOther: number, chance: number): Against => ({ other: "LQR", onlyThis, onlyOther, both: 100, chance, angle: "tilt", difference: () => null });

test("says who loses what the other one holds, without naming zero flights", () => {
  expect(flightsText(versus(0, 0, 1), 0.93)).toBe("Both hold the same flights. Better in 93 % of the flights that both hold.");
  expect(flightsText(versus(1, 0, 1), null)).toBe("Holds 1 flight that LQR loses, which could be chance.");
  expect(flightsText(versus(0, 4, 0.12), null)).toBe("Loses 4 flights that LQR holds, which could be chance.");
  expect(flightsText(versus(20, 4, 0.001), null)).toBe("Holds 20 flights that LQR loses and loses 4 flights that it holds, which is not chance.");
});
