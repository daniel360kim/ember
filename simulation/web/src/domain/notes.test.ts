import { expect, test } from "vitest";
import { notesFrom } from "./notes";

test("remarks that were stored as sentences get the keys they have today", () => {
  const keyOf = (sentence: string) => notesFrom([sentence])[0]!.key;
  expect(notesFrom([{ key: "edge", text: "fins span ended at the end" }, "an ideal autopilot steers every design"])).toEqual([{ key: "edge", text: "fins span ended at the end" }, { key: "", text: "an ideal autopilot steers every design" }]);
  expect(keyOf("thrust_scale = 1.31 is 5.6 times its usual spread away from 1; look for an error in the vehicle file or in the record")).toBe("unusual");
  expect(keyOf("the fit has not converged; allow more iterations")).toBe("unfinished");
  expect(keyOf("the simulation depends on the parameters in such a crooked way that the uncertainties are rough estimates only")).toBe("crooked");
  expect(keyOf("the forces on the rocket differ from the simulated ones by about 40% at times, which none of these parameters can explain; look for an error in the thrust curve")).toBe("contradiction");
  expect(keyOf("gimbal_backlash has run into its limit of 0")).toBe("limit");
  expect(keyOf("the opposite value explains the record as well: gimbal_gain.y. The quantities in it do not show the direction")).toBe("opposite");
  expect(keyOf("fins span ended at the lower end of its range, 30 mm; with more room the design may get better")).toBe("edge");
  expect(keyOf("no design keeps all limits. In the closest one min_stability is 0.9 instead of at least 1.5")).toBe("limits");
  expect(keyOf("the mass of 'main' is the measured one and does not follow changes of its parts; remove 'measured' to have it computed")).toBe("fixed");
});
