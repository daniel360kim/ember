// @vitest-environment jsdom
import { expect, test } from "vitest";
import { flightOf } from "../../../test/flight";
import { render } from "../../../test/render";
import { StateLog } from "./StateLog";
import { findingsOf } from "./states";

test("a rocket that stands or lies on the ground has no height", async () => {
  const computer = ["ARMED", "BOOST", "COAST", "APOGEE", "DESCENT", "LANDED"].map((state, i): [string, number, string] => ["flight_computer", [0, 0.4, 3.1, 5.2, 5.3, 12][i]!, state]);
  const flight = flightOf({
    time: [0, 0.4, 3.1, 5.2, 5.3, 12], channels: { altitude: [1.2, 1.4, 40, 60, 59, 1.3], speed: [0, 3, 30, 1, 1, 0] },
    events: [["liftoff", 0.2], ["burnout", 3], ["apogee", 5], ["deploy", 5.3, "main"], ["landing", 11.9], ...computer],
  });
  const { container } = await render(<StateLog flight={flight} findings={findingsOf(flight)} />);
  const heights = [...container.querySelectorAll("li")].map((li) => [li.querySelector("strong")!.textContent, li.children[2]!.textContent]);
  expect(heights).toEqual([["IDLE", ""], ["ARMED", ""], ["BOOST", "1.4 m"], ["COAST", "40 m"], ["APOGEE", "60 m"], ["DESCENT", "59 m"], ["LANDED", ""]]);
});
