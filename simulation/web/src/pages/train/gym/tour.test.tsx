// @vitest-environment jsdom
import { act, useState } from "react";
import { expect, test } from "vitest";
import { Playback } from "../../../playback";
import { click, render } from "../../../test/render";
import { closestTo } from "./cursor";
import { nextOf, useTour } from "./tour";

const ITERATIONS = [0, 10, 20];

/** A page that shows one evaluation after the other. Their flights are there at once. */
async function tour(first: number, chosen: boolean) {
  const playback = new Playback(0, 4);
  const seen: number[] = [];
  function Page() {
    const [shown, setShown] = useState(first);
    const show = (iteration: number) => {
      seen.push(iteration);
      setShown(iteration);
    };
    const { touring, toggle } = useTour(playback, ITERATIONS, { shown, chosen, ready: true, show });
    return <button onClick={toggle}>{touring ? "Stop" : "Start"}</button>;
  }
  const { container, text } = await render(<Page />);
  await click(container.querySelector("button")!);
  /** The clock comes to its end. */
  const finish = () =>
    act(async () => {
      playback.seek(4);
      playback.pause();
    });
  return { playback, seen, finish, text };
}

test("a tour begins with the untrained policy and ends with the last one", async () => {
  const { playback, seen, finish, text } = await tour(20, false);
  expect(seen).toEqual([0]);
  expect(playback.playing).toBe(true);
  await finish();
  expect(playback.playing).toBe(true);
  expect(playback.time).toBe(0);
  await finish();
  expect(seen).toEqual([0, 10, 20]);
  expect(text()).toBe("Stop");
  await finish();
  expect(text()).toBe("Start");
  expect(playback.playing).toBe(false);
});

test("a tour goes on from the evaluation that somebody has picked", async () => {
  const { seen, finish } = await tour(10, true);
  expect(seen).toEqual([]);
  await finish();
  expect(seen).toEqual([20]);
});

test("finds the next evaluation and the closest one", () => {
  expect(nextOf(ITERATIONS, null)).toBe(0);
  expect(nextOf(ITERATIONS, 20)).toBeNull();
  expect(closestTo(ITERATIONS, 14)).toBe(10);
  expect(closestTo([], 3)).toBeNull();
});
