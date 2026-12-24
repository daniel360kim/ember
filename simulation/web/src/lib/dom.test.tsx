// @vitest-environment jsdom
import { act, useState } from "react";
import { afterEach, beforeEach, expect, test, vi } from "vitest";
import { render } from "../test/render";
import { usePaced } from "./dom";

let change: (value: number) => void;
function Paced() {
  const [value, setValue] = useState(0);
  change = setValue;
  return <p>{usePaced(value, 100)}</p>;
}
const wait = (ms: number) => act(async () => void vi.advanceTimersByTime(ms));

beforeEach(() => void vi.useFakeTimers());
afterEach(() => void vi.useRealTimers());

test("a paced value takes over a change after a while, and with it all that came in between", async () => {
  const { text } = await render(<Paced />);
  await act(async () => change(1));
  await wait(60);
  await act(async () => change(2));
  expect(text()).toBe("0");
  await wait(60);
  expect(text()).toBe("2");
});

test("a change that comes while another one is let through is not forgotten", async () => {
  const { text } = await render(<Paced />);
  await act(async () => change(1));
  await act(async () => {
    vi.advanceTimersByTime(100);
    change(2); // React has not drawn the 1 yet
  });
  expect(text()).toBe("1");
  await wait(100);
  expect(text()).toBe("2");
});
