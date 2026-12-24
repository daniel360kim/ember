// @vitest-environment jsdom
import { act, useState } from "react";
import { afterEach, beforeEach, expect, test, vi } from "vitest";
import { render } from "../test/render";
import { useEnduring, usePaced } from "./dom";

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

test("what has just begun does not endure yet, not from the start and not after a break", async () => {
  const Probe = ({ on }: { on: boolean }) => <p>{String(useEnduring(on, 100))}</p>;
  const { text, rerender } = await render(<Probe on />);
  expect(text()).toBe("false");
  await wait(100);
  expect(text()).toBe("true");
  await rerender(<Probe on={false} />);
  expect(text()).toBe("false");
  await wait(10);
  await rerender(<Probe on />);
  await wait(90);
  expect(text()).toBe("false");
  await wait(10);
  expect(text()).toBe("true");
});
