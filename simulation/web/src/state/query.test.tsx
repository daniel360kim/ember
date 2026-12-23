// @vitest-environment jsdom
import { act } from "react";
import { expect, test, vi } from "vitest";
import { render } from "../test/render";
import { fetchQuery, invalidate, useQuery } from "./query";

function Show({ id, load }: { id: string | null; load: () => Promise<string> }) {
  const { data, error, loading } = useQuery(id, load);
  return <p>{`${data ?? "-"}|${error?.message ?? "-"}|${loading}`}</p>;
}

test("components with the same key share one request", async () => {
  const load = vi.fn(async () => "hello");
  const view = await render(
    <>
      <Show id="shared" load={load} />
      <Show id="shared" load={load} />
    </>,
  );
  expect(view.text()).toBe("hello|-|falsehello|-|false");
  expect(load).toHaveBeenCalledTimes(1);
  expect(await fetchQuery("shared", load)).toBe("hello");
  expect(load).toHaveBeenCalledTimes(1);
});

test("keeps the old data while and after a refresh fails", async () => {
  let fail = false;
  const load = vi.fn(async () => {
    if (fail) throw new Error("gone");
    return "first";
  });
  const view = await render(<Show id="refresh/1" load={load} />);
  fail = true;
  await act(async () => invalidate("refresh/"));
  expect(load).toHaveBeenCalledTimes(2);
  expect(view.text()).toBe("first|gone|false");
});

test("a late answer to an outdated request is ignored", async () => {
  const answers: ((v: string) => void)[] = [];
  const load = () => new Promise<string>((resolve) => answers.push(resolve));
  const view = await render(<Show id="race" load={load} />);
  await act(async () => invalidate("race"));
  await act(async () => answers[1]!("new"));
  await act(async () => answers[0]!("old"));
  expect(view.text()).toBe("new|-|false");
});

test("a null key loads nothing", async () => {
  const load = vi.fn(async () => "x");
  const view = await render(<Show id={null} load={load} />);
  expect(view.text()).toBe("-|-|false");
  expect(load).not.toHaveBeenCalled();
});
