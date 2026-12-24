// @vitest-environment jsdom
import { act } from "react";
import { expect, test, vi } from "vitest";
import { render } from "../test/render";
import { fetchQuery, invalidate, useInStep, useQuery } from "./query";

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

// --- while somebody drags a slider ----------------------------------------------------------------

/** Requests that wait for the test to answer them, by key. */
function slowServer() {
  const asked: string[] = [];
  const answers = new Map<string, { resolve: (v: string) => void; reject: (e: Error) => void }>();
  function Follow({ id, owner = "me" }: { id: string | null; owner?: string }) {
    const load = () => new Promise<string>((resolve, reject) => (asked.push(id!), answers.set(id!, { resolve, reject })));
    const { data, error, stale } = useInStep(id && `step/${owner}/${id}`, load, owner);
    return <p>{`${data ?? "-"}|${error?.message ?? "-"}|${stale}`}</p>;
  }
  return { asked, Follow, answer: (id: string) => act(async () => answers.get(id)!.resolve(`<${id}>`)), fail: (id: string) => act(async () => answers.get(id)!.reject(new Error("no"))) };
}

test("asks for one thing at a time and then for the newest, leaving out what came in between", async () => {
  const { asked, Follow, answer } = slowServer();
  const view = await render(<Follow id="1" />);
  expect(view.text()).toBe("-|-|true");
  for (const id of ["2", "3", "4"]) await view.rerender(<Follow id={id} />);
  expect(asked).toEqual(["1"]);
  await answer("1");
  expect(asked).toEqual(["1", "4"]);
  expect(view.text()).toBe("<1>|-|true"); // an answer to an earlier question, marked as such
  await answer("4");
  expect(view.text()).toBe("<4>|-|false");
});

test("an earlier answer never passes for the present one, not even for a moment", async () => {
  const drawn: string[] = [];
  const load = (id: string) => async () => `<${id}>`;
  function Ask({ id }: { id: string }) {
    const { data, stale } = useInStep(`moment/${id}`, load(id), "me");
    drawn.push(`${id} ${data} ${stale}`);
    return null;
  }
  const view = await render(<Ask id="1" />);
  await view.rerender(<Ask id="2" />);
  expect(drawn.at(-1)).toBe("2 <2> false");
  expect(drawn).not.toContain("2 <1> false");
  expect(drawn).not.toContain("1 null false");
});

test("nor does it for a question that was taken back and is asked again", async () => {
  const drawn: string[] = [];
  const load = (id: string) => (signal: AbortSignal) =>
    new Promise<string>((resolve, reject) => {
      if (id !== "slow") resolve(`<${id}>`);
      signal.addEventListener("abort", () => reject(new DOMException("", "AbortError")));
    });
  function Ask({ id }: { id: string }) {
    const { data, stale } = useInStep(`again/${id}`, load(id), "me", 0);
    drawn.push(`${id} ${data} ${stale}`);
    return null;
  }
  const view = await render(<Ask id="slow" />);
  await view.rerender(<Ask id="quick" />);
  await vi.waitFor(() => expect(drawn.at(-1)).toBe("quick <quick> false"));
  await view.rerender(<Ask id="slow" />);
  expect(drawn.at(-1)).toBe("slow <quick> true");
  expect(drawn).not.toContain("slow <quick> false");
});

test("goes on after a question that could not be answered", async () => {
  const { asked, Follow, answer, fail } = slowServer();
  const view = await render(<Follow id="a" />);
  await answer("a");
  await view.rerender(<Follow id="b" />);
  await fail("b");
  expect(view.text()).toBe("<a>|no|false");
  await view.rerender(<Follow id="c" />);
  await answer("c");
  expect(asked).toEqual(["a", "b", "c"]);
  expect(view.text()).toBe("<c>|-|false");
});

test("never shows the answer of one owner under the name of another", async () => {
  const { Follow, answer } = slowServer();
  const view = await render(<Follow id="x" owner="PID" />);
  await answer("x");
  await view.rerender(<Follow id="y" owner="MPPI" />);
  expect(view.text()).toBe("-|-|true");
  await answer("y");
  expect(view.text()).toBe("<y>|-|false");
  await view.rerender(<Follow id={null} owner="MPPI" />);
  expect(view.text().startsWith("-|-")).toBe(true);
});

test("an answer to the very question is right for every owner", async () => {
  const load = vi.fn(async () => "the same");
  const Ask = ({ owner }: { owner: string }) => <p>{useInStep("step/same", load, owner).data ?? "-"}</p>;
  const view = await render(<Ask owner="not saved yet" />);
  await view.rerender(<Ask owner="saved" />);
  expect(view.text()).toBe("the same");
  expect(load).toHaveBeenCalledTimes(1);
});
