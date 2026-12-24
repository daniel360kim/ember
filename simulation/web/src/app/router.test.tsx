// @vitest-environment jsdom
import { act } from "react";
import { beforeEach, expect, test, vi } from "vitest";
import { click, render } from "../test/render";
import { href, leaving, navigate, parseRoute, useQueryParam, useRoute } from "./router";

beforeEach(() => history.replaceState(null, "", "#/"));

test("addresses survive a round trip", () => {
  expect(parseRoute("")).toEqual({ page: "overview", args: [], query: {} });
  expect(parseRoute("#/runs/a%2Fb/2?tab=log")).toEqual({ page: "runs", args: ["a/b", "2"], query: { tab: "log" } });
  expect(href("runs", ["a/b", "2"], { tab: "log", x: null })).toBe("#/runs/a%2Fb/2?tab=log");
  expect(href("fly")).toBe("#/fly");
});

function Probe() {
  const route = useRoute();
  const [tab, setTab] = useQueryParam<"metrics" | "log">("tab", "metrics");
  return <button onClick={() => setTab(tab === "log" ? "metrics" : "log")}>{`${route.page}:${route.args.join()}:${tab}`}</button>;
}

test("components follow the address, and query changes add no history", async () => {
  const view = await render(<Probe />);
  expect(view.text()).toBe("overview::metrics");
  await act(async () => {
    navigate("runs", ["r1"]);
    dispatchEvent(new HashChangeEvent("hashchange"));
  });
  expect(view.text()).toBe("runs:r1:metrics");
  const steps = history.length;
  await click(view.get("button"));
  expect(view.text()).toBe("runs:r1:log");
  expect(location.hash).toBe("#/runs/r1?tab=log");
  expect(history.length).toBe(steps);
  await click(view.get("button"));
  expect(location.hash).toBe("#/runs/r1");
});

test("another tab is still the same place, another page is not", async () => {
  const view = await render(<Probe />);
  const left = leaving();
  await click(view.get("button"));
  expect(location.hash).toBe("#/overview?tab=log");
  expect(left.aborted).toBe(false);
  navigate("runs");
  await vi.waitFor(() => expect(left.aborted).toBe(true));
});
