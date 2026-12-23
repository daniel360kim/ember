// @vitest-environment jsdom
import { expect, test } from "vitest";
import { keyLabels, matchesKeys, reachesPage } from "./keys";

const key = (k: string, init: KeyboardEventInit = {}) => new KeyboardEvent("keydown", { key: k, ...init });

test("matches exactly the named modifiers", () => {
  expect(matchesKeys(key("z", { ctrlKey: true }), "mod+z")).toBe(true);
  expect(matchesKeys(key("Z", { ctrlKey: true, shiftKey: true }), "mod+z")).toBe(false);
  expect(matchesKeys(key("Z", { ctrlKey: true, shiftKey: true }), "mod+shift+z")).toBe(true);
  expect(matchesKeys(key("z"), "mod+z")).toBe(false);
  expect(matchesKeys(key("?", { shiftKey: true }), "?")).toBe(true);
  expect(matchesKeys(key(" "), "space")).toBe(true);
  expect(keyLabels("mod+shift+z")).toEqual(["Ctrl", "Shift", "Z"]);
});

test("text fields keep typing and their own undo", () => {
  document.body.innerHTML = '<input id="plain"><input id="doc" data-undoable><button id="b"></button><p id="text"></p>';
  const at = (id: string) => {
    const event = key("z", { ctrlKey: true, bubbles: true });
    document.getElementById(id)!.dispatchEvent(event);
    return event;
  };
  expect(reachesPage(at("text"), "space")).toBe(true);
  expect(reachesPage(at("b"), "space")).toBe(false);
  expect(reachesPage(at("b"), "mod+z")).toBe(true);
  expect(reachesPage(at("plain"), "space")).toBe(false);
  expect(reachesPage(at("plain"), "mod+s")).toBe(true);
  expect(reachesPage(at("plain"), "mod+z")).toBe(false);
  expect(reachesPage(at("doc"), "mod+z")).toBe(true);
  expect(reachesPage(at("doc"), "mod+c")).toBe(false);
});
