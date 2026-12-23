import { isMac } from "../lib/dom";

/** Keyboard shortcuts written as "mod+shift+z". `mod` is Command on a Mac and Ctrl elsewhere. */

const NAMES: Record<string, string> = {
  mod: isMac ? "⌘" : "Ctrl", shift: isMac ? "⇧" : "Shift", alt: isMac ? "⌥" : "Alt", enter: "↵", escape: "Esc",
  arrowup: "↑", arrowdown: "↓", arrowleft: "←", arrowright: "→", space: "Space", delete: "Del", backspace: "⌫",
};

export function keyLabels(keys: string): string[] {
  return keys.split("+").map((k) => NAMES[k.toLowerCase()] ?? k.toUpperCase());
}

export function matchesKeys(event: KeyboardEvent, keys: string): boolean {
  const parts = keys.toLowerCase().split("+");
  const key = parts.pop()!;
  const mod = isMac ? event.metaKey : event.ctrlKey;
  return (
    (event.key === " " ? "space" : event.key.toLowerCase()) === key &&
    mod === parts.includes("mod") &&
    event.altKey === parts.includes("alt") &&
    // Shift is part of the character for keys such as "?".
    (event.shiftKey === parts.includes("shift") || (key.length === 1 && !/[a-z0-9]/.test(key)))
  );
}

/** Text fields keep these for themselves. */
const EDITING = /\+(z|y|a|c|v|x)$/;

/** Whether a page-wide shortcut may act on this event, given what has the focus. */
export function reachesPage(event: KeyboardEvent, keys: string): boolean {
  const target = event.target as HTMLElement | null;
  if ((keys === "space" || keys === "enter") && target?.closest?.("button, a, [role]")) return false; // presses the control
  const editable = target?.closest?.("input:not([type=checkbox]):not([type=radio]), textarea, [contenteditable]");
  if (!editable) return true;
  if (!keys.includes("mod+")) return false;
  // Fields that write straight into an undoable document leave undo to the document.
  return !EDITING.test(keys) || (/(z|y)$/.test(keys) && editable.hasAttribute("data-undoable"));
}
