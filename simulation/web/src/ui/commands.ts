import { useEffect, type RefObject } from "react";
import { useLatest } from "../lib/dom";
import type { Icon } from "./icons";
import { matchesKeys, reachesPage } from "./keys";

/** Something the command palette can do. */
export interface Command {
  /** Unique, e.g. "design.add-fins". */
  id: string;
  title: string;
  /** Heading in the palette, usually the page name. */
  section?: string;
  icon?: Icon;
  /** Shortcut that works while the command is registered, such as "mod+enter" or "space". */
  keys?: string;
  /** Extra words to find it by. */
  keywords?: string;
  disabled?: boolean;
  run: () => void;
}

const sources = new Set<RefObject<Command[]>>();

/** Offers commands, and their shortcuts, for as long as the calling component is mounted. */
export function useCommands(commands: Command[]): void {
  const latest = useLatest(commands);
  useEffect(() => {
    sources.add(latest);
    return () => void sources.delete(latest);
  }, [latest]);
}

export const allCommands = (): Command[] => [...sources].flatMap((source) => source.current).filter((c) => !c.disabled);

/** Runs the command whose shortcut was pressed. Listens for the whole application. */
export function useShortcuts(): void {
  useEffect(() => {
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.defaultPrevented || document.querySelector("dialog[open]")) return;
      const command = allCommands().find((c) => c.keys && matchesKeys(event, c.keys) && reachesPage(event, c.keys));
      if (!command) return;
      event.preventDefault();
      command.run();
    };
    addEventListener("keydown", onKeyDown);
    return () => removeEventListener("keydown", onKeyDown);
  }, []);
}
