import { useId, useMemo, useRef, useState } from "react";
import { create } from "zustand";
import { runKind } from "../domain/run";
import { switchVehicle } from "../domain/vehicle";
import { score } from "../lib/search";
import { PAGES } from "../pages/registry";
import { useVehicles } from "../state/catalog";
import { useRunsStore } from "../state/runs";
import { allCommands, DesignIcon, KeyHint, SearchIcon, type Command } from "../ui";
import { useModal } from "../ui/Dialog";
import { useListKeys } from "../ui/useListKeys";
import { navigate } from "./router";
import styles from "./shell.module.css";

const usePalette = create<{ open: boolean }>(() => ({ open: false }));

export const openPalette = (): void => usePalette.setState({ open: true });

/** Mounted once by the shell. */
export function CommandPalette() {
  const open = usePalette((s) => s.open);
  return open ? <Palette onClose={() => usePalette.setState({ open: false })} /> : null;
}

const RECENT_RUNS = 12;

/** Actions of the open page first, then places to go. */
function useEntries(): Command[] {
  const { data: vehicles } = useVehicles();
  const runs = useRunsStore((s) => s.runs);
  return useMemo(
    () => [
      ...allCommands().filter((c) => c.run !== openPalette),
      ...PAGES.map((page) => ({ id: `page.${page.id}`, section: "Pages", title: page.label, icon: page.icon, run: () => navigate(page.id) })),
      ...(vehicles ?? []).map((v) => ({
        id: `vehicle.${v.id}`, section: "Vehicles", title: v.name, keywords: `open vehicle ${v.description}`, icon: DesignIcon, run: () => void switchVehicle(v.id),
      })),
      ...runs.slice(0, RECENT_RUNS).map((r) => ({
        id: `run.${r.id}`, section: "Recent runs", title: r.name, keywords: `run ${runKind(r).label} ${r.vehicle ?? ""}`, icon: runKind(r).icon, run: () => navigate("runs", [r.id]),
      })),
    ],
    [vehicles, runs],
  );
}

function Palette({ onClose }: { onClose: () => void }) {
  const dialog = useRef<HTMLDialogElement>(null);
  const listId = useId();
  const [text, setText] = useState("");
  const entries = useEntries();
  const shown = useMemo(() => {
    if (!text.trim()) return entries;
    const ranked = entries.map((command) => ({ command, rank: score(`${command.title} ${command.keywords ?? ""} ${command.section ?? ""}`, text) }));
    return ranked.filter((r) => r.rank > 0).sort((a, b) => b.rank - a.rank).map((r) => r.command);
  }, [entries, text]);

  const pick = (index: number) => {
    onClose();
    shown[index]!.run();
  };
  const { active, setActive, listRef, onKeyDown } = useListKeys({ count: shown.length, onPick: pick });

  useModal(dialog);

  const headed = !text.trim(); // results are sorted by relevance, which breaks up the sections
  return (
    <dialog
      ref={dialog}
      className={styles.palette}
      aria-label="Commands"
      onCancel={(event) => (event.preventDefault(), onClose())}
      onPointerDown={(event) => event.target === dialog.current && onClose()}
    >
      <div className={styles.paletteInput}>
        <SearchIcon />
        <input
          autoFocus
          role="combobox"
          aria-expanded
          aria-controls={listId}
          aria-activedescendant={shown.length ? `${listId}-${active}` : undefined}
          aria-label="Find a page, a vehicle or an action"
          placeholder="Find a page, a vehicle or an action"
          spellCheck={false}
          autoComplete="off"
          value={text}
          onChange={(event) => {
            setText(event.target.value);
            setActive(0);
          }}
          onKeyDown={onKeyDown}
        />
        <KeyHint keys="escape" />
      </div>
      <div ref={listRef} id={listId} role="listbox" aria-label="Commands" className={styles.paletteList}>
        {shown.map((command, i) => {
          const IconShape = command.icon;
          return (
            <div key={command.id}>
              {headed && command.section !== shown[i - 1]?.section && <div className={`section ${styles.paletteHeading}`}>{command.section}</div>}
              <div
                id={`${listId}-${i}`}
                role="option"
                aria-selected={i === active}
                data-index={i}
                data-active={i === active || undefined}
                className={styles.paletteItem}
                onPointerMove={() => setActive(i)}
                onClick={() => pick(i)}
              >
                {IconShape ? <IconShape size={15} /> : <svg width={15} height={15} aria-hidden />}
                <span className={`truncate ${styles.paletteTitle}`}>{command.title}</span>
                {!headed && <span className="dim">{command.section}</span>}
                {command.keys && <KeyHint keys={command.keys} />}
              </div>
            </div>
          );
        })}
        {shown.length === 0 && <p className={styles.paletteNothing}>Nothing matches "{text}"</p>}
      </div>
    </dialog>
  );
}
