import { useId, useMemo, useRef, useState } from "react";
import { create } from "zustand";
import { score } from "@studio/lib/search";
import { allCommands, KeyHint, SearchIcon, type Command } from "@studio/ui";
import { useModal } from "@studio/ui/Dialog";
import { useListKeys } from "@studio/ui/useListKeys";
import styles from "@studio/app/shell.module.css";
import { PAGES } from "../pages/registry";
import { navigate } from "./router";

/** The palette of Ember Studio, without its vehicles and runs. */
const usePalette = create<{ open: boolean }>(() => ({ open: false }));

export const openPalette = (): void => usePalette.setState({ open: true });

/** Mounted once by the shell. */
export function CommandPalette() {
  const open = usePalette((s) => s.open);
  return open ? <Palette onClose={() => usePalette.setState({ open: false })} /> : null;
}

/** Actions of the open page and of the shell first, then places to go. */
function entries(): Command[] {
  return [
    ...allCommands().filter((c) => c.run !== openPalette),
    ...PAGES.map((page) => ({ id: `page.${page.id}`, section: "Pages", title: page.label, keywords: page.keywords, icon: page.icon, run: () => navigate(page.id) })),
  ];
}

function Palette({ onClose }: { onClose: () => void }) {
  const dialog = useRef<HTMLDialogElement>(null);
  const listId = useId();
  const [text, setText] = useState("");
  const [all] = useState(entries);
  const shown = useMemo(() => {
    if (!text.trim()) return all;
    const ranked = all.map((command) => ({ command, rank: score(`${command.title} ${command.keywords ?? ""} ${command.section ?? ""}`, text) }));
    return ranked.filter((r) => r.rank > 0).sort((a, b) => b.rank - a.rank).map((r) => r.command);
  }, [all, text]);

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
          aria-label="Find a page or an action"
          placeholder="Find a page or an action"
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
