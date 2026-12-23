import { cloneElement, useMemo, useRef, useState, type KeyboardEvent, type MouseEvent, type ReactElement, type Ref } from "react";
import { cx } from "../lib/dom";
import type { Align } from "./floating";
import { CheckIcon, type Icon } from "./icons";
import { KeyHint } from "./KeyHint";
import styles from "./menu.module.css";
import { Popover } from "./Popover";
import { useListKeys } from "./useListKeys";

export interface MenuItem {
  label: string;
  onSelect: () => void;
  icon?: Icon;
  keys?: string;
  danger?: boolean;
  disabled?: boolean;
  /** Shows a check mark, for options that are on or off. */
  checked?: boolean;
}

export type MenuEntry = MenuItem | { heading: string } | "separator";

interface TriggerProps {
  ref?: Ref<HTMLButtonElement>;
  onClick?: (event: MouseEvent<HTMLButtonElement>) => void;
  "aria-haspopup"?: "menu";
  "aria-expanded"?: boolean;
}

interface MenuProps {
  /** A Button or IconButton. */
  trigger: ReactElement<TriggerProps>;
  items: readonly MenuEntry[];
  align?: Align;
}

export function Menu({ trigger, items, align = "start" }: MenuProps) {
  const button = useRef<HTMLButtonElement>(null);
  const [open, setOpen] = useState(false);
  return (
    <>
      {cloneElement(trigger, {
        ref: button,
        onClick: (event) => {
          event.stopPropagation(); // the menu may sit on a row that is itself clickable
          setOpen(!open);
        },
        "aria-haspopup": "menu",
        "aria-expanded": open,
      })}
      {open && (
        <Popover anchor={button.current} align={align} onClose={() => setOpen(false)}>
          <MenuList
            items={items}
            onDone={() => {
              setOpen(false);
              button.current?.focus();
            }}
          />
        </Popover>
      )}
    </>
  );
}

function MenuList({ items, onDone }: { items: readonly MenuEntry[]; onDone: () => void }) {
  const entries = useMemo(() => items.filter((e): e is MenuItem => typeof e === "object" && "label" in e), [items]);
  const pick = (index: number) => {
    const entry = entries[index]!;
    if (entry.disabled) return;
    onDone();
    entry.onSelect();
  };
  const { active, setActive, listRef, onKeyDown } = useListKeys({ count: entries.length, isDisabled: (i) => entries[i]!.disabled ?? false, onPick: pick });
  const hasIcons = entries.some((e) => e.icon || e.checked !== undefined);
  return (
    <div
      ref={listRef}
      role="menu"
      tabIndex={-1}
      data-autofocus
      className={styles.menu}
      onKeyDown={(event: KeyboardEvent) => (event.key === "Tab" ? onDone() : onKeyDown(event))}
      onClick={(event) => event.stopPropagation()}
    >
      {items.map((entry, position) => {
        if (entry === "separator") return <div key={position} className={styles.separator} role="separator" />;
        if ("heading" in entry) {
          return (
            <div key={position} className={cx("section", styles.heading)}>
              {entry.heading}
            </div>
          );
        }
        const index = entries.indexOf(entry);
        const IconShape = entry.checked ? CheckIcon : entry.icon;
        return (
          <div
            key={position}
            role={entry.checked === undefined ? "menuitem" : "menuitemcheckbox"}
            aria-checked={entry.checked}
            aria-disabled={entry.disabled || undefined}
            data-index={index}
            data-active={index === active || undefined}
            className={cx(styles.item, entry.danger && styles.danger)}
            onPointerMove={() => setActive(index)}
            onClick={() => pick(index)}
          >
            {IconShape ? <IconShape size={14} /> : hasIcons && <svg width={14} height={14} aria-hidden />}
            <span className={styles.text}>{entry.label}</span>
            {entry.keys && <KeyHint keys={entry.keys} />}
          </div>
        );
      })}
    </div>
  );
}
