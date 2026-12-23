import { useId, useMemo, useRef, useState, type KeyboardEvent, type ReactNode } from "react";
import { cx } from "../lib/dom";
import styles from "./field.module.css";
import { CheckIcon, ChevronDownIcon } from "./icons";
import { Popover } from "./Popover";
import { SearchField } from "./TextField";
import { useListKeys } from "./useListKeys";

export interface SelectOption<T> {
  value: T;
  label: string;
  /** Second column: a unit, a size, a date. */
  hint?: ReactNode;
  group?: string;
  disabled?: boolean;
}

interface SelectProps<T> {
  options: readonly SelectOption<T>[];
  value: T | null;
  onChange: (value: T) => void;
  placeholder?: string;
  size?: "md" | "sm";
  /** Adds a filter; on by default for long lists. */
  searchable?: boolean;
  invalid?: boolean;
  disabled?: boolean;
  id?: string;
  "aria-label"?: string;
  "aria-describedby"?: string;
  className?: string;
}

const LONG = 12;

/** One of many options in a list that drops down. */
export function Select<T extends string | number>({
  options, value, onChange, placeholder = "Choose", size = "md", searchable = options.length > LONG, invalid, disabled, id, className, ...aria
}: SelectProps<T>) {
  const button = useRef<HTMLButtonElement>(null);
  const [open, setOpen] = useState(false);
  const listId = useId();
  const selected = options.find((o) => o.value === value);

  // Typing on the closed field jumps to an option, as in a native select.
  const typed = useRef({ text: "", time: 0 });
  const onKeyDown = (event: KeyboardEvent) => {
    if (["ArrowDown", "ArrowUp", "Enter", " "].includes(event.key)) {
      event.preventDefault();
      setOpen(true);
    } else if (event.key.length === 1 && !event.ctrlKey && !event.metaKey && !event.altKey) {
      const now = event.timeStamp;
      typed.current = { text: (now - typed.current.time < 700 ? typed.current.text : "") + event.key.toLowerCase(), time: now };
      const match = options.find((o) => !o.disabled && o.label.toLowerCase().startsWith(typed.current.text));
      if (match && match.value !== value) onChange(match.value);
    }
  };

  return (
    <>
      <button
        ref={button}
        id={id}
        type="button"
        role="combobox"
        aria-expanded={open}
        aria-haspopup="listbox"
        aria-controls={open ? listId : undefined}
        aria-invalid={invalid || undefined}
        disabled={disabled}
        className={cx(styles.frame, styles.select, size === "sm" && styles.sm, invalid && styles.invalid, disabled && styles.disabled, className)}
        onClick={() => setOpen(!open)}
        onKeyDown={onKeyDown}
        {...aria}
      >
        <span className={cx(styles.value, !selected && styles.placeholder)}>{selected?.label ?? (value === null || value === "" ? placeholder : String(value))}</span>
        <ChevronDownIcon size={14} className={styles.caret} />
      </button>
      {open && (
        <Popover anchor={button.current} matchWidth onClose={() => setOpen(false)}>
          <OptionList
            id={listId}
            options={options}
            value={value}
            searchable={searchable}
            onPick={(v) => {
              setOpen(false);
              button.current?.focus();
              if (v !== value) onChange(v);
            }}
            onLeave={() => setOpen(false)}
          />
        </Popover>
      )}
    </>
  );
}

interface OptionListProps<T> {
  id: string;
  options: readonly SelectOption<T>[];
  value: T | null;
  searchable: boolean;
  onPick: (value: T) => void;
  onLeave: () => void;
}

function OptionList<T extends string | number>({ id, options, value, searchable, onPick, onLeave }: OptionListProps<T>) {
  const [filter, setFilter] = useState("");
  const shown = useMemo(() => {
    const words = filter.toLowerCase().split(/\s+/).filter(Boolean);
    return options.filter((o) => words.every((w) => `${o.label} ${o.group ?? ""} ${typeof o.hint === "string" ? o.hint : ""}`.toLowerCase().includes(w)));
  }, [options, filter]);
  const { active, setActive, listRef, onKeyDown } = useListKeys({
    count: shown.length,
    isDisabled: (i) => shown[i]!.disabled ?? false,
    onPick: (i) => onPick(shown[i]!.value),
    initial: Math.max(0, options.findIndex((o) => o.value === value)),
  });
  const keys = (event: KeyboardEvent) => {
    if (event.key === "Tab") onLeave();
    else onKeyDown(event);
  };
  return (
    <>
      {searchable && (
        <div className={styles.filter} onKeyDown={keys}>
          <SearchField
            size="sm"
            data-autofocus
            placeholder="Filter"
            aria-label="Filter options"
            aria-controls={id}
            aria-activedescendant={shown.length ? `${id}-${active}` : undefined}
            value={filter}
            onChange={(text) => {
              setFilter(text);
              setActive(0);
            }}
          />
        </div>
      )}
      <div
        ref={listRef}
        id={id}
        role="listbox"
        className={styles.list}
        tabIndex={-1}
        aria-activedescendant={shown.length ? `${id}-${active}` : undefined}
        {...(!searchable && { onKeyDown: keys, "data-autofocus": true })}
      >
        {shown.map((option, i) => (
          <div key={option.value}>
            {option.group && option.group !== shown[i - 1]?.group && <div className={cx("section", styles.groupLabel)}>{option.group}</div>}
            <div
              id={`${id}-${i}`}
              role="option"
              aria-selected={option.value === value}
              aria-disabled={option.disabled || undefined}
              data-index={i}
              data-active={i === active || undefined}
              className={styles.option}
              onPointerMove={() => setActive(i)}
              onClick={() => !option.disabled && onPick(option.value)}
            >
              <span className={styles.check}>{option.value === value && <CheckIcon size={14} />}</span>
              <span className={styles.optionText}>{option.label}</span>
              {option.hint && <span className={styles.optionHint}>{option.hint}</span>}
            </div>
          </div>
        ))}
        {shown.length === 0 && <p className={styles.nothing}>{filter ? "No match" : "Nothing to choose from"}</p>}
      </div>
    </>
  );
}
