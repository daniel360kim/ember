import { useMemo, useRef, useState, type KeyboardEvent } from "react";
import type { JsonSchema } from "../../api/types";
import type { VehicleSpec } from "../../api/specs";
import { cx } from "../../lib/dom";
import { score } from "../../lib/search";
import { Button, PlusIcon, Popover, SearchField, tip } from "../../ui";
import { useListKeys } from "../../ui/useListKeys";
import { useDesign } from "./design";
import styles from "./design.module.css";
import { PALETTE, siteAt, type PaletteItem, type Site, type Surroundings } from "./palette";

interface AddMenuProps {
  spec: VehicleSpec;
  schema: JsonSchema;
  /** The selected node, next to which things are added. */
  at: string;
  known: Surroundings;
  onAdd: (item: PaletteItem, site: Site) => void;
}

/** The parts a rocket is made of, by purpose. */
export function AddMenu(props: AddMenuProps) {
  const button = useRef<HTMLButtonElement>(null);
  const open = useDesign((s) => s.adding);
  const setOpen = (adding: boolean) => useDesign.setState({ adding });
  return (
    <>
      <Button ref={button} size="sm" variant="quiet" icon={PlusIcon} aria-haspopup="dialog" aria-expanded={open} onClick={() => setOpen(!open)} {...tip("Add a component", { keys: "a" })}>
        Add
      </Button>
      {open && (
        <Popover anchor={button.current} align="start" className={styles.palette} onClose={() => setOpen(false)}>
          <Palette
            {...props}
            onAdd={(item, site) => {
              setOpen(false);
              props.onAdd(item, site);
            }}
          />
        </Popover>
      )}
    </>
  );
}

/** Groups by column, so that the panel is about as wide as it is tall. */
const COLUMNS: PaletteItem["group"][][] = [["Body", "Outside", "Propulsion"], ["Structure", "Recovery", "Electronics and mass"]];

function Palette({ spec, schema, at, known, onAdd }: AddMenuProps) {
  const [text, setText] = useState("");
  const site = useMemo(() => siteAt(spec, schema, at, known), [spec, schema, at, known]);
  const items = useMemo(() => {
    const inOrder = COLUMNS.flat().flatMap((group) => PALETTE.filter((item) => item.group === group));
    return inOrder.filter((item) => score(`${item.label} ${item.keywords ?? ""} ${item.group}`, text) > 0).map((item) => ({ item, blocked: item.blocked?.(site) ?? null }));
  }, [site, text]);
  const pick = (index: number) => onAdd(items[index]!.item, site);
  const { active, setActive, listRef, onKeyDown } = useListKeys({ count: items.length, isDisabled: (i) => items[i]!.blocked !== null, onPick: pick });
  const stage = site.spec.stages[site.stage]!;
  const host = site.body === null ? null : stage.body[site.body]!.name;
  return (
    <div role="dialog" aria-label="Add a component" onKeyDown={(event: KeyboardEvent) => void onKeyDown(event)}>
      <div className={styles.paletteSearch}>
        <SearchField
          size="sm"
          data-autofocus
          placeholder="Find a component"
          aria-label="Find a component"
          value={text}
          onChange={(next) => {
            setText(next);
            setActive(0);
          }}
        />
      </div>
      <div ref={listRef} className={styles.paletteColumns} role="listbox" aria-label="Components">
        {COLUMNS.map((groups, c) => (
          <div key={c}>
            {groups.map((group) => {
              const members = items.map((entry, index) => ({ ...entry, index })).filter((entry) => entry.item.group === group);
              return (
                members.length > 0 && (
                  <div key={group}>
                    <div className={cx("section", styles.paletteGroup)}>{group}</div>
                    {members.map(({ item, blocked, index }) => (
                      <div
                        key={item.id}
                        role="option"
                        aria-selected={index === active}
                        aria-disabled={blocked !== null || undefined}
                        data-index={index}
                        data-active={index === active || undefined}
                        className={styles.paletteItem}
                        onPointerMove={() => setActive(index)}
                        onClick={() => blocked === null && pick(index)}
                        {...tip(blocked ?? undefined, { side: "right" })}
                      >
                        <item.icon size={15} />
                        {item.label}
                      </div>
                    ))}
                  </div>
                )
              );
            })}
          </div>
        ))}
        {items.length === 0 && <p className={styles.paletteNothing}>Nothing is called "{text}"</p>}
      </div>
      <p className={styles.paletteFoot}>{host ? `Goes on or into ${host}, sized to fit. ` : "Goes where it fits, sized accordingly. "}Drag it to another parent in the list.</p>
    </div>
  );
}
