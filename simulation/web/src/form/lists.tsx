import { useId, useRef, useState } from "react";
import { insertAt, moveItem, pathKey, removeAt, type Path } from "../lib/path";
import { displayUnit, unitLabel } from "../lib/units";
import { ArrowDownIcon, ArrowUpIcon, Button, CopyIcon, IconButton, Menu, MoreIcon, PlusIcon, Select, tip, TextField, TrashIcon, type MenuEntry } from "../ui";
import { BlockHeader, Messages } from "./Block";
import { named, useForm, type Labels } from "./context";
import { InlineControl } from "./controls";
import { FieldRow, ShapeBody } from "./fields";
import styles from "./form.module.css";
import { emptyValue, newValue, variantOf, type Field, type Shape } from "./schema";

/** Lists and dictionaries. */

interface ListProps {
  shape: Shape & { kind: "list" };
  value: unknown[] | null;
  path: Path;
}

type Rearrange = <T>(list: readonly T[]) => T[];

/**
 * A list being edited. Its rows get identities of their own, so that a row keeps its open or
 * closed state and the focus while it changes, and takes them along when it moves.
 */
function useRows({ value, path }: ListProps) {
  const { change } = useForm();
  const list = value ?? [];
  const count = useRef(0);
  const [stored, setIds] = useState<number[]>([]);
  let ids = stored;
  if (ids.length !== list.length) {
    ids = list.map((_, i) => stored[i] ?? count.current++);
    setIds(ids);
  }
  const rearrange = (how: Rearrange) => {
    setIds(how(ids).map((id, i, all) => (all.indexOf(id) < i ? count.current++ : id))); // a duplicate is a new row
    change(path, how(list));
  };
  return { list, ids, rearrange, add: (entry: unknown) => change(path, [...list, entry]) };
}

function rowMenu(index: number, count: number, min: number, rearrange: (how: Rearrange) => void): MenuEntry[] {
  return [
    { label: "Move up", icon: ArrowUpIcon, disabled: index === 0, onSelect: () => rearrange((l) => moveItem(l, index, index - 1)) },
    { label: "Move down", icon: ArrowDownIcon, disabled: index === count - 1, onSelect: () => rearrange((l) => moveItem(l, index, index + 1)) },
    { label: "Duplicate", icon: CopyIcon, onSelect: () => rearrange((l) => insertAt(l, index + 1, l[index]!)) },
    "separator",
    { label: "Remove", icon: TrashIcon, danger: true, disabled: count <= min, onSelect: () => rearrange((l) => removeAt(l, index)) },
  ];
}

/** Entries with many or nested fields: one collapsible part each. */
export function ItemsBlock(props: ListProps) {
  const { shape, path } = props;
  const { errors } = useForm();
  const { list, ids, rearrange, add } = useRows(props);
  const [open, setOpen] = useState<ReadonlySet<number>>(new Set());
  const toggle = (id: number) => {
    const next = new Set(open);
    if (!next.delete(id)) next.add(id);
    setOpen(next);
  };
  return (
    <>
      {list.map((entry, i) => {
        const id = ids[i]!;
        const at = [...path, i];
        const failing = errors.under(pathKey(at));
        const shown = open.has(id) || failing > 0;
        const kind = shape.item.kind === "union" ? variantOf(shape.item, entry)?.label : undefined;
        const name = (entry as { name?: string } | null)?.name;
        const named = name && name.toLowerCase() !== kind?.toLowerCase();
        return (
          <div key={id} className={styles.item}>
            <BlockHeader
              title={name || kind || `${i + 1}`}
              meta={named ? kind : undefined}
              errors={failing}
              open={shown}
              onToggle={() => toggle(id)}
              actions={<Menu align="end" trigger={<IconButton icon={MoreIcon} label="Move, duplicate or remove" size="sm" />} items={rowMenu(i, list.length, shape.min, rearrange)} />}
            />
            <Messages messages={errors.at(pathKey(at))} />
            {shown && (
              <div className={styles.nested}>
                <ShapeBody shape={shape.item} value={entry} path={at} />
              </div>
            )}
          </div>
        );
      })}
      <AddButton item={shape.item} onAdd={add} />
    </>
  );
}

function AddButton({ item, onAdd }: { item: Shape; onAdd: (entry: unknown) => void }) {
  const button = (onClick?: () => void) => (
    <Button size="sm" variant="quiet" icon={PlusIcon} className={styles.addRow} onClick={onClick}>
      Add
    </Button>
  );
  if (item.kind !== "union") return button(() => onAdd(newValue(item)));
  return <Menu trigger={button()} items={item.variants.map((variant) => ({ label: variant.label, onSelect: () => onAdd(newValue(variant.shape)) }))} />;
}

interface TableColumn {
  key: string | number;
  label: string;
  help: string;
  shape: Shape;
}

/** Columns for entries that are a handful of plain values; null when they are more than that. `labels` are those of the form. */
export function tableColumns(item: Shape, labels: Labels = {}): TableColumn[] | null {
  if (item.kind === "tuple" && item.items.every((s) => s.kind === "number")) {
    return item.items.map((shape, i) => ({ key: i, label: withUnit("xyzw"[i] ?? String(i + 1), shape), help: "", shape }));
  }
  if (item.kind !== "object" || item.fields.length > 8) return null;
  if (!item.fields.every((f) => ["number", "text", "choice", "boolean"].includes(f.shape.kind))) return null;
  return item.fields.map((f) => ({ key: f.name, label: withUnit(named(labels, item.model, f.name) ?? f.label, f.shape), help: f.help, shape: f.shape }));
}

function withUnit(label: string, shape: Shape): string {
  const unit = shape.kind === "number" ? unitLabel(displayUnit(shape.meta).unit) : "";
  return unit ? `${label}, ${unit}` : label;
}

/** Entries that are a handful of plain values: one row each. */
export function TableBlock(props: ListProps) {
  const { shape, path } = props;
  const { change, errors, labels } = useForm();
  const { list, ids, rearrange, add } = useRows(props);
  const columns = tableColumns(shape.item, labels)!;
  const id = useId();
  return (
    <>
      {list.length > 0 && (
        <div className={styles.tableScroll}>
          <table className={styles.table}>
            <thead>
              <tr>
                {columns.map((column) => (
                  <th key={column.key} {...tip(column.help)}>
                    {column.label}
                  </th>
                ))}
                <th aria-label="Row actions" />
              </tr>
            </thead>
            <tbody>
              {list.map((entry, i) => (
                <tr key={ids[i]}>
                  {columns.map((column) => {
                    const at = [...path, i, column.key];
                    const messages = errors.at(pathKey(at));
                    return (
                      <td key={column.key}>
                        <InlineControl
                          shape={column.shape}
                          value={(entry as Record<string | number, unknown>)[column.key]}
                          onChange={(v: unknown) => change(at, v)}
                          path={at}
                          id={`${id}-${i}-${column.key}`}
                          invalid={messages.length > 0}
                          hideUnit
                        />
                        <Messages messages={messages} />
                      </td>
                    );
                  })}
                  <td className={styles.tight}>
                    <Menu align="end" trigger={<IconButton icon={MoreIcon} label={`Row ${i + 1}: move, duplicate or remove`} size="sm" />} items={rowMenu(i, list.length, shape.min, rearrange)} />
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
      <AddButton item={shape.item} onAdd={add} />
    </>
  );
}

interface MapProps {
  shape: Shape & { kind: "map" };
  value: Record<string, unknown> | null;
  path: Path;
  model: string;
}

/** A dictionary: names on the left, their values on the right. Offers known names when `choices` has "field.keys". */
export function MapBlock({ shape, value, path, model }: MapProps) {
  const { change, choices } = useForm();
  const [fresh, setFresh] = useState("");
  const entries = Object.entries(value ?? {});
  const field = String(path.at(-1));
  const offered = named(choices, model, `${field}.keys`)?.filter((o) => !entries.some(([name]) => name === o.value));
  const add = (name: string) => {
    if (!name || entries.some(([known]) => known === name)) return;
    change(path, { ...value, [name]: emptyValue(shape.value) });
    setFresh("");
  };
  const options = named(choices, model, field);
  return (
    <>
      {entries.map(([name, entry]) => {
        const item: Field = { name, label: name, help: "", group: "", advanced: false, required: true, fallback: undefined, shape: shape.value };
        const remove = () => change(path, Object.fromEntries(entries.filter(([other]) => other !== name)));
        return (
          <FieldRow
            key={name}
            field={item}
            model=""
            options={options}
            value={entry}
            parent={path}
            fallback={undefined}
            trailing={<IconButton icon={TrashIcon} label={`Remove ${name}`} size="sm" onClick={remove} />}
          />
        );
      })}
      {offered ? (
        <Select size="sm" className={styles.addRow} placeholder="Add an entry" options={offered} value={null} onChange={add} />
      ) : (
        <TextField
          size="sm"
          className={styles.addRow}
          placeholder="Name of a new entry, then Enter"
          aria-label="Name of a new entry"
          value={fresh}
          onChange={setFresh}
          onKeyDown={(event) => event.key === "Enter" && add(fresh.trim())}
        />
      )}
    </>
  );
}
