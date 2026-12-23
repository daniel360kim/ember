import { useState } from "react";
import type { Dispersion } from "../api/specs";
import type { ParameterInfo } from "../api/types";
import { parameterGroup, parametersByGroup, parameterUnit } from "../domain/parameters";
import { cx } from "../lib/dom";
import { humanize, NO_VALUE } from "../lib/format";
import { pathKey } from "../lib/path";
import { unitLabel } from "../lib/units";
import { useParameters } from "../state/catalog";
import { Button, Checkbox, IconButton, Menu, MoreIcon, NumberField, tip, type MenuEntry } from "../ui";
import { BlockHeader, Messages } from "./Block";
import { useForm, type WidgetProps } from "./context";
import { NumberListControl } from "./controls";
import styles from "./form.module.css";

type Dispersions = Record<string, Dispersion>;

const typical = ({ spread }: ParameterInfo): Dispersion => ({ distribution: "uniform", low: spread?.[0] ?? 0, high: spread?.[1] ?? 0 });

const DISTRIBUTIONS: Record<Dispersion["distribution"], string> = { uniform: "Uniform", normal: "Normal, limits at 2 sigma", fixed: "Fixed value" };

/** What varies between flights: every episode parameter with a check box and its limits. */
export function DispersionControl({ value, onChange, path }: WidgetProps<Dispersions | null>) {
  const { data: parameters, error } = useParameters();
  const { errors } = useForm();
  const [open, setOpen] = useState<ReadonlySet<string>>(new Set());
  const chosen = value ?? {};
  if (!parameters) return <p className="dim">{error ? error.message : "Loading"}</p>;

  const set = (name: string, dispersion: Dispersion | null) => {
    const { [name]: _, ...others } = chosen;
    onChange(dispersion ? { ...chosen, [name]: dispersion } : others);
  };
  const typicalOf = (list: readonly ParameterInfo[]): Dispersions => Object.fromEntries(list.filter((p) => p.spread).map((p) => [p.name, typical(p)]));
  const toggle = (group: string) => {
    const next = new Set(open);
    if (!next.delete(group)) next.add(group);
    setOpen(next);
  };
  return (
    <div className={styles.dispersions}>
      <div className={styles.dispersionBar}>
        <Button size="sm" onClick={() => onChange(typicalOf(parameters))} {...tip("Vary everything over its usual spread")}>
          Typical
        </Button>
        <Button size="sm" variant="quiet" onClick={() => onChange({})}>
          Nothing
        </Button>
      </div>
      {parametersByGroup(parameters).map(([group, members]) => {
        const active = members.filter((p) => p.name in chosen);
        const failing = members.reduce((n, p) => n + errors.under(pathKey([...path, p.name])), 0);
        const shown = open.has(group) || failing > 0;
        return (
          <div key={group} className={styles.item}>
            <BlockHeader
              title={parameterGroup(group)}
              meta={active.length ? `${active.length} of ${members.length}` : "nominal"}
              errors={failing}
              open={shown}
              onToggle={() => toggle(group)}
              actions={
                <Checkbox
                  hideLabel
                  label={`Vary ${parameterGroup(group)}`}
                  checked={active.length === members.length}
                  indeterminate={active.length > 0 && active.length < members.length}
                  onChange={(on) => onChange({ ...Object.fromEntries(Object.entries(chosen).filter(([name]) => !members.some((p) => p.name === name))), ...(on ? typicalOf(members) : {}) })}
                />
              }
            />
            {shown && (
              <div className={styles.nested}>
                {members.map((parameter) => (
                  <Row key={parameter.name} parameter={parameter} value={chosen[parameter.name] ?? null} onChange={(d) => set(parameter.name, d)} path={[...path, parameter.name]} />
                ))}
              </div>
            )}
          </div>
        );
      })}
    </div>
  );
}

interface RowProps {
  parameter: ParameterInfo;
  value: Dispersion | null;
  onChange: (value: Dispersion | null) => void;
  path: WidgetProps["path"];
}

function Row({ parameter, value, onChange, path }: RowProps) {
  const { errors } = useForm();
  const meta = parameterUnit(parameter);
  const messages = [...errors.at(pathKey(path)), ...errors.at(pathKey([...path, "low"])), ...errors.at(pathKey([...path, "high"]))];
  const limit = (key: "low" | "high") => {
    if (!value) return <span className={cx("num", styles.dispersionHead)}>{NO_VALUE}</span>;
    const current = value[key];
    const label = `${humanize(parameter.name)}, ${key}`;
    if (key === "high" && value.distribution === "fixed") return <span />;
    // One limit per axis: written as a list.
    if (Array.isArray(current)) {
      const shape = { kind: "list", nullable: false, min: parameter.size, item: { kind: "number", nullable: false, range: {}, meta } } as const;
      return <NumberListControl shape={shape} value={current} onChange={(v) => onChange({ ...value, [key]: v })} path={[...path, key]} id={label} invalid={false} />;
    }
    return <NumberField size="sm" hideUnit digits={4} aria-label={label} meta={meta} value={current} onChange={(v) => v !== null && onChange({ ...value, [key]: v })} />;
  };
  const perAxis = Array.isArray(value?.low);
  const split = (v: number | number[] | null) => (Array.isArray(v) ? (v[0] ?? 0) : Array<number>(parameter.size).fill(v ?? 0));
  const menu = (current: Dispersion): MenuEntry[] => [
    ...Object.entries(DISTRIBUTIONS).map(([id, label]) => ({
      label, checked: id === current.distribution, onSelect: () => onChange({ ...current, distribution: id as Dispersion["distribution"] }),
    })),
    ...(parameter.size > 1
      ? (["separator", { label: "Own limits for each axis", checked: perAxis, onSelect: () => onChange({ ...current, low: split(current.low), high: split(current.high) }) }] satisfies MenuEntry[])
      : []),
  ];
  return (
    <>
      <div className={styles.dispersion}>
        <Checkbox hideLabel label={humanize(parameter.name)} checked={value !== null} onChange={(on) => onChange(on ? typical(parameter) : null)} />
        <span className={cx("truncate", !value && "dim")} {...tip(parameter.doc)}>
          {humanize(parameter.name)}
          {value && value.distribution !== "uniform" && <span className="dim"> {value.distribution}</span>}
        </span>
        {limit("low")}
        {limit("high")}
        <span>{unitLabel(meta.display_unit ?? meta.unit ?? "")}</span>
        {value && <Menu align="end" trigger={<IconButton icon={MoreIcon} label={`Distribution of ${humanize(parameter.name)}`} size="sm" />} items={menu(value)} />}
      </div>
      <Messages messages={messages} />
    </>
  );
}
