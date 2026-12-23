import { useState } from "react";
import type { Dispersion } from "../api/specs";
import type { ParameterInfo } from "../api/types";
import { parameterGroup, parameterLabel, parametersByGroup, parameterUnit, typicalDispersion, typicalDispersions } from "../domain/parameters";
import { cx } from "../lib/dom";
import { NO_VALUE } from "../lib/format";
import { pathKey } from "../lib/path";
import { unitLabel } from "../lib/units";
import { useParameters } from "../state/catalog";
import { Button, Checkbox, IconButton, Menu, MoreIcon, NumberField, tip, type MenuEntry } from "../ui";
import { BlockHeader, Messages } from "./Block";
import { useForm, type WidgetProps } from "./context";
import { NumberListControl } from "./controls";
import styles from "./form.module.css";

type Dispersions = Record<string, Dispersion>;

const DISTRIBUTIONS: Record<Dispersion["distribution"], string> = { uniform: "Uniform", normal: "Normal, limits at 2 sigma", fixed: "Fixed value" };

interface DispersionControlProps extends WidgetProps<Dispersions | null> {
  /** Groups of parameters that make a difference here, for a vehicle without a gimbal or a flight without sensors. All by default. */
  groups?: readonly string[];
  /** Shows all rows from the start, where there is room for them. */
  expanded?: boolean;
}

/** What varies between flights: every episode parameter with a check box and its limits. */
export function DispersionControl({ value, onChange, path, groups, expanded = false }: DispersionControlProps) {
  const { data, error } = useParameters();
  const parameters = groups ? data?.filter((p) => groups.includes(p.group) || (value && p.name in value)) : data;
  const { errors } = useForm();
  /** Groups that somebody has opened, or closed if they were open from the start. */
  const [turned, setTurned] = useState<ReadonlySet<string>>(new Set());
  const chosen = value ?? {};
  if (!parameters) return <p className="dim">{error ? error.message : "Loading"}</p>;

  const set = (name: string, dispersion: Dispersion | null) => {
    const { [name]: _, ...others } = chosen;
    onChange(dispersion ? { ...chosen, [name]: dispersion } : others);
  };
  const toggle = (group: string) => {
    const next = new Set(turned);
    if (!next.delete(group)) next.add(group);
    setTurned(next);
  };
  return (
    <div className={styles.dispersions}>
      <div className={styles.dispersionBar}>
        <div>
          <Button size="sm" onClick={() => onChange(typicalDispersions(parameters))} {...tip("Vary everything over its usual spread")}>
            Typical
          </Button>
          <Button size="sm" variant="quiet" onClick={() => onChange({})}>
            Nothing
          </Button>
        </div>
        <span>From</span>
        <span>To</span>
      </div>
      {parametersByGroup(parameters).map(([group, members]) => {
        const active = members.filter((p) => p.name in chosen);
        const failing = members.reduce((n, p) => n + errors.under(pathKey([...path, p.name])), 0);
        const shown = turned.has(group) !== expanded || failing > 0;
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
                  onChange={(on) => onChange({ ...Object.fromEntries(Object.entries(chosen).filter(([name]) => !members.some((p) => p.name === name))), ...(on ? typicalDispersions(members) : {}) })}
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
    const label = `${parameterLabel(parameter.name)}, ${key}`;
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
        <Checkbox hideLabel label={parameterLabel(parameter.name)} checked={value !== null} onChange={(on) => onChange(on ? typicalDispersion(parameter) : null)} />
        <span className={cx("truncate", !value && "dim")} {...tip(parameter.doc)}>
          {parameterLabel(parameter.name)}
          {value && value.distribution !== "uniform" && <span className="dim"> {value.distribution}</span>}
        </span>
        {limit("low")}
        {limit("high")}
        <span>{unitLabel(meta.display_unit ?? meta.unit ?? "")}</span>
        {value && <Menu align="end" trigger={<IconButton icon={MoreIcon} label={`Distribution of ${parameterLabel(parameter.name)}`} size="sm" />} items={menu(value)} />}
      </div>
      <Messages messages={messages} />
    </>
  );
}
