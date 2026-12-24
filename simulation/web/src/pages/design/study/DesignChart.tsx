import { useMemo, useState } from "react";
import { ScatterChart, type ScatterCurve, type ScatterGroup } from "../../../charts";
import { SERIES, theme } from "../../../lib/theme";
import { displayUnit, unitLabel } from "../../../lib/units";
import { Select } from "../../../ui";
import { METRICS } from "./metrics";
import { axesOf, bestLine, boundOf, ROUND, type Axis, type Study } from "./study";
import styles from "./study.module.css";

const titleOf = ({ label, meta }: Pick<Axis, "label" | "meta">): string => {
  const unit = unitLabel(displayUnit(meta).unit);
  return unit ? `${label} (${unit})` : label;
};

interface DesignChartProps {
  study: Study;
  /** The search goes on. */
  active: boolean;
  picked: number;
  onPick: (number: number) => void;
}

/** What every design has scored, against whatever may have made the difference. */
export function DesignChart({ study, active, picked, onPick }: DesignChartProps) {
  const { objective, designs, best, limits } = study;
  const axes = useMemo(() => axesOf(study), [study]);
  const [chosen, choose] = useState<string | null>(null);
  const axis = axes.find((a) => a.id === (chosen ?? (active ? ROUND : null))) ?? axes[0]!;
  const goal = METRICS[objective.metric];

  const { groups, numbers } = useMemo(() => {
    const flown = designs.flatMap((d, n) => (!d.problem && d.metrics[objective.metric] !== undefined && axis.value(d) !== null ? [n] : []));
    const group = (of: number[], look: Pick<ScatterGroup, "id" | "label" | "color" | "marker">): { of: number[]; group: ScatterGroup }[] =>
      of.length > 0 ? [{ of, group: { ...look, x: of.map((n) => axis.value(designs[n]!)!), y: of.map((n) => designs[n]!.metrics[objective.metric]!) } }] : [];
    const drawn = [
      ...group(flown.filter((n) => n !== picked && !designs[n]!.usable), { id: "beyond", label: "beyond a limit", color: theme.textDim, marker: "cross" }),
      ...group(flown.filter((n) => n !== picked && designs[n]!.usable), { id: "usable", label: limits.length > 0 ? "keep the limits" : "designs", color: SERIES[0] }),
      ...group(flown.filter((n) => n === picked), { id: "picked", label: picked === best ? "best" : picked === 0 ? "as it is" : `design ${picked}`, color: theme.text }),
    ];
    return { groups: drawn.map((d) => d.group), numbers: Object.fromEntries(drawn.map((d) => [d.group.id, d.of])) };
  }, [study, axis, picked]);

  const curves = useMemo((): ScatterCurve[] => {
    const [xs, ys] = [groups.flatMap((g) => Array.from(g.x)), groups.flatMap((g) => Array.from(g.y))];
    if (xs.length === 0) return [];
    const [left, right, low, high] = [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)];
    const line = bestLine(study, axis);
    const now = designs[0]!.metrics[objective.metric];
    return [
      ...(line ? [{ ...line, label: axis.id === ROUND ? "best so far" : "best for each value", color: SERIES[0] }] : []),
      ...(now === undefined ? [] : [{ x: [left, right], y: [now, now], label: "as it is", dashed: true }]),
      ...(axis.limit ? [{ x: [boundOf(axis.limit), boundOf(axis.limit)], y: [low, high], label: "limit", color: theme.warn, dashed: true }] : []),
      ...(objective.target === null ? [] : [{ x: [left, right], y: [objective.target, objective.target], label: "target", color: theme.ok, dashed: true }]),
    ];
  }, [groups, study, axis]);

  return (
    <div className={styles.chart}>
      <ScatterChart
        title={goal.label} height="fill" groups={groups} curves={curves} xLabel={titleOf(axis)} yLabel={titleOf(goal)} xUnit={axis.meta} yUnit={goal.meta}
        onPick={(id, index) => onPick(numbers[id]![index]!)}
        actions={<Select size="sm" className={styles.axis} aria-label="Against" options={axes.map((a) => ({ value: a.id, label: `against ${a.label.charAt(0).toLowerCase()}${a.label.slice(1)}` }))} value={axis.id} onChange={choose} />}
      />
    </div>
  );
}
