import { useMemo } from "react";
import { api } from "../../../api/client";
import type { ControllerSpec, FieldError, JsonSchema } from "../../../api/types";
import type { Change } from "../../../domain/changes";
import { CONTROL_CHOICES, CONTROLLER_FOLDER, CONTROLLERS, useSavedDesigns } from "../../../domain/controllers";
import { useOverlay } from "../../../domain/overlay";
import { Presets } from "../../../domain/Presets";
import { Part, SchemaForm, type Widgets } from "../../../form";
import { Block } from "../../../form/Block";
import styles from "../control.module.css";
import { setDesign, startFrom, usePage, type Design, type Setup } from "../page";
import { GainControl, UsualValues } from "./GainControl";
import { KindPicker } from "./KindPicker";
import { kindName, kindOf, switchKind } from "./kinds";
import { LABELS } from "./names";
import { Overlays } from "./Overlays";
import { hasSchedule, Schedule } from "./Schedule";

interface DesignPaneProps {
  /** Of a mission, which has everything a flight computer has. */
  schema: JsonSchema;
  setup: Setup;
  /** What was changed since it was loaded. */
  changes: readonly Change[];
  errors: readonly FieldError[];
  /** There are charts next to it in which other controllers can be laid over this one. */
  charts: boolean;
}

/** Settings with a slider, by kind of controller. The others are one click further away. */
const DRAGGED: Partial<Record<ControllerSpec["type"], string[]>> = {
  pid: ["kp", "ki", "kd"], firmware: ["kp", "ki", "kd"], lqr: ["tilt_max_deg", "rate_max_deg_s", "integral_max_deg_s", "gimbal_max_deg"], indi: ["attitude_bandwidth", "rate_bandwidth", "filter_hz"],
  mpc: ["tilt_max_deg", "rate_max_deg_s", "gimbal_max_deg", "horizon"], mppi: ["samples", "horizon", "noise_deg"], policy: ["checkpoint"],
};
const WIDGETS: Widgets = Object.fromEntries(Object.values(DRAGGED).flat().filter((name) => name !== "checkpoint").map((name) => [name, { component: GainControl }]));

/** The controller being worked on: where it came from, its kind, its settings, and others to compare it with. */
export function DesignPane({ schema, setup, changes, errors, charts }: DesignPaneProps) {
  const { design, origin } = setup;
  const { controller, estimator } = design;
  const open = usePage((s) => s.open);
  const saved = useSavedDesigns();
  const { slots } = useOverlay();
  const change = (next: Partial<Design>) => setDesign(setup, { ...design, ...next });
  const { model } = CONTROLLERS[controller.type];
  const kind = kindOf(controller);
  const dragged = DRAGGED[controller.type] ?? [];
  const rest = Object.keys(schema.$defs?.[model]?.properties ?? {}).filter((name) => name !== "type" && name !== "schedule" && !dragged.includes(name));
  const started = origin.design.controller.type === controller.type ? origin.design.controller : undefined;
  const usual = useMemo(() => ({ ...defaultsOf(schema, model), ...started }), [schema, model, started]);
  const part = (id: string) => ({ open: open[id], onToggle: (next: boolean) => usePage.setState((s) => ({ open: { ...s.open, [id]: next } })) });
  const settings = (omit: string[]) => (
    <SchemaForm schema={schema} model={model} at="controller" value={controller} defaults={started} errors={errors} omit={["schedule", ...omit]} lead={dragged} labels={LABELS} widgets={WIDGETS} onChange={(next) => change({ controller: next })} />
  );
  return (
    <div className={styles.designPane}>
      <Presets
        files={api.controllers} folder={CONTROLLER_FOLDER} noun="controller" done="tuned" hint={(file) => (file.controller ? kindName(file.controller) : undefined)}
        origin={origin} changes={changes} settings={{ name: "", ...design }} onUndo={() => startFrom(origin)}
        onLoad={(file) => startFrom(file && { preset: file.preset, name: file.name, design: { controller: file.settings.controller, estimator: file.settings.estimator ?? estimator } })}
      />
      <Part title="Controller" summary={kind?.name ?? ""} errors={errors.filter((e) => e.path.startsWith("controller"))} {...part("controller")}>
        <UsualValues value={usual}>
          <div className={styles.fields}>
            <KindPicker value={controller} onChange={(next) => change({ controller: switchKind(schema, next, controller) })} />
            {kind && <p className={styles.hint}>{kind.about}</p>}
            {settings(rest)}
            {rest.length > 0 && (
              <Block title="Details" quiet defaultOpen={false}>
                {settings(dragged)}
              </Block>
            )}
            {hasSchedule(controller) && <Schedule design={design} />}
          </div>
        </UsualValues>
      </Part>
      <Part title="Attitude" summary={CONTROL_CHOICES["EstimatorSpec.type"].find((o) => o.value === estimator.type)?.label ?? ""} errors={errors.filter((e) => e.path.startsWith("estimator"))} {...part("estimator")}>
        <SchemaForm schema={schema} model="EstimatorSpec" at="estimator" value={estimator} defaults={origin.design.estimator} errors={errors} omit={estimator.type === "truth" || estimator.type === "noisy" ? ["rate"] : []} labels={LABELS} choices={CONTROL_CHOICES} onChange={(next) => change({ estimator: next })} />
      </Part>
      {charts && (
        <Part title="Compare with" summary={slots.filter(Boolean).length > 0 ? String(slots.filter(Boolean).length) : ""} {...part("overlays")}>
          <Overlays saved={saved} design={design} current={origin.preset} changed={changes.length > 0} />
        </Part>
      )}
    </div>
  );
}

const defaultsOf = (schema: JsonSchema, model: string): Record<string, unknown> => Object.fromEntries(Object.entries(schema.$defs?.[model]?.properties ?? {}).map(([name, property]) => [name, property.default]));
