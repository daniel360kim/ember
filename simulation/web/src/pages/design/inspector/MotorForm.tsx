import { useContext, useMemo } from "react";
import type { MotorMount } from "../../../api/specs";
import type { Analysis, FieldError, JsonSchema } from "../../../api/types";
import { LineChart, type LineSeries } from "../../../charts";
import { SchemaForm, type WidgetProps } from "../../../form";
import { formatNumber, sentence } from "../../../lib/format";
import { theme } from "../../../lib/theme";
import { useVehicle } from "../../../state/vehicle";
import { Button, GimbalIcon, Notice, PencilIcon, SearchIcon, Section, Select } from "../../../ui";
import { CLUSTERS, clusterOf, patternOf } from "../cluster";
import { openDialog } from "../design";
import styles from "../design.module.css";
import { useMotor } from "../motors/useMotor";
import { componentAt } from "../places";
import { COMPONENT_WIDGETS, editAt, InspectedContext } from "./fields";

const NEWTON = { unit: "N" };
const LEAD = ["name", "station", "positions"];
const OMIT = ["motor", "gimbal"];
const LABELS = { "MotorMount.station": "Nozzle end at", "MotorMount.positions": "Cluster", "MotorMount.cant_deg": "Outward cant", "MotorMount.nozzle_exit_diameter": "Nozzle exit" };

/** Arranges several motors around the axis, as far apart as their size asks for. */
function ClusterControl({ value, onChange, id }: WidgetProps<[number, number][]>) {
  const { path } = useContext(InspectedContext);
  const mount = useVehicle((s) => componentAt(s.draft!, path)) as MotorMount;
  const { data: motor } = useMotor(mount.motor);
  const byHand = () => onChange(value.length > 1 ? value.map(([x, y], i) => [i === 0 ? x + 0.001 : x, y]) : [[0.001, 0]]);
  return <Select id={id} options={CLUSTERS} value={patternOf(value)} onChange={(pattern) => (pattern === "custom" ? byHand() : onChange(clusterOf(pattern, (motor?.diameter ?? 0.029) + 0.003)))} />;
}

const PATTERN_WIDGETS = { ...COMPONENT_WIDGETS, positions: { component: ClusterControl } };

interface MotorFormProps {
  schema: JsonSchema;
  path: string;
  mount: MotorMount;
  analysis: Analysis | null;
  errors: readonly FieldError[];
  /** Selects the gimbal, or adds one. */
  onGimbal: () => void;
}

/** The motor of a mount, what steers it, where it sits and what lights it. */
export function MotorForm({ schema, path, mount, analysis, errors, onGimbal }: MotorFormProps) {
  const inline = typeof mount.motor === "object" ? mount.motor : null;
  return (
    <>
      <MotorCard path={path} mount={mount} analysis={analysis} />
      <div className={styles.steer}>
        <Button size="sm" icon={GimbalIcon} onClick={onGimbal}>
          {mount.gimbal ? `Gimbal, ±${formatNumber(mount.gimbal.limit_deg)}°` : "Add a gimbal"}
        </Button>
      </div>
      <SchemaForm key={path} schema={schema} model="MotorMount" at={path} value={mount} errors={errors} lead={LEAD} omit={OMIT} widgets={patternOf(mount.positions) === "custom" ? COMPONENT_WIDGETS : PATTERN_WIDGETS} labels={LABELS} onChange={(next, field) => editAt(path, next, field)} />
      {inline && inline.kind !== "grain" && (
        <Section title={inline.kind === "curve" ? "Thrust curve data" : "Motor file"} defaultOpen={false} className={styles.formSection}>
          <SchemaForm
            schema={schema}
            model={inline.kind === "curve" ? "ThrustCurve" : "MotorFile"}
            at={`${path}.motor`}
            value={inline}
            errors={errors}
            onChange={(next, field) => editAt(`${path}.motor`, next, field)}
          />
        </Section>
      )}
    </>
  );
}

const FROM_ZERO: [number, null] = [0, null];

function MotorCard({ path, mount, analysis }: { path: string; mount: MotorMount; analysis: Analysis | null }) {
  const { data: motor, error, loading } = useMotor(mount.motor);
  const series = useMemo((): LineSeries[] => (motor ? [{ id: "thrust", label: "Thrust", y: motor.thrust, unit: NEWTON, color: theme.ember }] : []), [motor]);
  const average = useMemo(() => (motor ? [{ y: motor.average_thrust, label: "average" }] : []), [motor]);
  const peak = motor && motor.time[motor.thrust.indexOf(Math.max(...motor.thrust))]!;
  const grain = typeof mount.motor === "object" && mount.motor.kind === "grain";
  const count = mount.positions.length;
  return (
    <div className={styles.motorCard}>
      {error ? (
        <div className={styles.notes}>
          <Notice tone="danger">{sentence(error.message)}</Notice>
        </div>
      ) : motor ? (
        <>
          <div className={styles.motorTitle}>
            <h3 className="truncate">
              {count > 1 && `${count} × `}
              {motor.name && motor.manufacturer ? `${motor.manufacturer} ${motor.name}` : motor.name}
            </h3>
            <span className="dim">class {motor.class}</span>
          </div>
          <LineChart title="Thrust" x={motor.time} xLabel="Time (s)" series={series} limits={average} height={132} yRange={FROM_ZERO} readAt={peak} />
          <dl className={styles.facts}>
            <Fact name="Impulse" value={`${formatNumber(motor.impulse, 3)} N s`} />
            <Fact name="Average" value={`${formatNumber(motor.average_thrust, 3)} N`} />
            <Fact name="Burn" value={`${formatNumber(motor.burn_time, 3)} s`} />
            <Fact name="Size" value={`${formatNumber(motor.diameter * 1000, 3)} × ${formatNumber(motor.length * 1000, 3)} mm`} />
            <Fact name="Mass" value={`${formatNumber(motor.total_mass * 1000, 3)} g`} />
            <Fact name="Propellant" value={`${formatNumber(motor.propellant_mass * 1000, 3)} g`} />
          </dl>
        </>
      ) : (
        <p className="dim">{loading ? "Reading the motor" : ""}</p>
      )}
      <div className={styles.motorActions}>
        <Button size="sm" icon={SearchIcon} onClick={() => openDialog({ kind: "motor", path })}>
          {motor || error ? "Change motor" : "Choose a motor"}
        </Button>
        <Button size="sm" variant={grain ? "default" : "quiet"} icon={PencilIcon} onClick={() => openDialog({ kind: "motor", path, tab: "grain" })}>
          {grain ? "Edit the grains" : "Design one"}
        </Button>
      </div>
      {analysis?.thrust_to_weight != null && mount.ignition.event === "launch" && (
        <p className={styles.hint}>
          Average thrust is <span className="num">{formatNumber(analysis.thrust_to_weight, 3)}</span> times the weight on the pad.
          {analysis.thrust_to_weight < 1.2 && " It will hardly leave the pad."}
        </p>
      )}
    </div>
  );
}

function Fact({ name, value }: { name: string; value: string }) {
  return (
    <div>
      <dt>{name}</dt>
      <dd className="num">{value}</dd>
    </div>
  );
}
