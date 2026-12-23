import { useMemo, useRef, useState } from "react";
import type { MotorCurve } from "../../../api/types";
import { api } from "../../../api/client";
import { LineChart, type LineSeries } from "../../../charts";
import { formatNumber, plural } from "../../../lib/format";
import { theme } from "../../../lib/theme";
import { fetchQuery, invalidate, useQuery } from "../../../state/query";
import { Button, DataTable, EmptyState, MotorIcon, NumberField, SearchField, Select, toast, UploadIcon } from "../../../ui";
import { ANY_MOTOR, classesOf, matchMotors, sizesOf, type Bay, type MotorFilter, type Rest } from "./choose";
import { motorColumns } from "./columns";
import { Lift, MotorFacts } from "./MotorFacts";
import styles from "./motors.module.css";
import { useMotor } from "./useMotor";

const NEWTON = { unit: "N" };
const IMPULSE = { unit: "N s" };
const FROM_ZERO: [number, null] = [0, null];

interface MotorLibraryProps {
  bay: Bay | null;
  rest: Rest | null;
  /** The motor in the mount now, to compare with. */
  current: MotorCurve | null;
  chosen: string | null;
  onChoose: (id: string) => void;
  onUse: (id: string) => void;
}

/** Motors that ship with Ember, those of the workspace and those downloaded before. */
export function MotorLibrary({ bay, rest, current, chosen, onChoose, onUse }: MotorLibraryProps) {
  const { data: motors, error } = useQuery("motors", () => api.motors.list());
  const [filter, setFilter] = useState<MotorFilter>({ ...ANY_MOTOR, widest: bay?.diameter ?? null });
  const change = (part: Partial<MotorFilter>) => setFilter({ ...filter, ...part });
  const shown = useMemo(() => matchMotors(motors ?? [], filter), [motors, filter]);
  const columns = useMemo(() => motorColumns(rest), [rest]);
  const sizes = useMemo(
    () => [
      ...(bay ? [{ value: "fits", label: `Fits ${bay.name}`, hint: `${formatNumber(bay.diameter * 1000, 3)} mm` }] : []),
      { value: "any", label: "Any diameter" },
      ...sizesOf(motors ?? []).map((d) => ({ value: String(d), label: `${formatNumber(d * 1000, 3)} mm` })),
    ],
    [bay, motors],
  );
  const size = filter.diameter !== null ? String(filter.diameter) : filter.widest !== null ? "fits" : "any";
  const classes = useMemo(() => [{ value: "", label: "Any class" }, ...classesOf(motors ?? []).map((c) => ({ value: c, label: `Class ${c}` }))], [motors]);

  const input = useRef<HTMLInputElement>(null);
  const load = async (file: File) => {
    try {
      const added = await api.motors.import(file);
      invalidate("motors");
      await fetchQuery("motors", () => api.motors.list());
      setFilter(ANY_MOTOR);
      if (added[0]) onChoose(added[0].id);
      toast.success(`Added ${added.length === 1 ? `${added[0]!.manufacturer} ${added[0]!.name}` : plural(added.length, "motor")} to the library`);
    } catch (e) {
      toast.error(`${file.name} was not added`, e);
    }
  };
  return (
    <div className={styles.browser}>
      <div className={styles.list} onKeyDown={(event) => event.key === "Enter" && chosen && (event.target as HTMLElement).querySelector("table") && onUse(chosen)}>
        <div className={styles.filters}>
          <SearchField size="sm" data-autofocus placeholder="Name or maker" aria-label="Find a motor" value={filter.text} onChange={(text) => change({ text })} />
          <Select size="sm" aria-label="Diameter" options={sizes} value={size} onChange={(v) => change({ widest: v === "fits" ? bay!.diameter : null, diameter: v === "fits" || v === "any" ? null : Number(v) })} />
          <Select size="sm" aria-label="Class" options={classes} value={filter.impulseClass} onChange={(impulseClass) => change({ impulseClass })} />
          <NumberField size="sm" nullable min={0} aria-label="Least impulse" placeholder="from" meta={IMPULSE} value={filter.least} onChange={(least) => change({ least })} />
          <NumberField size="sm" nullable min={0} aria-label="Most impulse" placeholder="to" meta={IMPULSE} value={filter.most} onChange={(most) => change({ most })} />
        </div>
        <div className={styles.rows}>
          <DataTable
            label="Motors"
            columns={columns}
            rows={shown}
            rowKey={(m) => m.id}
            selected={chosen}
            onSelect={onChoose}
            empty={
              <EmptyState icon={MotorIcon} title={error ? "The library could not be read" : motors ? "No motor matches" : "Reading the library"} actions={motors && motors.length > 0 && <Button size="sm" onClick={() => setFilter(ANY_MOTOR)}>Show all {motors.length}</Button>}>
                {error ? error.message : motors && "Try fewer conditions, search ThrustCurve.org, or add a motor file."}
              </EmptyState>
            }
          />
        </div>
        <div className={styles.listFoot}>
          <span className="dim">{motors ? `${shown.length} of ${plural(motors.length, "motor")}` : ""}</span>
          <Button size="sm" icon={UploadIcon} onClick={() => input.current!.click()}>
            Add a motor file
          </Button>
          <span className="dim">.eng, .rse or .csv</span>
          <input ref={input} type="file" hidden accept=".eng,.rse,.csv" onChange={(event) => {
            const [file] = event.target.files ?? [];
            event.target.value = "";
            if (file) void load(file);
          }} />
        </div>
      </div>
      <aside className={styles.preview}>{chosen ? <Preview id={chosen} current={current} rest={rest} bay={bay} /> : <EmptyState icon={MotorIcon} title="Choose a motor">Its thrust curve is drawn here, over that of the motor in the mount now.</EmptyState>}</aside>
    </div>
  );
}

function Preview({ id, current, rest, bay }: { id: string; current: MotorCurve | null; rest: Rest | null; bay: Bay | null }) {
  const { data: motor, error } = useMotor(id);
  const other = current && current.id !== motor?.id ? current : null;
  const series = useMemo((): LineSeries[] => [
    ...(motor ? [{ id: "thrust", label: motor.name, y: motor.thrust, x: motor.time, unit: NEWTON, color: theme.ember }] : []),
    ...(motor && other ? [{ id: "current", label: `${other.name}, now`, y: other.thrust, x: other.time, unit: NEWTON, color: theme.textDim, dashed: true }] : []),
  ], [motor, other]);
  if (error) return <EmptyState title="This motor cannot be used">{error.message}</EmptyState>;
  if (!motor) return <EmptyState title="Reading the motor" />;
  return (
    <>
      <h3>
        {motor.manufacturer} {motor.name}
      </h3>
      <Lift rest={rest} motor={motor} bay={bay} />
      <LineChart title="Thrust" x={motor.time} xLabel="Time (s)" series={series} yRange={FROM_ZERO} readAt={motor.time[motor.thrust.indexOf(Math.max(...motor.thrust))]} height={236} />
      <MotorFacts motor={motor} />
    </>
  );
}
