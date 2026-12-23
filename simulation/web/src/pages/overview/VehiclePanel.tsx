import { useEffect, useMemo, useState } from "react";
import { SideView } from "../../domain/SideView";
import type { Analysis, FieldError } from "../../api/types";
import { formatNumber } from "../../lib/format";
import { placeName } from "../../lib/path";
import { LaunchSite, motorsOf, RocketModel, useMeshFraming, Viewer } from "../../scene";
import { useVehicle, useVehicleMesh } from "../../state/vehicle";
import { EmptyState, IconButton, Notice, Readout, ReadoutRow, XRayIcon, type Tone } from "../../ui";
import styles from "./overview.module.css";

/** Shape, inside and key figures of the current vehicle. */
export function VehiclePanel() {
  const draft = useVehicle((s) => s.draft);
  const id = useVehicle((s) => s.id);
  const analysis = useVehicle((s) => s.analysis);
  const analysing = useVehicle((s) => s.analysing);
  const problem = useVehicle((s) => s.analysisError);
  const errors = useVehicle((s) => s.errors);
  const { mesh, error } = useVehicleMesh();
  const framing = useMeshFraming(mesh, id ?? "");
  const [xray, setXray] = useState(false);
  const [picked, setPicked] = useState<string | null>(null);
  useEffect(() => setPicked(null), [id]);
  const selected = mesh?.components.some((c) => c.name === picked) ? picked : null; // an undo may have removed it
  const motors = useMemo(() => (draft && analysis ? motorsOf(draft, analysis.stations) : []), [draft, analysis]);
  const steered = motors.some((m) => m.pivot !== null);
  return (
    <div className={styles.vehicle}>
      <div className={styles.stage}>
        {error && !mesh ? (
          <EmptyState title="The shape could not be drawn">{error}</EmptyState>
        ) : (
          <Viewer
            label={`3D model of ${draft?.name}`}
            framing={framing}
            tools={<IconButton icon={XRayIcon} label="X-ray" size="sm" active={xray} onClick={() => setXray(!xray)} />}
            imageName={draft?.name}
          >
            <LaunchSite />
            {mesh && <RocketModel mesh={mesh} motors={motors} xray={xray} selected={selected} onSelect={setPicked} />}
            {selected && <Caption name={selected} analysis={analysis} />}
          </Viewer>
        )}
        {errors.length > 0 && <Problems errors={errors} document={draft} shown={mesh !== null} />}
      </div>
      <div className={styles.side}>{mesh && <SideView mesh={mesh} analysis={analysis} selected={selected} onSelect={setPicked} />}</div>
      <div className={styles.readouts}>{analysis ? <Figures analysis={analysis} stale={analysing} steered={steered} /> : problem ? <Notice tone="danger">{problem}</Notice> : <span className="dim">Analysing</span>}</div>
    </div>
  );
}

/** Where and why the design is refused; the first few. */
function Problems({ errors, document, shown }: { errors: readonly FieldError[]; document: unknown; shown: boolean }) {
  return (
    <div className={styles.problems}>
      <Notice tone="danger">
        The design is not valid.{shown && " The last valid shape is shown."}
        <ul>
          {errors.slice(0, 4).map((e) => (
            <li key={e.path + e.message}>
              {placeName(document, e.path)}
              <span className="dim"> {e.message}</span>
            </li>
          ))}
        </ul>
      </Notice>
    </div>
  );
}

function Caption({ name, analysis }: { name: string; analysis: Analysis | null }) {
  const item = analysis?.items.find((i) => i.name === name);
  const station = analysis?.stations[name];
  return (
    <div className={styles.caption}>
      <p>{name}</p>
      <p className="num">
        {item && `${formatNumber(item.mass * 1000, 3)} g`}
        {station && `${item ? ", " : ""}${formatNumber(station[0] * 1000)} to ${formatNumber(station[1] * 1000)} mm from the tail`}
      </p>
    </div>
  );
}

function Figures({ analysis, stale, steered }: { analysis: Analysis; stale: boolean; steered: boolean }) {
  const { length, diameter, mass, stability, thrust_to_weight: ratio, motors } = analysis;
  const [motor] = motors;
  const margin = stability.loaded;
  return (
    <ReadoutRow>
      <Readout label="Length" value={formatNumber(length, 4)} unit="m" stale={stale} />
      <Readout label="Diameter" value={formatNumber(diameter * 1000, 3)} unit="mm" stale={stale} />
      <Readout label="Liftoff mass" value={formatNumber(mass.total * 1000, 4)} unit="g" stale={stale} hint={`${formatNumber(mass.propellant * 1000, 3)} g of it is propellant`} />
      <Readout
        label="Static margin"
        value={formatNumber(margin, 3)}
        unit="cal"
        stale={stale}
        status={marginStatus(margin, steered)}
        hint={steered ? "Distance from the centre of pressure to the centre of gravity. Negative is unstable; the gimbal has to balance it." : "Distance from the centre of pressure to the centre of gravity, in diameters. One to two is usual."}
      />
      <Readout label="Thrust / weight" value={formatNumber(ratio, 3)} stale={stale} status={ratio !== null && ratio < 1.2 ? "danger" : undefined} hint="Average thrust over weight on the pad" />
      <Readout
        label={motors.length > 1 ? `Motor, ${motors.length} mounts` : "Motor"}
        value={motor ? `${motor.count > 1 ? `${motor.count}× ` : ""}${motor.name.split(" ").at(-1)}` : "none"}
        hint={motor && `${motor.name}: ${formatNumber(motor.impulse)} N s in ${formatNumber(motor.burn_time, 3)} s`}
      />
    </ReadoutRow>
  );
}

function marginStatus(margin: number | null, steered: boolean): Tone | undefined {
  if (margin === null || steered) return undefined;
  return margin >= 1 ? "ok" : margin > 0 ? "warn" : "danger";
}
